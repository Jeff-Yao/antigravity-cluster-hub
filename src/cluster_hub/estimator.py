from __future__ import annotations

import re
import shlex
import time
from typing import Any

from cluster_hub.models import EtaConfidence, ExternalActivity, JobRecord, NodeSnapshot

_HEX_OR_NUM_RE = re.compile(r"^[0-9a-f]{8,}$|^\d{5,}$")
_TIMESTAMP_RE = re.compile(r"\d{4}[-_]?\d{2}[-_]?\d{2}(?:[T_-]\d{2}[:_]?\d{2}[:_]?\d{2})?")

DEFAULT_GPU_DURATION_SEC = 1800
DEFAULT_CPU_DURATION_SEC = 300
EMA_PREV_WEIGHT = 0.65
EMA_NEW_WEIGHT = 0.35


def compute_duration_signature(project_name: str, job_type: str, command: str) -> str:
    """Build a stable, normalized fingerprint for learning task runtimes over time."""
    proj = re.sub(r"[^a-zA-Z0-9_-]+", "-", (project_name or "default").strip().lower()).strip("-") or "default"
    jtype = (job_type or "cpu").strip().lower()
    head = (command or "").strip().split("\n")[0]
    try:
        tokens = shlex.split(head)
    except ValueError:
        tokens = head.split()

    norm_parts: list[str] = []
    for tok in tokens:
        if tok.startswith("-"):
            # Keep short structural flags without variable values
            if "=" in tok:
                norm_parts.append(tok.split("=", 1)[0])
            else:
                norm_parts.append(tok)
            if len(norm_parts) >= 4:
                break
            continue
        cleaned = tok.replace("\\", "/")
        if "/" in cleaned:
            cleaned = cleaned.rsplit("/", 1)[-1]
        cleaned = _TIMESTAMP_RE.sub("<ts>", cleaned)
        if _HEX_OR_NUM_RE.match(cleaned.lower()):
            cleaned = "<id>"
        norm_parts.append(cleaned[:32])
        if len(norm_parts) >= 3:
            break

    cmd_key = " ".join(norm_parts) if norm_parts else "cmd"
    return f"{proj}:{jtype}:{cmd_key}"[:120]


def format_duration_short(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}秒"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}分" if s == 0 else f"{m}分{s:02d}秒"
    h, m = divmod(m, 60)
    return f"{h}小时" if m == 0 else f"{h}小时{m:02d}分"


def estimate_job_duration(
    job: JobRecord,
    target_node: str,
    stats_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[int, EtaConfidence, str]:
    """Return (duration_sec, confidence, short_label)."""
    if job.estimated_duration_sec is not None and job.estimated_duration_sec >= 10:
        dur = int(job.estimated_duration_sec)
        return dur, "user_override", f"✋ 手动预估 {format_duration_short(dur)}"

    sig = job.duration_signature or compute_duration_signature(job.project_name, job.job_type, job.command)
    stat = stats_map.get((sig, target_node))
    if not stat:
        # Cross-node fallback if exact target node has no sample yet
        for (s_sig, _s_node), val in stats_map.items():
            if s_sig == sig:
                stat = val
                break
    if stat and stat.get("ema_sec"):
        dur = max(15, int(round(float(stat["ema_sec"]))))
        n = int(stat.get("sample_count", 1))
        return dur, "history_ema", f"📈 历史均值(n={n}) {format_duration_short(dur)}"

    default_dur = DEFAULT_GPU_DURATION_SEC if (job.job_type == "gpu" or job.vram_gb > 0) else DEFAULT_CPU_DURATION_SEC
    return default_dur, "heuristic", f"~ 估算 {format_duration_short(default_dur)}"


def _effective_target_for_projection(job: JobRecord, primary_id: str, secondary_id: str | None) -> str:
    if job.target_assigned:
        return job.target_assigned
    if job.target_requested in (primary_id, "5080"):
        return primary_id
    if secondary_id and job.target_requested in (secondary_id, "mac"):
        return secondary_id
    if job.job_type == "gpu" or job.vram_gb > 0:
        return primary_id
    return secondary_id or primary_id


def project_cluster_schedule(
    jobs: list[JobRecord],
    nodes: list[NodeSnapshot],
    stats_map: dict[tuple[str, str], dict[str, Any]],
    settings: dict[str, str],
    primary_node_id: str = "5080",
    secondary_node_id: str | None = "mac",
    primary_cpu_slots: int = 2,
    now: float | None = None,
    external_activities: list[ExternalActivity] | None = None,
) -> list[JobRecord]:
    """Simulate slot-aware start/end times for running and pending jobs."""
    ts_now = time.time() if now is None else now
    try:
        mac_conc = max(1, min(8, int(settings.get("mac_max_concurrency", "2") or 2)))
    except ValueError:
        mac_conc = 2

    # Slot arrays per swimlane: value is earliest timestamp when slot becomes free
    gpu_slots: list[float] = [ts_now]
    cpu_slots: list[float] = [ts_now] * max(1, primary_cpu_slots)
    sec_slots: list[float] = [ts_now] * mac_conc

    # Also reserve a small buffer if primary node is explicitly paused
    nodes_by_id = {n.id: n for n in nodes}
    prim_node = nodes_by_id.get(primary_node_id)
    if prim_node and prim_node.paused:
        gpu_slots = [ts_now + 600.0]
        cpu_slots = [ts_now + 600.0] * len(cpu_slots)
    if secondary_node_id:
        sec_node = nodes_by_id.get(secondary_node_id)
        if sec_node and (sec_node.paused or not sec_node.online):
            sec_slots = [ts_now + 600.0] * len(sec_slots)

    # Reserve secondary (Mac) slot cursors for active/queued external activities opting into reserves_slot
    if secondary_node_id and external_activities:
        seen_ext: set[str] = set()
        reserved = 0
        for act in external_activities:
            if reserved >= mac_conc:
                break
            if act.id in seen_ext:
                continue
            if not act.reserves_slot or act.status not in ("active", "queued"):
                continue
            if act.node_id not in (secondary_node_id, "mac"):
                continue
            seen_ext.add(act.id)
            if act.eta_sec and act.eta_sec > 0 and act.updated_at > 0:
                release_at = act.updated_at + float(act.eta_sec)
            elif act.eta_sec and act.eta_sec > 0:
                release_at = ts_now + float(act.eta_sec)
            else:
                release_at = ts_now + 1800.0
            release_at = max(release_at, ts_now + 60.0)
            idx = min(range(len(sec_slots)), key=lambda i: sec_slots[i])
            sec_slots[idx] = max(sec_slots[idx], release_at)
            reserved += 1

    def _pick_lane(job: JobRecord, target: str) -> list[float]:
        is_gpu = job.job_type == "gpu" or job.vram_gb > 0
        if target == primary_node_id or target == "5080":
            return gpu_slots if is_gpu else cpu_slots
        return sec_slots

    # 1) Place running jobs first
    running = sorted(
        (j for j in jobs if j.status == "running"),
        key=lambda j: (j.started_at or j.created_at),
    )
    for j in running:
        tgt = _effective_target_for_projection(j, primary_node_id, secondary_node_id)
        est_sec, conf, lbl = estimate_job_duration(j, tgt, stats_map)
        started = j.started_at or ts_now
        elapsed = max(0.0, ts_now - started)

        if j.progress and j.progress.remaining_sec is not None and j.progress.remaining_sec >= 0:
            rem_sec = int(j.progress.remaining_sec)
            conf = "live_progress"
            lbl = f"⚡ 实时剩余 {format_duration_short(rem_sec)}"
            total_dur = int(round(elapsed + rem_sec))
        else:
            if elapsed < est_sec:
                rem_sec = max(30, int(round(est_sec - elapsed)))
            else:
                # Overrun: gently extend instead of freezing at 0s
                rem_sec = max(60, int(round(elapsed * 0.25)))
                lbl = f"⏳ 超时延展 +{format_duration_short(rem_sec)}"
            total_dur = int(round(elapsed + rem_sec))

        end_at = ts_now + rem_sec
        lane = _pick_lane(j, tgt)
        idx = min(range(len(lane)), key=lambda i: lane[i])
        lane[idx] = max(lane[idx], end_at)

        j.projected_start_at = started
        j.projected_end_at = end_at
        j.projected_duration_sec = max(1, total_dur)
        j.eta_confidence = conf
        j.eta_label = lbl
        j.slot_index = idx

    # 2) Place pending jobs strictly in scheduler order
    pending = sorted(
        (j for j in jobs if j.status in ("queued", "blocked_external")),
        key=lambda j: (j.tier, j.queue_order if j.queue_order > 0 else j.created_at, -j.priority, j.created_at),
    )
    for j in pending:
        tgt = _effective_target_for_projection(j, primary_node_id, secondary_node_id)
        est_sec, conf, lbl = estimate_job_duration(j, tgt, stats_map)
        lane = _pick_lane(j, tgt)
        idx = min(range(len(lane)), key=lambda i: lane[i])
        earliest = max(lane[idx], ts_now)
        if j.not_before and j.not_before > earliest:
            start_at = float(j.not_before)
        else:
            start_at = earliest
        end_at = start_at + est_sec
        # Only advance the slot cursor when there is no huge gap left behind
        lane[idx] = end_at

        j.projected_start_at = start_at
        j.projected_end_at = end_at
        j.projected_duration_sec = est_sec
        j.eta_confidence = conf
        j.eta_label = lbl
        j.slot_index = idx

    # 3) Completed jobs record actual duration for UI reference
    for j in jobs:
        if j.status in ("succeeded", "failed", "cancelled") and j.started_at and j.finished_at:
            j.projected_start_at = j.started_at
            j.projected_end_at = j.finished_at
            j.projected_duration_sec = max(0, int(round(j.finished_at - j.started_at)))
            j.eta_label = f"实际 {format_duration_short(j.projected_duration_sec)}"

    return jobs
