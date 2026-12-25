from __future__ import annotations

import asyncio
import contextlib
import fcntl
import glob
import json
import os
import shlex
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from cluster_hub.config import ClusterConfig, get_cluster_config
from cluster_hub.db import ClusterDB
from cluster_hub.models import ExternalActivity, JobRecord, NodeSnapshot, ScheduleRecommendation
from cluster_hub.telemetry import TelemetryCollector, format_lock_holder_label

RSYNC_EXCLUDES = [
    "--exclude=.venv",
    "--exclude=node_modules",
    "--exclude=.git",
    "--exclude=__pycache__",
    "--exclude=*.safetensors",
    "--exclude=*.ckpt",
    "--exclude=*.pt",
    "--exclude=*.gguf",
]


def _pick_shared_lock_path(config: ClusterConfig | None = None) -> Path:
    cfg = config or get_cluster_config()
    for pat in cfg.shared_gpu_lock_globs:
        matches = sorted(glob.glob(pat))
        if matches:
            return Path(matches[0])
    if cfg.shared_gpu_lock_globs:
        first = cfg.shared_gpu_lock_globs[0]
        if "*" not in first:
            return Path(first)
        return Path(first.replace("*", "cluster_hub"))
    return Path("/tmp/cluster_hub_gpu.lock")


@contextlib.contextmanager
def acquire_shared_gpu_lock(
    job: JobRecord,
    lock_path: Path | None = None,
    config: ClusterConfig | None = None,
) -> Iterator[bool]:
    """Acquire a shared advisory flock while an exclusive managed GPU job runs.

    Yields True if acquired, False if currently held by another process (caller should defer).
    """
    path = lock_path or _pick_shared_lock_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            yield False
            return

        fh.seek(0)
        fh.truncate()
        fh.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "task": f"cluster-hub:{job.id}:{job.title[:48]}",
                    "source": "cluster-hub",
                    "job_id": job.id,
                    "session_title": job.session_title,
                    "project_name": job.project_name,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            )
        )
        fh.flush()
        yield True
    finally:
        if acquired:
            try:
                fh.seek(0)
                fh.truncate()
                fh.flush()
            except OSError:
                pass
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def compute_recommendations(
    nodes: list[NodeSnapshot],
    jobs: list[JobRecord],
    mac_max_concurrency: int = 2,
    external_activities: list[ExternalActivity] | None = None,
) -> list[ScheduleRecommendation]:
    """Identify dynamic load-balancing opportunities across primary and secondary compute nodes."""
    recs: list[ScheduleRecommendation] = []
    by_id = {n.id: n for n in nodes}
    mac = by_id.get("mac")
    if mac is None:
        compute_nodes = [n for n in nodes if n.role == "compute"]
        if len(compute_nodes) >= 2:
            mac = compute_nodes[1]
    if mac and mac.online and not mac.paused:
        mac_running = sum(1 for j in jobs if j.status == "running" and j.target_assigned in ("mac", mac.id))
        ext_seen: set[str] = set()
        for a in external_activities or []:
            if (
                a.reserves_slot
                and a.status in ("active", "queued")
                and a.node_id in (mac.id, "mac")
            ):
                ext_seen.add(a.id)
        ext_slots = len(ext_seen)
        free_slots = max(0, mac_max_concurrency - mac_running - ext_slots)
        mac_avail = mac.mem_available_mb or 0
        if free_slots > 0 and mac_avail >= 2560:
            migratable_on_5080 = [
                j
                for j in jobs
                if j.status in ("queued", "blocked_external")
                and j.migratable
                and (j.target_assigned == "5080" or j.target_requested == "5080")
            ]
            if migratable_on_5080:
                ids = [j.id for j in migratable_on_5080[:free_slots]]
                recs.append(
                    ScheduleRecommendation(
                        id="rec-offload-mac",
                        message=(
                            f"5080 上有 {len(migratable_on_5080)} 个可迁移任务正在排队，"
                            f"Mac 当前空闲（余 {mac_avail / 1024:.1f}G 内存 · {free_slots} 空槽）— 可一键改派 {len(ids)} 个到 Mac 加速执行。"
                        ),
                        action="reassign_mac",
                        job_ids=ids,
                    )
                )
    return recs


class ClusterScheduler:
    def __init__(self, db: ClusterDB, telemetry: TelemetryCollector) -> None:
        self.db = db
        self.telemetry = telemetry
        self._running_tasks: dict[str, asyncio.Task[None]] = {}
        self._local_procs: dict[str, asyncio.subprocess.Process] = {}
        self._managed_pgids: dict[int, str] = {}
        self._stop_event = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._cancelled_ids: set[str] = set()

    def get_managed_pgids(self) -> dict[int, str]:
        return dict(self._managed_pgids)

    def _get_active_external_slots(self, node_id: str) -> tuple[int, list[str]]:
        fn = getattr(self.telemetry, "get_active_external_slots", None)
        if callable(fn):
            return fn(node_id)
        return 0, []

    def _choose_target(self, job: JobRecord, mac_snap: NodeSnapshot) -> str:
        if job.target_requested in ("5080", "mac"):
            return job.target_requested
        if job.job_type == "gpu" or job.vram_gb > 0:
            return "5080"
        if mac_snap.online and not self.db.get_setting_bool("paused_mac", False):
            running_mac = sum(
                1 for j in self.db.get_running_jobs() if j.target_assigned == "mac"
            )
            ext_slots, _ext_names = self._get_active_external_slots(mac_snap.id or "mac")
            max_conc = self.db.get_setting_int("mac_max_concurrency", 2)
            min_free = self.db.get_setting_int("mac_min_free_mem_mb", 2048)
            mem_ok = mac_snap.mem_available_mb is None or mac_snap.mem_available_mb >= min_free
            if (running_mac + ext_slots) < max_conc and mem_ok:
                return "mac"
        return "5080"

    def _get_external_lock_holder(self) -> dict[str, object] | None:
        fn = getattr(self.telemetry, "get_gpu_lock_holder", None)
        if callable(fn):
            return fn()
        return None

    def _check_5080_guard(
        self,
        job: JobRecord,
        snap_5080: NodeSnapshot,
        running_5080_gpu: list[JobRecord],
    ) -> tuple[bool, str, str]:
        """Return (can_run, next_status, reason)."""
        if self.db.get_setting_bool("paused_5080", False):
            return False, "queued", "5080 队列已暂停"

        is_gpu = job.job_type == "gpu" or job.vram_gb > 0
        if not is_gpu:
            running_cpu = [
                j
                for j in self.db.get_running_jobs()
                if j.target_assigned == "5080" and j.job_type != "gpu" and j.vram_gb <= 0
            ]
            if len(running_cpu) >= 2:
                return False, "queued", "5080 轻量任务槽位已满 (2/2)"
            return True, "running", ""

        # Check shared physical flock from configured external workers
        if not running_5080_gpu:
            lock_holder = self._get_external_lock_holder()
            if lock_holder:
                who = format_lock_holder_label(lock_holder)
                return False, "blocked_external", f"礼让中：{who} 正持有 GPU 物理锁"

        if running_5080_gpu:
            if not job.allow_shared:
                return False, "queued", f"等待 5080 当前任务 {running_5080_gpu[0].id} 结束（独占模式）"
            if any(not r.allow_shared for r in running_5080_gpu):
                return False, "queued", f"等待 5080 独占任务 {running_5080_gpu[0].id} 结束"

        threshold_mb = self.db.get_setting_int("vram_guard_threshold_mb", 2500)
        buffer_mb = self.db.get_setting_int("vram_safety_buffer_mb", 2048)
        required_mb = int(job.vram_gb * 1024) + buffer_mb

        ext_procs = [p for p in snap_5080.gpu_processes if not p.managed and p.used_vram_mb > 0]
        ext_summary = ", ".join(
            f"{p.human_label or p.name}({p.used_vram_mb}MB)" for p in ext_procs[:3]
        )

        if not running_5080_gpu and snap_5080.external_vram_mb > threshold_mb:
            detail = ext_summary or f"未知外部进程 {snap_5080.external_vram_mb}MB"
            return (
                False,
                "blocked_external",
                f"外部占卡阻塞: {detail}（共 {snap_5080.external_vram_mb}MB > 阈值 {threshold_mb}MB）",
            )

        if snap_5080.vram_free_mb is not None and snap_5080.vram_free_mb < required_mb:
            if not running_5080_gpu and snap_5080.external_vram_mb > 0:
                detail = ext_summary or f"{snap_5080.external_vram_mb}MB"
                return (
                    False,
                    "blocked_external",
                    f"剩余显存不足: 可用 {snap_5080.vram_free_mb}MB < 需求 {required_mb}MB（外部占用: {detail}）",
                )
            return (
                False,
                "queued",
                f"等待显存释放: 可用 {snap_5080.vram_free_mb}MB < 需求 {required_mb}MB",
            )

        return True, "running", ""

    def _check_mac_guard(
        self,
        mac_snap: NodeSnapshot,
        running_mac_count: int,
    ) -> tuple[bool, str, str]:
        if self.db.get_setting_bool("paused_mac", False):
            return False, "queued", "Mac 队列已暂停"
        if not mac_snap.online:
            return False, "queued", "Mac mini 当前离线"
        max_conc = self.db.get_setting_int("mac_max_concurrency", 2)
        ext_slots, ext_names = self._get_active_external_slots(mac_snap.id or "mac")
        effective_slots = max(0, max_conc - ext_slots)
        if running_mac_count >= effective_slots:
            if ext_slots > 0:
                who = "、".join(ext_names[:2]) or "外部服务"
                return (
                    False,
                    "blocked_external",
                    f"礼让中：Mac 外部任务「{who}」正在运行（占 {ext_slots}/{max_conc} 槽位）",
                )
            return False, "queued", f"Mac 并发槽位已满 ({running_mac_count}/{max_conc})"
        min_free = self.db.get_setting_int("mac_min_free_mem_mb", 2048)
        if mac_snap.mem_available_mb is not None and mac_snap.mem_available_mb < min_free:
            return (
                False,
                "queued",
                f"Mac 可用内存不足: {mac_snap.mem_available_mb}MB < 阈值 {min_free}MB",
            )
        return True, "running", ""

    async def tick_once(self) -> None:
        pending = self.db.get_pending_jobs()
        if not pending:
            return

        snap_5080 = self.telemetry.get_snapshot("5080")
        snap_mac = self.telemetry.get_snapshot("mac")
        running = self.db.get_running_jobs()

        running_5080_gpu = [
            j
            for j in running
            if j.target_assigned == "5080" and (j.job_type == "gpu" or j.vram_gb > 0)
        ]
        running_mac = [j for j in running if j.target_assigned == "mac"]

        head_5080_blocked = False
        head_mac_blocked = False
        now = time.time()

        for job in pending:
            if job.id in self._running_tasks:
                continue
            # Respect Gantt scheduled start time (not_before) without blocking later ready jobs
            if job.not_before and job.not_before > now:
                ts_lbl = time.strftime("%H:%M", time.localtime(job.not_before))
                reason = f"预约启动：{ts_lbl}"
                if job.block_reason != reason:
                    self.db.update_job(job.id, block_reason=reason)
                continue
            target = self._choose_target(job, snap_mac)

            if target == "5080":
                if head_5080_blocked and (job.job_type == "gpu" or job.vram_gb > 0):
                    continue
                can_run, next_status, reason = self._check_5080_guard(
                    job, snap_5080, running_5080_gpu
                )
                if not can_run:
                    if job.status != next_status or job.block_reason != reason or job.target_assigned != "5080":
                        self.db.update_job(
                            job.id,
                            target_assigned="5080",
                            status=next_status,
                            block_reason=reason,
                        )
                    if job.job_type == "gpu" or job.vram_gb > 0:
                        head_5080_blocked = True
                    continue

                if self.db.try_claim_job(job.id, "5080"):
                    claimed = self.db.get_job(job.id)
                    if claimed:
                        if claimed.job_type == "gpu" or claimed.vram_gb > 0:
                            running_5080_gpu.append(claimed)
                        task = asyncio.create_task(self._run_5080_job(claimed), name=f"job-{claimed.id}")
                        self._running_tasks[claimed.id] = task
                        task.add_done_callback(lambda _t, jid=claimed.id: self._running_tasks.pop(jid, None))

            elif target == "mac":
                if head_mac_blocked:
                    continue
                can_run, next_status, reason = self._check_mac_guard(snap_mac, len(running_mac))
                if not can_run:
                    if job.status != next_status or job.block_reason != reason or job.target_assigned != "mac":
                        self.db.update_job(
                            job.id,
                            target_assigned="mac",
                            status=next_status,
                            block_reason=reason,
                        )
                    head_mac_blocked = True
                    continue

                if self.db.try_claim_job(job.id, "mac"):
                    claimed = self.db.get_job(job.id)
                    if claimed:
                        running_mac.append(claimed)
                        task = asyncio.create_task(self._run_mac_job(claimed), name=f"job-{claimed.id}")
                        self._running_tasks[claimed.id] = task
                        task.add_done_callback(lambda _t, jid=claimed.id: self._running_tasks.pop(jid, None))

    def _append_log(self, log_path: str, text: str) -> None:
        try:
            with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                f.write(text)
        except OSError:
            pass

    async def _run_5080_job(self, job: JobRecord) -> None:
        log_path = Path(job.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cwd = job.cwd if job.cwd and Path(job.cwd).is_dir() else None
        is_exclusive_gpu = (job.job_type == "gpu" or job.vram_gb > 0) and not job.allow_shared

        header = (
            f"[cluster-hub] job={job.id} source={job.source_host}:{job.source_kind} "
            f"session={job.session_title or '-'} target=5080 type={job.job_type} "
            f"vram_gb={job.vram_gb} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"[cluster-hub] cwd={cwd or os.getcwd()}\n"
            f"[cluster-hub] cmd={job.command}\n"
            f"{'-' * 60}\n"
        )
        self._append_log(str(log_path), header)

        pgid: int | None = None
        exit_code = -1

        lock_ctx = acquire_shared_gpu_lock(job) if is_exclusive_gpu else contextlib.nullcontext(True)
        with lock_ctx as lock_ok:
            if is_exclusive_gpu and not lock_ok:
                # Race: external worker grabbed lock right as we claimed -> put back in queue
                self.db.update_job(
                    job.id,
                    status="blocked_external",
                    block_reason="礼让中：启动瞬间检测到其他 GPU 任务抢先持锁，等待释放后自动重试",
                    started_at=None,
                )
                self._append_log(str(log_path), "[cluster-hub] deferred: GPU flock acquired by another worker.\n")
                return

            try:
                with open(log_path, "ab") as lf:
                    proc = await asyncio.create_subprocess_shell(
                        job.command,
                        cwd=cwd,
                        stdout=lf,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                    self._local_procs[job.id] = proc
                    pgid = proc.pid
                    self._managed_pgids[pgid] = job.id
                    self.db.update_job(job.id, pid=proc.pid)
                    exit_code = await proc.wait()
            except Exception as exc:
                self._append_log(str(log_path), f"\n[cluster-hub] launch error: {exc}\n")
                exit_code = -1
            finally:
                self._local_procs.pop(job.id, None)
                if pgid is not None:
                    self._managed_pgids.pop(pgid, None)

        finished = time.time()
        if job.id in self._cancelled_ids:
            self._cancelled_ids.discard(job.id)
            self._append_log(str(log_path), "\n[cluster-hub] job cancelled.\n")
            self.db.update_job(job.id, status="cancelled", exit_code=exit_code, finished_at=finished)
        elif exit_code == 0:
            self._append_log(str(log_path), "\n[cluster-hub] exited cleanly (code=0).\n")
            self.db.update_job(job.id, status="succeeded", exit_code=0, finished_at=finished)
            if job.started_at:
                self.db.record_duration_sample(job.duration_signature, job.target_assigned or "5080", finished - job.started_at)
        else:
            self._append_log(str(log_path), f"\n[cluster-hub] failed (code={exit_code}).\n")
            self.db.update_job(job.id, status="failed", exit_code=exit_code, finished_at=finished)

    async def _run_subproc_logged(self, args: list[str], log_path: str) -> int:
        with open(log_path, "ab") as lf:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=lf,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
            )
            return await proc.wait()

    async def _run_mac_job(self, job: JobRecord) -> None:
        log_path = Path(job.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        remote_dir = f"~/cluster-hub-jobs/{job.id}"
        remote_pid_file = f"/tmp/cluster-hub-{job.id}.pid"
        sync_dir = job.sync_dir.strip()

        header = (
            f"[cluster-hub] job={job.id} source={job.source_host}:{job.source_kind} "
            f"session={job.session_title or '-'} target=mac type={job.job_type} "
            f"sync_dir={sync_dir or '(none)'} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"[cluster-hub] cmd={job.command}\n"
            f"{'-' * 60}\n"
        )
        self._append_log(str(log_path), header)

        exit_code = -1
        try:
            if sync_dir:
                local_sync = Path(sync_dir).expanduser().resolve()
                if not local_sync.is_dir():
                    raise FileNotFoundError(f"sync_dir not found: {local_sync}")
                self._append_log(str(log_path), f"[cluster-hub] rsync push -> mac:{remote_dir}/\n")
                await self._run_subproc_logged(
                    ["ssh", "-o", "BatchMode=yes", "mac", f"mkdir -p {remote_dir}"],
                    str(log_path),
                )
                rc_push = await self._run_subproc_logged(
                    ["rsync", "-az", *RSYNC_EXCLUDES, f"{local_sync}/", f"mac:{remote_dir}/"],
                    str(log_path),
                )
                if rc_push != 0:
                    raise RuntimeError(f"rsync push failed with code {rc_push}")

            if sync_dir:
                workdir_expr = f"cd {remote_dir}"
            elif job.cwd:
                q_cwd = shlex.quote(job.cwd)
                workdir_expr = f"if [ -d {q_cwd} ]; then cd {q_cwd}; else echo '[cluster-hub] cwd not present on mac, using $HOME: '{q_cwd}; cd $HOME; fi"
            else:
                workdir_expr = "cd $HOME"
            remote_script = (
                f"echo $$ > {shlex.quote(remote_pid_file)}; "
                f"trap 'rm -f {shlex.quote(remote_pid_file)}' EXIT; "
                f"export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; "
                f"{workdir_expr} && ({job.command})"
            )
            with open(log_path, "ab") as lf:
                proc = await asyncio.create_subprocess_exec(
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "mac",
                    f"bash -lc {shlex.quote(remote_script)}",
                    stdout=lf,
                    stderr=asyncio.subprocess.STDOUT,
                    stdin=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._local_procs[job.id] = proc
                self.db.update_job(job.id, pid=proc.pid)
                exit_code = await proc.wait()

            if sync_dir and job.id not in self._cancelled_ids:
                local_sync = Path(sync_dir).expanduser().resolve()
                self._append_log(str(log_path), f"\n[cluster-hub] rsync pull <- mac:{remote_dir}/\n")
                await self._run_subproc_logged(
                    [
                        "rsync",
                        "-az",
                        "--exclude=.git",
                        "--exclude=.venv",
                        "--exclude=node_modules",
                        f"mac:{remote_dir}/",
                        f"{local_sync}/",
                    ],
                    str(log_path),
                )
        except Exception as exc:
            self._append_log(str(log_path), f"\n[cluster-hub] mac execution error: {exc}\n")
            exit_code = -1
        finally:
            self._local_procs.pop(job.id, None)

        finished = time.time()
        if job.id in self._cancelled_ids:
            self._cancelled_ids.discard(job.id)
            self._append_log(str(log_path), "\n[cluster-hub] job cancelled.\n")
            self.db.update_job(job.id, status="cancelled", exit_code=exit_code, finished_at=finished)
        elif exit_code == 0:
            self._append_log(str(log_path), "\n[cluster-hub] exited cleanly (code=0).\n")
            self.db.update_job(job.id, status="succeeded", exit_code=0, finished_at=finished)
            if job.started_at:
                self.db.record_duration_sample(job.duration_signature, job.target_assigned or "5080", finished - job.started_at)
        else:
            self._append_log(str(log_path), f"\n[cluster-hub] failed (code={exit_code}).\n")
            self.db.update_job(job.id, status="failed", exit_code=exit_code, finished_at=finished)

    async def cancel_job(self, job_id: str) -> JobRecord | None:
        job = self.db.get_job(job_id)
        if not job:
            return None
        if job.status in ("succeeded", "failed", "cancelled"):
            return job
        if job.status in ("queued", "blocked_external", "paused"):
            return self.db.update_job(
                job_id,
                status="cancelled",
                block_reason="",
                finished_at=time.time(),
            )

        self._cancelled_ids.add(job_id)
        if job.target_assigned == "mac":
            remote_pid_file = f"/tmp/cluster-hub-{job.id}.pid"
            kill_cmd = (
                f"if [ -f {shlex.quote(remote_pid_file)} ]; then "
                f"RPID=$(cat {shlex.quote(remote_pid_file)}); "
                f"pkill -TERM -P $RPID 2>/dev/null || true; "
                f"kill -TERM $RPID 2>/dev/null || true; "
                f"sleep 1; "
                f"pkill -KILL -P $RPID 2>/dev/null || true; "
                f"kill -KILL $RPID 2>/dev/null || true; "
                f"rm -f {shlex.quote(remote_pid_file)}; fi"
            )
            proc = await asyncio.create_subprocess_exec(
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "mac", kill_cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()

        local_proc = self._local_procs.get(job_id)
        if local_proc and local_proc.returncode is None:
            try:
                os.killpg(local_proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(local_proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    os.killpg(local_proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        elif job.pid:
            try:
                os.killpg(job.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        return self.db.update_job(
            job_id,
            status="cancelled",
            block_reason="",
            finished_at=time.time(),
        )

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick_once()
            except Exception as exc:
                print(f"[cluster-hub scheduler error] {exc}", flush=True)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self._loop_task:
            return
        self._stop_event.clear()
        self._loop_task = asyncio.create_task(self._run_loop(), name="cluster-scheduler")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._loop_task:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        for task in list(self._running_tasks.values()):
            task.cancel()
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks.values(), return_exceptions=True)
