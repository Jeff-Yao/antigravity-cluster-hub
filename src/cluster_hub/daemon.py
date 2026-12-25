from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import re
import secrets
import shlex
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from cluster_hub.config import ClusterConfig, ExternalWorkerConfig, get_cluster_config
from cluster_hub.db import ClusterDB, default_data_dir
from cluster_hub.estimator import format_duration_short, project_cluster_schedule
from cluster_hub.models import (
    ApplyScenarioRequest,
    BatchReassignRequest,
    ExternalHeartbeatRequest,
    JobActionRequest,
    JobRecord,
    NodeSnapshot,
    PauseNodeRequest,
    ScheduleEvent,
    SchedulePlanRequest,
    SessionSummary,
    SubmitJobRequest,
    UpdateSettingsRequest,
    WorkerControlByIdRequest,
    WorkerControlRequest,
)
from cluster_hub.progress import parse_progress_from_log
from cluster_hub.scheduler import ClusterScheduler, compute_recommendations
from cluster_hub.session_resolver import update_conversation_tags
from cluster_hub.telemetry import TelemetryCollector, _run_cmd_sync

DEFAULT_HOST = os.environ.get("CLUSTER_HUB_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("CLUSTER_HUB_PORT", "18790"))
APP_VERSION = "0.6.0"

_SAFE_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@-]*$")


def load_or_create_api_token(data_dir: Path | None = None) -> str:
    env_tok = os.environ.get("CLUSTER_HUB_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    base = (data_dir or default_data_dir()).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    tok_path = base / "api.token"
    if tok_path.exists():
        existing = tok_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 24:
            return existing
    token = secrets.token_urlsafe(32)
    tok_path.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(tok_path, 0o600)
    except OSError:
        pass
    return token


def is_loopback_ip(raw_ip: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw_ip.strip())
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return ip.is_loopback
    except ValueError:
        return False


def is_allowed_lan_ip(raw_ip: str, allowed_cidrs: list[str] | None = None) -> bool:
    cfg = get_cluster_config() if allowed_cidrs is None else None
    cidrs = allowed_cidrs if allowed_cidrs is not None else (cfg.allowed_cidrs if cfg else ["127.0.0.0/8", "::1/128"])
    try:
        ip = ipaddress.ip_address(raw_ip.strip())
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        for raw_net in cidrs:
            try:
                if ip in ipaddress.ip_network(raw_net, strict=False):
                    return True
            except ValueError:
                continue
        return False
    except ValueError:
        return False


def aggregate_sessions(jobs: list[JobRecord]) -> list[SessionSummary]:
    buckets: dict[str, SessionSummary] = {}
    for j in jobs:
        key = j.conversation_id or j.session_title or f"{j.source_host}:{j.source_kind}"
        if key not in buckets:
            buckets[key] = SessionSummary(
                key=key,
                conversation_id=j.conversation_id,
                session_title=j.session_title or j.session_label or (j.project_name or "未命名来源"),
                project_name=j.project_name,
                source_host=j.source_host,
                source_kind=j.source_kind,
            )
        b = buckets[key]
        b.total += 1
        if j.status == "running":
            b.running += 1
        elif j.status == "queued":
            b.queued += 1
        elif j.status == "blocked_external":
            b.blocked_external += 1
        elif j.status == "paused":
            b.paused += 1
        elif j.status == "succeeded":
            b.succeeded += 1
        elif j.status == "failed":
            b.failed += 1
    return sorted(
        buckets.values(),
        key=lambda s: (-(s.running + s.blocked_external + s.queued), -s.total, s.session_title),
    )


async def _run_reschedule_hook(cmd: str, job: JobRecord, event: ScheduleEvent) -> None:
    """Execute L2 reschedule callback command asynchronously with bounded timeout."""
    if not cmd or not cmd.strip():
        return
    env = {
        **os.environ,
        "CLUSTER_HUB_EVENT_JSON": json.dumps(event.model_dump(), ensure_ascii=False),
        "CLUSTER_HUB_JOB_ID": job.id,
        "CLUSTER_HUB_TARGET": job.target_assigned or job.target_requested,
        "CLUSTER_HUB_NOT_BEFORE": str(job.not_before or ""),
        "CLUSTER_HUB_QUEUE_ORDER": str(job.queue_order),
        "CLUSTER_HUB_REVISION": str(event.revision),
    }
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _out, err = await asyncio.wait_for(proc.communicate(), timeout=10.0)
            if proc.returncode != 0:
                print(
                    f"[cluster-hub hook] job={job.id} exit={proc.returncode} err={err.decode(errors='replace')[:160]}",
                    flush=True,
                )
        except asyncio.TimeoutError:
            proc.kill()
            print(f"[cluster-hub hook] job={job.id} timed out after 10s", flush=True)
    except OSError as exc:
        print(f"[cluster-hub hook] job={job.id} error={exc}", flush=True)


def create_app(
    db: ClusterDB | None = None,
    api_token: str | None = None,
    config: ClusterConfig | None = None,
) -> FastAPI:
    cfg = config or get_cluster_config()
    store = db or ClusterDB()
    token = api_token or load_or_create_api_token(store.data_dir)
    scheduler_ref: list[ClusterScheduler] = []
    telemetry = TelemetryCollector(
        get_managed_pgids=lambda: scheduler_ref[0].get_managed_pgids() if scheduler_ref else {},
        config=cfg,
    )
    scheduler = ClusterScheduler(store, telemetry)
    scheduler_ref.append(scheduler)
    bg_tasks: set[asyncio.Task[Any]] = set()
    worker_ctrl_locks: dict[str, asyncio.Lock] = {}

    def _get_worker_lock(wid: str) -> asyncio.Lock:
        lk = worker_ctrl_locks.get(wid)
        if lk is None:
            lk = asyncio.Lock()
            worker_ctrl_locks[wid] = lk
        return lk

    async def _execute_worker_control(
        w: ExternalWorkerConfig,
        action: Literal["pause", "resume"],
    ) -> tuple[bool, str]:
        if w.service_manager == "systemd_user":
            if not w.service_name:
                return False, "missing service_name"
            cmd_action = "stop" if action == "pause" else "start"
            rc, _out, err = await asyncio.to_thread(
                _run_cmd_sync, ["systemctl", "--user", cmd_action, w.service_name], 8.0
            )
            if rc != 0:
                return False, f"systemctl {cmd_action} {w.service_name} failed: {err.strip()[:200]}"
            return True, ""

        rn = cfg.remote_by_id(cfg.canonical_node_id(w.node_id))
        if not rn:
            return False, f"remote node not found for worker {w.id} (node_id={w.node_id})"

        if w.service_manager == "launchd":
            lbl = (w.service_name or "").strip()
            plist = (w.launchd_plist or "").strip()
            if not lbl or not _SAFE_LABEL_RE.fullmatch(lbl):
                return False, f"invalid launchd label: {lbl!r}"
            if not plist or "\n" in plist or "\r" in plist or "\x00" in plist:
                return False, "invalid or missing launchd_plist"
            if plist.startswith("~/"):
                plist_expr = '"$HOME"/' + shlex.quote(plist[2:])
            else:
                plist_expr = shlex.quote(plist)
            q_lbl = shlex.quote(lbl)
            if action == "pause":
                remote_cmd = (
                    f"UID_NUM=$(id -u); LBL={q_lbl}; PLIST={plist_expr}; "
                    '/bin/launchctl bootout "gui/$UID_NUM/$LBL" 2>/dev/null '
                    '|| /bin/launchctl bootout "gui/$UID_NUM" "$PLIST" 2>/dev/null '
                    '|| true; exit 0'
                )
            else:
                remote_cmd = (
                    f"UID_NUM=$(id -u); LBL={q_lbl}; PLIST={plist_expr}; "
                    'if [ ! -f "$PLIST" ]; then echo "plist not found: $PLIST" >&2; exit 2; fi; '
                    '/bin/launchctl enable "gui/$UID_NUM/$LBL" 2>/dev/null || true; '
                    'if /bin/launchctl print "gui/$UID_NUM/$LBL" >/dev/null 2>&1; then '
                    '/bin/launchctl kickstart -k "gui/$UID_NUM/$LBL"; '
                    'else /bin/launchctl bootstrap "gui/$UID_NUM" "$PLIST"; fi'
                )
            rc, _out, err = await asyncio.to_thread(
                _run_cmd_sync,
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", rn.ssh_host, remote_cmd],
                8.0,
            )
            if rc != 0:
                return False, f"launchctl {action} {lbl} failed: {err.strip()[:200]}"
            return True, ""

        if w.service_manager == "docker":
            cname = (w.docker_container or "").strip().lstrip("/")
            if not cname or not _SAFE_CONTAINER_RE.fullmatch(cname):
                return False, f"invalid docker_container: {cname!r}"
            dact = "stop" if action == "pause" else "start"
            q_name = shlex.quote(cname)
            remote_cmd = (
                'export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"; '
                'DBIN=$(command -v docker || echo /usr/local/bin/docker); '
                f'[ -x "$DBIN" ] || {{ echo "docker not found" >&2; exit 127; }}; '
                f'"$DBIN" {dact} -- {q_name}'
            )
            rc, _out, err = await asyncio.to_thread(
                _run_cmd_sync,
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", rn.ssh_host, remote_cmd],
                8.0,
            )
            if rc != 0:
                return False, f"docker {dact} {cname} failed: {err.strip()[:200]}"
            return True, ""

        return False, f"service_manager={w.service_manager} does not support remote control"

    async def _handle_worker_control(
        identifier: str,
        action: Literal["pause", "resume"],
    ) -> dict[str, Any]:
        try:
            worker = cfg.find_controllable_worker(identifier)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not worker:
            raise HTTPException(
                status_code=403,
                detail=f"Worker not in controllable whitelist or protected: {identifier}",
            )
        async with _get_worker_lock(worker.id):
            ok, err_msg = await _execute_worker_control(worker, action)
        if not ok:
            raise HTTPException(status_code=500, detail=err_msg)
        telemetry.trigger_refresh()
        return {
            "ok": True,
            "worker_id": worker.id,
            "service": worker.service_name or worker.docker_container,
            "service_manager": worker.service_manager,
            "action": action,
        }

    def _spawn_bg(coro) -> None:
        t = asyncio.create_task(coro)
        bg_tasks.add(t)
        t.add_done_callback(bg_tasks.discard)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.recover_stale_running()
        await telemetry.poll_local_once()
        telemetry.start()
        scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            await telemetry.stop()
            for t in list(bg_tasks):
                t.cancel()
            if bg_tasks:
                await asyncio.gather(*bg_tasks, return_exceptions=True)

    app = FastAPI(title="Antigravity Cluster Hub Daemon", version=APP_VERSION, lifespan=lifespan)
    app.state.db = store
    app.state.telemetry = telemetry
    app.state.scheduler = scheduler
    app.state.api_token = token
    app.state.config = cfg

    @app.middleware("http")
    async def lan_auth_middleware(request: Request, call_next):
        client_ip = request.client.host if request.client else ""
        if is_loopback_ip(client_ip):
            return await call_next(request)
        if not is_allowed_lan_ip(client_ip, cfg.allowed_cidrs):
            return JSONResponse({"ok": False, "error": "Forbidden: IP outside LAN/Tailscale allowlist"}, status_code=403)
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse({"ok": False, "error": "Forbidden: missing Bearer token"}, status_code=403)
        supplied = auth[7:].strip()
        if not hmac.compare_digest(supplied, token):
            return JSONResponse({"ok": False, "error": "Forbidden: invalid Bearer token"}, status_code=403)
        return await call_next(request)

    def _infer_wait_detail(
        job: JobRecord,
        nodes_by_id: dict[str, NodeSnapshot],
        running_by_node: dict[str, list[JobRecord]],
    ) -> str:
        if job.block_reason:
            return job.block_reason
        if job.not_before and job.not_before > time.time():
            return f"预约启动：{time.strftime('%H:%M', time.localtime(job.not_before))}"
        tgt = job.target_assigned or (
            job.target_requested
            if job.target_requested in ("5080", "mac")
            else ("5080" if job.job_type == "gpu" or job.vram_gb > 0 else "mac")
        )
        node = nodes_by_id.get(tgt)
        if tgt == "5080":
            cur_run = [r for r in running_by_node.get("5080", []) if r.job_type == "gpu" or r.vram_gb > 0]
            if cur_run:
                return f"等待当前任务「{cur_run[0].title}」结束"
            if job.vram_gb > 0 and node and node.vram_free_mb is not None:
                need_mb = int(job.vram_gb * 1024)
                if node.vram_free_mb < need_mb:
                    return f"等待释放 {job.vram_gb:g}GB 显存（当前可用 {node.vram_free_mb / 1024:.1f}GB）"
            return "等待调度周期放行"
        if node and not node.online:
            return f"等待 {cfg.host_label(tgt)} 节点上线"
        return f"等待 {cfg.host_label(tgt)} 空闲槽位"

    def _dispatch_writebacks(updated_jobs: list[JobRecord], events: list[ScheduleEvent]) -> None:
        ev_by_job = {e.job_id: e for e in events}
        for job in updated_jobs:
            ev = ev_by_job.get(job.id)
            if not ev:
                continue
            # L2: job-level and global callback hooks
            if job.on_reschedule_cmd:
                _spawn_bg(_run_reschedule_hook(job.on_reschedule_cmd, job, ev))
            if cfg.schedule_hook_cmd:
                _spawn_bg(_run_reschedule_hook(cfg.schedule_hook_cmd, job, ev))
            # L4: optional ConversationService tag sync
            if cfg.enable_conversation_tags and job.conversation_id:
                tgt = job.target_assigned or job.target_requested
                _spawn_bg(asyncio.to_thread(update_conversation_tags, job.conversation_id, f"hub:{tgt}"))

    def _build_state() -> dict[str, Any]:
        jobs = store.list_jobs(limit=150)
        settings = store.get_settings()
        nodes = telemetry.get_all_snapshots()
        nodes_by_id = {n.id: n for n in nodes}
        running_by_node: dict[str, list[JobRecord]] = {"5080": [], "mac": []}
        for j in jobs:
            if j.status == "running" and j.target_assigned in running_by_node:
                running_by_node[j.target_assigned].append(j)
        for j in jobs:
            if j.status == "running":
                j.progress = parse_progress_from_log(store.read_logs(j.id, tail=40), started_at=j.started_at)
            elif j.status in ("queued", "blocked_external"):
                j.wait_detail = _infer_wait_detail(j, nodes_by_id, running_by_node)

        stats_map = store.get_all_duration_stats()
        sec_node = cfg.secondary_compute_node()
        ext_acts = telemetry.get_external_activities()
        project_cluster_schedule(
            jobs=jobs,
            nodes=nodes,
            stats_map=stats_map,
            settings=settings,
            primary_node_id=cfg.local_node.id,
            secondary_node_id=sec_node.id if sec_node else None,
            primary_cpu_slots=cfg.local_node.cpu_slots,
            external_activities=ext_acts,
        )

        for n in nodes:
            if n.id == "5080" or n.id == cfg.local_node.id:
                n.paused = settings.get("paused_5080", "0") in ("1", "true", "yes")
            elif n.id == "mac" or (sec_node and n.id == sec_node.id):
                n.paused = settings.get("paused_mac", "0") in ("1", "true", "yes")
            n.running_jobs = sum(
                1 for j in jobs if j.status == "running" and j.target_assigned == n.id
            )
            n.queued_jobs = sum(
                1
                for j in jobs
                if j.status in ("queued", "blocked_external")
                and (j.target_assigned == n.id or (j.target_assigned is None and j.target_requested == n.id))
            )
        scheduled_tasks = telemetry.get_scheduled_tasks()
        mac_conc = int(settings.get("mac_max_concurrency", "2") or 2)
        recs = compute_recommendations(nodes, jobs, mac_max_concurrency=mac_conc, external_activities=ext_acts)
        sessions = aggregate_sessions(jobs)
        events = store.list_schedule_events(limit=20)
        duration_stats_summary = [
            {
                "signature": v["signature"],
                "target_node": v["target_node"],
                "ema_sec": round(v["ema_sec"], 1),
                "ema_label": format_duration_short(v["ema_sec"]),
                "sample_count": v["sample_count"],
            }
            for v in sorted(stats_map.values(), key=lambda x: -x["updated_at"])[:20]
        ]
        return {
            "timestamp": time.time(),
            "version": APP_VERSION,
            "schedule_revision": int(settings.get("schedule_revision", "0") or 0),
            "nodes": [n.model_dump() for n in nodes],
            "jobs": [j.model_dump() for j in jobs],
            "external_activities": [a.model_dump() for a in ext_acts],
            "scheduled_tasks": [t.model_dump() for t in scheduled_tasks],
            "recommendations": [r.model_dump() for r in recs],
            "sessions": [s.model_dump() for s in sessions],
            "schedule_events": [e.model_dump() for e in events],
            "duration_stats": duration_stats_summary,
            "settings": settings,
            "summary": {
                "running": sum(1 for j in jobs if j.status == "running"),
                "queued": sum(1 for j in jobs if j.status == "queued"),
                "blocked_external": sum(1 for j in jobs if j.status == "blocked_external"),
                "paused": sum(1 for j in jobs if j.status == "paused"),
                "succeeded": sum(1 for j in jobs if j.status == "succeeded"),
                "failed": sum(1 for j in jobs if j.status == "failed"),
                "external_active": sum(1 for a in ext_acts if a.status in ("active", "queued")),
                "scheduled_tasks": len(scheduled_tasks),
            },
        }

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "service": "antigravity-cluster-hub", "version": APP_VERSION, "timestamp": time.time()}

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return _build_state()

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        jobs = store.list_jobs(limit=200)
        return {"ok": True, "sessions": [s.model_dump() for s in aggregate_sessions(jobs)]}

    @app.post("/api/jobs")
    async def submit_job(req: SubmitJobRequest) -> dict[str, Any]:
        job = store.create_job(req)
        return {"ok": True, "job": job.model_dump()}

    @app.post("/api/jobs/batch_reassign")
    async def batch_reassign(req: BatchReassignRequest) -> dict[str, Any]:
        targets: list[JobRecord] = []
        for jid in req.job_ids:
            job = store.get_job(jid)
            if job and job.status in ("queued", "blocked_external", "paused"):
                if req.target == "mac" and (not job.migratable or job.job_type == "gpu" or job.vram_gb > 0):
                    raise HTTPException(
                        status_code=400,
                        detail=f"GPU/不可迁移任务「{job.title}」无法改派至 Mac",
                    )
                targets.append(job)
        updated: list[dict[str, Any]] = []
        for job in targets:
            u = store.update_job(
                job.id,
                target_requested=req.target,
                target_assigned=req.target,
                status="queued" if job.status == "blocked_external" else job.status,
                block_reason="",
            )
            if u:
                updated.append(u.model_dump())
        return {"ok": True, "updated": updated}

    @app.post("/api/schedule/plan")
    async def apply_schedule_plan(req: SchedulePlanRequest) -> dict[str, Any]:
        try:
            rev, updated_jobs, events = store.apply_schedule_plan(req.items, source=req.source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated_jobs:
            _dispatch_writebacks(updated_jobs, events)
        state = _build_state()
        return {
            "ok": True,
            "revision": rev,
            "updated": [j.model_dump() for j in updated_jobs],
            "events": [e.model_dump() for e in events],
            "state": state,
        }

    @app.get("/api/schedule/events")
    async def get_schedule_events(
        limit: int = Query(default=30, ge=1, le=200),
        conversation_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        events = store.list_schedule_events(limit=limit, conversation_id=conversation_id)
        return {"ok": True, "events": [e.model_dump() for e in events]}

    @app.get("/api/jobs")
    async def list_jobs(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        state = _build_state()
        jobs = state["jobs"]
        if status and status != "all":
            jobs = [j for j in jobs if j["status"] == status]
        return {"ok": True, "jobs": jobs[:limit], "schedule_events": state["schedule_events"][:5]}

    @app.get("/api/jobs/{job_id}/logs")
    async def get_logs(job_id: str, tail: int = Query(default=200, ge=1, le=2000)) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {
            "ok": True,
            "job_id": job_id,
            "status": job.status,
            "logs": store.read_logs(job_id, tail=tail),
        }

    @app.post("/api/jobs/{job_id}/action")
    async def job_action(job_id: str, req: JobActionRequest) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        act = req.action
        if act == "cancel":
            updated = await scheduler.cancel_job(job_id)
        elif act == "pause":
            if job.status in ("queued", "blocked_external"):
                updated = store.update_job(job_id, status="paused", block_reason="已手动暂停")
            else:
                raise HTTPException(status_code=400, detail=f"Cannot pause job in status={job.status}")
        elif act == "resume":
            if job.status == "paused":
                updated = store.update_job(job_id, status="queued", block_reason="")
            else:
                raise HTTPException(status_code=400, detail=f"Cannot resume job in status={job.status}")
        elif act == "priority_up":
            updated = store.update_job(job_id, priority=min(1000, job.priority + 10))
        elif act == "priority_down":
            updated = store.update_job(job_id, priority=max(0, job.priority - 10))
        elif act == "promote_top":
            if job.status in ("queued", "blocked_external", "paused"):
                updated = store.update_job(job_id, tier=0, priority=max(job.priority, 100), queue_order=0.1)
            else:
                raise HTTPException(status_code=400, detail=f"Cannot promote job in status={job.status}")
        elif act in ("reassign_5080", "reassign_mac"):
            if job.status not in ("queued", "blocked_external", "paused"):
                raise HTTPException(status_code=400, detail=f"Cannot reassign job in status={job.status}")
            new_target = "5080" if act == "reassign_5080" else "mac"
            if new_target == "mac" and (not job.migratable or job.job_type == "gpu" or job.vram_gb > 0):
                raise HTTPException(
                    status_code=400,
                    detail=f"GPU/不可迁移任务「{job.title}」无法改派至 Mac",
                )
            updated = store.update_job(
                job_id,
                target_requested=new_target,
                target_assigned=new_target,
                status="queued" if job.status == "blocked_external" else job.status,
                block_reason="",
            )
        elif act == "retry":
            retry_req = SubmitJobRequest(
                title=f"{job.title} (retry)",
                command=job.command,
                cwd=job.cwd,
                target=job.target_requested,
                job_type=job.job_type,
                vram_gb=job.vram_gb,
                allow_shared=job.allow_shared,
                priority=job.priority,
                sync_dir=job.sync_dir,
                session_label=job.session_label,
                source_kind=job.source_kind,
                source_host=job.source_host,
                conversation_id=job.conversation_id,
                session_title=job.session_title,
                project_name=job.project_name,
                human_summary=job.human_summary,
                tier=job.tier,
                migratable=job.migratable,
                estimated_duration_sec=job.estimated_duration_sec,
                on_reschedule_cmd=job.on_reschedule_cmd,
            )
            updated = store.create_job(retry_req)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported action: {act}")
        return {"ok": True, "job": updated.model_dump() if updated else None}

    @app.post("/api/external/heartbeat")
    async def upsert_external_heartbeat(req: ExternalHeartbeatRequest) -> dict[str, Any]:
        act = telemetry.upsert_heartbeat(req)
        return {"ok": True, "activity": act.model_dump()}

    @app.delete("/api/external/heartbeat/{activity_id}")
    async def delete_external_heartbeat(activity_id: str) -> dict[str, Any]:
        removed = telemetry.remove_heartbeat(activity_id)
        return {"ok": True, "removed": removed}

    @app.post("/api/workers/control")
    async def control_worker_by_id(req: WorkerControlByIdRequest) -> dict[str, Any]:
        return await _handle_worker_control(req.worker_id, req.action)

    @app.post("/api/workers/{service_name}/control")
    async def control_worker(service_name: str, req: WorkerControlRequest) -> dict[str, Any]:
        return await _handle_worker_control(service_name, req.action)

    @app.post("/api/nodes/{node_id}/pause")
    async def pause_node(node_id: str, req: PauseNodeRequest) -> dict[str, Any]:
        sec_node = cfg.secondary_compute_node()
        if node_id in ("5080", cfg.local_node.id):
            setting_key = "paused_5080"
        elif node_id == "mac" or (sec_node and node_id == sec_node.id):
            setting_key = "paused_mac"
        else:
            raise HTTPException(status_code=400, detail=f"Node does not support queue pause: {node_id}")
        store.set_setting(setting_key, "1" if req.paused else "0")
        return {"ok": True, "node": node_id, "paused": req.paused}

    @app.post("/api/scenario")
    async def apply_scenario(req: ApplyScenarioRequest) -> dict[str, Any]:
        scenario = req.scenario
        actions: list[str] = []
        warnings: list[str] = []
        worker_action: Literal["pause", "resume"] = "resume" if scenario == "service" else "pause"
        worker_verb = "恢复" if scenario == "service" else "暂停"
        target_workers = [
            w
            for w in cfg.external_workers
            if cfg.is_same_node(w.node_id, cfg.local_node.id)
            and w.source_kind == "cloud_web"
            and w.can_control
            and cfg.find_controllable_worker(w.id) is not None
        ]
        for w in target_workers:
            async with _get_worker_lock(w.id):
                ok, err_msg = await _execute_worker_control(w, worker_action)
            if ok:
                actions.append(f"{worker_verb} {w.service_name or w.id}")
            else:
                warnings.append(f"{w.service_name or w.id}: {err_msg[:120]}")

        store.set_setting("paused_5080", "0")
        store.set_setting("paused_mac", "0")
        actions.append("恢复所有计算节点队列调度")

        if scenario == "night_drain":
            resumed = 0
            for j in store.list_jobs(status="paused", limit=200):
                store.update_job(j.id, status="queued", block_reason="")
                resumed += 1
            if resumed:
                actions.append(f"恢复 {resumed} 个暂停任务入队")

        store.set_setting("active_scenario", scenario)
        telemetry.trigger_refresh()
        return {
            "ok": True,
            "scenario": scenario,
            "actions": actions,
            "warnings": warnings,
        }

    @app.post("/api/settings")
    async def update_settings(req: UpdateSettingsRequest) -> dict[str, Any]:
        for key, value in req.model_dump(exclude_none=True).items():
            store.set_setting(key, str(value))
        return {"ok": True, "settings": store.get_settings()}

    @app.post("/api/refresh")
    async def refresh() -> dict[str, Any]:
        telemetry.trigger_refresh()
        return {"ok": True}

    return app


app = create_app()


def main() -> None:
    uvicorn.run(app, host=DEFAULT_HOST, port=DEFAULT_PORT, log_level="warning")


if __name__ == "__main__":
    main()
