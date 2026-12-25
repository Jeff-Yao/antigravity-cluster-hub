from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from cluster_hub.estimator import (
    EMA_NEW_WEIGHT,
    EMA_PREV_WEIGHT,
    compute_duration_signature,
    format_duration_short,
)
from cluster_hub.models import (
    DEFAULT_SETTINGS,
    JobRecord,
    ScheduleEvent,
    SchedulePlanItem,
    SubmitJobRequest,
)
from cluster_hub.session_resolver import (
    build_human_summary,
    format_direction,
    infer_project_from_path,
)

# Columns added in Cluster Hub v2 (migrated safely if missing)
_V2_COLUMNS: list[tuple[str, str]] = [
    ("source_kind", "TEXT NOT NULL DEFAULT 'antigravity_session'"),
    ("source_host", "TEXT NOT NULL DEFAULT '5080'"),
    ("conversation_id", "TEXT NOT NULL DEFAULT ''"),
    ("session_title", "TEXT NOT NULL DEFAULT ''"),
    ("project_name", "TEXT NOT NULL DEFAULT ''"),
    ("human_summary", "TEXT NOT NULL DEFAULT ''"),
    ("tier", "INTEGER NOT NULL DEFAULT 2"),
    ("migratable", "INTEGER NOT NULL DEFAULT 0"),
]

# Columns added in Cluster Hub v3/v4 (ETA & Gantt scheduling)
_V3_COLUMNS: list[tuple[str, str]] = [
    ("queue_order", "REAL NOT NULL DEFAULT 0.0"),
    ("estimated_duration_sec", "INTEGER"),
    ("not_before", "REAL"),
    ("duration_signature", "TEXT NOT NULL DEFAULT ''"),
    ("on_reschedule_cmd", "TEXT NOT NULL DEFAULT ''"),
    ("schedule_revision", "INTEGER NOT NULL DEFAULT 0"),
]


def default_data_dir() -> Path:
    env = os.environ.get("CLUSTER_HUB_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "antigravity-cluster-hub"


def resolve_initial_target(req: SubmitJobRequest) -> str | None:
    if req.target in ("5080", "mac"):
        return req.target
    if req.job_type == "gpu" or req.vram_gb > 0:
        return "5080"
    return None  # Resolved dynamically by scheduler based on secondary node availability.


class ClusterDB:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or default_data_dir()).expanduser().resolve()
        self.logs_dir = self.data_dir / "logs"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "cluster_hub.db"
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    command TEXT NOT NULL,
                    cwd TEXT NOT NULL DEFAULT '',
                    target_requested TEXT NOT NULL,
                    target_assigned TEXT,
                    job_type TEXT NOT NULL,
                    vram_gb REAL NOT NULL DEFAULT 0.0,
                    allow_shared INTEGER NOT NULL DEFAULT 0,
                    priority INTEGER NOT NULL DEFAULT 50,
                    sync_dir TEXT NOT NULL DEFAULT '',
                    session_label TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    block_reason TEXT NOT NULL DEFAULT '',
                    pid INTEGER,
                    remote_pid INTEGER,
                    exit_code INTEGER,
                    log_path TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    source_kind TEXT NOT NULL DEFAULT 'antigravity_session',
                    source_host TEXT NOT NULL DEFAULT '5080',
                    conversation_id TEXT NOT NULL DEFAULT '',
                    session_title TEXT NOT NULL DEFAULT '',
                    project_name TEXT NOT NULL DEFAULT '',
                    human_summary TEXT NOT NULL DEFAULT '',
                    tier INTEGER NOT NULL DEFAULT 2,
                    migratable INTEGER NOT NULL DEFAULT 0,
                    queue_order REAL NOT NULL DEFAULT 0.0,
                    estimated_duration_sec INTEGER,
                    not_before REAL,
                    duration_signature TEXT NOT NULL DEFAULT '',
                    on_reschedule_cmd TEXT NOT NULL DEFAULT '',
                    schedule_revision INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            for col_name, col_def in _V2_COLUMNS + _V3_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")

            # Backfill queue_order for legacy rows so ordering matches FIFO created_at
            conn.execute("UPDATE jobs SET queue_order = created_at WHERE queue_order = 0.0")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS duration_stats (
                    signature TEXT NOT NULL,
                    target_node TEXT NOT NULL,
                    ema_sec REAL NOT NULL,
                    last_sec REAL NOT NULL,
                    min_sec REAL NOT NULL,
                    max_sec REAL NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (signature, target_node)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schedule_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    revision INTEGER NOT NULL,
                    job_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_tier_order_prio "
                "ON jobs(status, tier ASC, queue_order ASC, priority DESC, created_at ASC)"
            )
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )

    def recover_stale_running(self) -> int:
        """Mark jobs left in 'running' from a previous daemon instance as failed."""
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status='failed',
                    block_reason='守护进程重启中断',
                    finished_at=?,
                    pid=NULL,
                    remote_pid=NULL
                WHERE status='running'
                """,
                (now,),
            )
            return cur.rowcount

    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        keys = set(row.keys())
        source_kind = row["source_kind"] if "source_kind" in keys and row["source_kind"] else "antigravity_session"
        source_host = row["source_host"] if "source_host" in keys and row["source_host"] else "5080"
        target_assigned = row["target_assigned"]
        target_requested = row["target_requested"]
        job_type = row["job_type"]
        vram_gb = float(row["vram_gb"])
        title = row["title"]
        command = row["command"]
        cwd = row["cwd"]
        created_at = float(row["created_at"])
        project_name = (
            row["project_name"]
            if "project_name" in keys and row["project_name"]
            else infer_project_from_path(cwd)
        )
        session_title = (
            row["session_title"]
            if "session_title" in keys and row["session_title"]
            else (row["session_label"] or "")
        )
        human_summary = (
            row["human_summary"]
            if "human_summary" in keys and row["human_summary"]
            else build_human_summary(title, command, job_type, target_assigned or target_requested, vram_gb)
        )
        direction = format_direction(source_kind, source_host, target_assigned or target_requested)
        q_order = float(row["queue_order"]) if "queue_order" in keys and row["queue_order"] else created_at
        dur_sig = (
            row["duration_signature"]
            if "duration_signature" in keys and row["duration_signature"]
            else compute_duration_signature(project_name, job_type, command)
        )
        return JobRecord(
            id=row["id"],
            title=title,
            command=command,
            cwd=cwd,
            target_requested=target_requested,
            target_assigned=target_assigned,
            job_type=job_type,
            vram_gb=vram_gb,
            allow_shared=bool(row["allow_shared"]),
            priority=int(row["priority"]),
            sync_dir=row["sync_dir"],
            session_label=row["session_label"],
            status=row["status"],
            block_reason=row["block_reason"] or "",
            pid=row["pid"],
            remote_pid=row["remote_pid"],
            exit_code=row["exit_code"],
            log_path=row["log_path"] or "",
            created_at=created_at,
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            source_kind=source_kind,
            source_host=source_host,
            conversation_id=row["conversation_id"] if "conversation_id" in keys else "",
            session_title=session_title,
            project_name=project_name,
            human_summary=human_summary,
            tier=int(row["tier"]) if "tier" in keys and row["tier"] is not None else 2,
            migratable=bool(row["migratable"]) if "migratable" in keys else (job_type != "gpu"),
            direction=direction,
            queue_order=q_order,
            estimated_duration_sec=row["estimated_duration_sec"] if "estimated_duration_sec" in keys else None,
            not_before=row["not_before"] if "not_before" in keys else None,
            duration_signature=dur_sig,
            on_reschedule_cmd=row["on_reschedule_cmd"] if "on_reschedule_cmd" in keys and row["on_reschedule_cmd"] else "",
            schedule_revision=int(row["schedule_revision"]) if "schedule_revision" in keys and row["schedule_revision"] is not None else 0,
        )

    def create_job(self, req: SubmitJobRequest) -> JobRecord:
        now = time.time()
        job_id = f"job-{uuid.uuid4().hex[:6]}"
        log_path = str(self.logs_dir / f"{job_id}.log")
        assigned = resolve_initial_target(req)
        vram_gb = req.vram_gb
        if req.job_type != "gpu" and req.target == "auto" and vram_gb == 8.0:
            vram_gb = 0.0
        migratable = req.migratable if req.migratable is not None else (req.job_type != "gpu" and vram_gb <= 0)
        project_name = req.project_name.strip() or infer_project_from_path(req.cwd.strip())
        session_title = req.session_title.strip() or req.session_label.strip()
        human_summary = req.human_summary.strip() or build_human_summary(
            req.title.strip(), req.command, req.job_type, assigned or req.target, vram_gb
        )
        duration_signature = compute_duration_signature(project_name, req.job_type, req.command)

        with self._lock, self._connect() as conn:
            while conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                job_id = f"job-{uuid.uuid4().hex[:6]}"
                log_path = str(self.logs_dir / f"{job_id}.log")
            conn.execute(
                """
                INSERT INTO jobs (
                    id, title, command, cwd, target_requested, target_assigned,
                    job_type, vram_gb, allow_shared, priority, sync_dir, session_label,
                    status, block_reason, pid, remote_pid, exit_code, log_path,
                    created_at, started_at, finished_at,
                    source_kind, source_host, conversation_id, session_title,
                    project_name, human_summary, tier, migratable,
                    queue_order, estimated_duration_sec, not_before,
                    duration_signature, on_reschedule_cmd, schedule_revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', '', NULL, NULL, NULL, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    job_id,
                    req.title.strip(),
                    req.command,
                    req.cwd.strip(),
                    req.target,
                    assigned,
                    req.job_type,
                    vram_gb,
                    1 if req.allow_shared else 0,
                    req.priority,
                    req.sync_dir.strip(),
                    req.session_label.strip() or session_title,
                    log_path,
                    now,
                    req.source_kind,
                    req.source_host,
                    req.conversation_id.strip(),
                    session_title,
                    project_name,
                    human_summary,
                    int(req.tier),
                    1 if migratable else 0,
                    now,
                    req.estimated_duration_sec,
                    req.not_before,
                    duration_signature,
                    req.on_reschedule_cmd.strip(),
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return self._row_to_job(row)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        """List jobs with pending jobs ordered identically to the scheduler (FIFO by queue_order)."""
        limit = max(1, min(limit, 500))
        with self._lock, self._connect() as conn:
            order_sql = """
                ORDER BY
                    CASE status
                        WHEN 'running' THEN 0
                        WHEN 'blocked_external' THEN 1
                        WHEN 'queued' THEN 2
                        WHEN 'paused' THEN 3
                        ELSE 4
                    END,
                    CASE WHEN status IN ('queued', 'blocked_external') THEN tier ELSE 0 END ASC,
                    CASE WHEN status IN ('queued', 'blocked_external') THEN queue_order ELSE 0 END ASC,
                    CASE WHEN status IN ('queued', 'blocked_external') THEN -priority ELSE 0 END ASC,
                    CASE WHEN status IN ('queued', 'blocked_external') THEN created_at ELSE -COALESCE(finished_at, created_at) END ASC
                LIMIT ?
            """
            if status and status != "all":
                rows = conn.execute(
                    f"SELECT * FROM jobs WHERE status=? {order_sql}",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(f"SELECT * FROM jobs {order_sql}", (limit,)).fetchall()
            return [self._row_to_job(r) for r in rows]

    def get_pending_jobs(self) -> list[JobRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('queued', 'blocked_external')
                ORDER BY tier ASC, queue_order ASC, priority DESC, created_at ASC
                """
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def get_running_jobs(self) -> list[JobRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status='running' ORDER BY started_at ASC"
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def update_job(self, job_id: str, **fields: Any) -> JobRecord | None:
        allowed = {
            "target_requested",
            "target_assigned",
            "status",
            "block_reason",
            "pid",
            "remote_pid",
            "exit_code",
            "priority",
            "started_at",
            "finished_at",
            "tier",
            "migratable",
            "session_title",
            "project_name",
            "human_summary",
            "queue_order",
            "estimated_duration_sec",
            "not_before",
            "duration_signature",
            "on_reschedule_cmd",
            "schedule_revision",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_job(job_id)
        if "migratable" in updates:
            updates["migratable"] = 1 if updates["migratable"] else 0
        cols = ", ".join(f"{k}=?" for k in updates.keys())
        vals = list(updates.values()) + [job_id]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", vals)
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def try_claim_job(self, job_id: str, target_assigned: str) -> bool:
        """Atomically transition a pending job to 'running'."""
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status='running',
                    target_assigned=?,
                    block_reason='',
                    started_at=?,
                    finished_at=NULL,
                    exit_code=NULL
                WHERE id=? AND status IN ('queued', 'blocked_external')
                """,
                (target_assigned, now, job_id),
            )
            return cur.rowcount == 1

    def record_duration_sample(self, signature: str, target_node: str, actual_sec: float) -> dict[str, Any] | None:
        """Update EMA runtime stats for a completed job when duration >= 5s."""
        if not signature or not target_node or actual_sec < 5.0:
            return None
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT ema_sec, min_sec, max_sec, sample_count FROM duration_stats WHERE signature=? AND target_node=?",
                (signature, target_node),
            ).fetchone()
            if row is None:
                ema = float(actual_sec)
                min_s = float(actual_sec)
                max_s = float(actual_sec)
                cnt = 1
                conn.execute(
                    """
                    INSERT INTO duration_stats (signature, target_node, ema_sec, last_sec, min_sec, max_sec, sample_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (signature, target_node, ema, actual_sec, min_s, max_s, cnt, now),
                )
            else:
                ema = EMA_PREV_WEIGHT * float(row["ema_sec"]) + EMA_NEW_WEIGHT * float(actual_sec)
                min_s = min(float(row["min_sec"]), float(actual_sec))
                max_s = max(float(row["max_sec"]), float(actual_sec))
                cnt = int(row["sample_count"]) + 1
                conn.execute(
                    """
                    UPDATE duration_stats
                    SET ema_sec=?, last_sec=?, min_sec=?, max_sec=?, sample_count=?, updated_at=?
                    WHERE signature=? AND target_node=?
                    """,
                    (ema, actual_sec, min_s, max_s, cnt, now, signature, target_node),
                )
            return {
                "signature": signature,
                "target_node": target_node,
                "ema_sec": round(ema, 1),
                "last_sec": round(actual_sec, 1),
                "sample_count": cnt,
            }

    def get_all_duration_stats(self) -> dict[tuple[str, str], dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM duration_stats").fetchall()
            out: dict[tuple[str, str], dict[str, Any]] = {}
            for r in rows:
                out[(r["signature"], r["target_node"])] = {
                    "signature": r["signature"],
                    "target_node": r["target_node"],
                    "ema_sec": float(r["ema_sec"]),
                    "last_sec": float(r["last_sec"]),
                    "min_sec": float(r["min_sec"]),
                    "max_sec": float(r["max_sec"]),
                    "sample_count": int(r["sample_count"]),
                    "updated_at": float(r["updated_at"]),
                }
            return out

    def apply_schedule_plan(
        self,
        items: list[SchedulePlanItem],
        source: str = "gantt",
    ) -> tuple[int, list[JobRecord], list[ScheduleEvent]]:
        """Atomically apply a batch of Gantt drag-and-drop scheduling mutations.

        Raises ValueError on invalid mutations (e.g., moving a running job or
        migrating a non-migratable GPU job to a non-GPU node).
        """
        now = time.time()
        with self._lock, self._connect() as conn:
            rev_row = conn.execute("SELECT value FROM settings WHERE key='schedule_revision'").fetchone()
            new_rev = (int(rev_row["value"]) if rev_row else 0) + 1
            updated_jobs: list[JobRecord] = []
            events: list[ScheduleEvent] = []

            for item in items:
                row = conn.execute("SELECT * FROM jobs WHERE id=?", (item.job_id,)).fetchone()
                if not row:
                    raise ValueError(f"任务不存在: {item.job_id}")
                job = self._row_to_job(row)
                changes: dict[str, Any] = {}
                summary_parts: list[str] = []

                if job.status in ("succeeded", "failed", "cancelled"):
                    raise ValueError(f"已完成/已取消的任务「{job.title}」不可重排")

                if job.status == "running":
                    if item.target_assigned and item.target_assigned != job.target_assigned:
                        raise ValueError(f"运行中任务「{job.title}」不可直接跨节点迁移，请先终止后重跑")
                    if item.not_before is not None or item.clear_not_before:
                        raise ValueError(f"运行中任务「{job.title}」不可修改预约启动时间")
                    if item.estimated_duration_sec is not None:
                        changes["estimated_duration_sec"] = int(item.estimated_duration_sec)
                        summary_parts.append(
                            f"调整预估时长为 {format_duration_short(item.estimated_duration_sec)}"
                        )
                else:
                    if item.target_assigned and item.target_assigned != (job.target_assigned or job.target_requested):
                        if item.target_assigned == "mac" and (not job.migratable or job.job_type == "gpu" or job.vram_gb > 0):
                            raise ValueError(f"GPU/不可迁移任务「{job.title}」无法改派至 Mac")
                        changes["target_requested"] = item.target_assigned
                        changes["target_assigned"] = item.target_assigned
                        if job.status == "blocked_external":
                            changes["status"] = "queued"
                            changes["block_reason"] = ""
                        summary_parts.append(f"改派至 {item.target_assigned}")
                    if item.queue_order is not None and abs(item.queue_order - job.queue_order) > 1e-6:
                        changes["queue_order"] = float(item.queue_order)
                        summary_parts.append("调整排队顺序")
                    if item.clear_not_before:
                        if job.not_before is not None:
                            changes["not_before"] = None
                            changes["block_reason"] = ""
                            summary_parts.append("取消预约延迟")
                    elif item.not_before is not None:
                        changes["not_before"] = float(item.not_before)
                        ts_lbl = time.strftime("%H:%M", time.localtime(item.not_before))
                        summary_parts.append(f"预约 {ts_lbl} 启动")
                    if item.estimated_duration_sec is not None and item.estimated_duration_sec != job.estimated_duration_sec:
                        changes["estimated_duration_sec"] = int(item.estimated_duration_sec)
                        summary_parts.append(
                            f"预估时长设为 {format_duration_short(item.estimated_duration_sec)}"
                        )
                    if item.tier is not None and item.tier != job.tier:
                        changes["tier"] = int(item.tier)
                        summary_parts.append(f"优先级调为 P{item.tier}")

                if not changes:
                    continue

                changes["schedule_revision"] = new_rev
                cols = ", ".join(f"{k}=?" for k in changes.keys())
                vals = list(changes.values()) + [job.id]
                conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", vals)
                new_row = conn.execute("SELECT * FROM jobs WHERE id=?", (job.id,)).fetchone()
                new_job = self._row_to_job(new_row)
                updated_jobs.append(new_job)

                summary = f"「{job.title}」" + "，".join(summary_parts)
                payload_json = json.dumps(
                    {
                        "source": source,
                        "changes": changes,
                        "target": new_job.target_assigned or new_job.target_requested,
                        "not_before": new_job.not_before,
                    },
                    ensure_ascii=False,
                )
                cur = conn.execute(
                    """
                    INSERT INTO schedule_events (revision, job_id, conversation_id, action, summary, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_rev, job.id, job.conversation_id, "reschedule", summary, payload_json, now),
                )
                events.append(
                    ScheduleEvent(
                        id=int(cur.lastrowid or 0),
                        revision=new_rev,
                        job_id=job.id,
                        conversation_id=job.conversation_id,
                        action="reschedule",
                        summary=summary,
                        payload_json=payload_json,
                        created_at=now,
                    )
                )

            if updated_jobs:
                conn.execute(
                    """
                    INSERT INTO settings (key, value) VALUES ('schedule_revision', ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value
                    """,
                    (str(new_rev),),
                )
            else:
                new_rev = max(0, new_rev - 1)

            return new_rev, updated_jobs, events

    def list_schedule_events(
        self,
        limit: int = 30,
        conversation_id: str | None = None,
    ) -> list[ScheduleEvent]:
        limit = max(1, min(limit, 200))
        with self._lock, self._connect() as conn:
            if conversation_id:
                rows = conn.execute(
                    "SELECT * FROM schedule_events WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM schedule_events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                ScheduleEvent(
                    id=int(r["id"]),
                    revision=int(r["revision"]),
                    job_id=r["job_id"],
                    conversation_id=r["conversation_id"] or "",
                    action=r["action"],
                    summary=r["summary"],
                    payload_json=r["payload_json"] or "{}",
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]

    def get_settings(self) -> dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            out = dict(DEFAULT_SETTINGS)
            for row in rows:
                out[row["key"]] = row["value"]
            return out

    def get_setting_int(self, key: str, default: int) -> int:
        try:
            return int(self.get_settings().get(key, str(default)))
        except ValueError:
            return default

    def get_setting_bool(self, key: str, default: bool = False) -> bool:
        val = self.get_settings().get(key, "1" if default else "0").strip().lower()
        return val in ("1", "true", "yes", "on")

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, str(value)),
            )

    def read_logs(self, job_id: str, tail: int = 200) -> str:
        job = self.get_job(job_id)
        if not job or not job.log_path:
            return ""
        p = Path(job.log_path)
        if not p.exists():
            return ""
        tail = max(1, min(tail, 2000))
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-tail:])
        except OSError as exc:
            return f"[log read error: {exc}]"
