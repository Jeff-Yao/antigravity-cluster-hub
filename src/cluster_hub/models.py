from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TargetNode = Literal["auto", "5080", "mac"]
AssignedNode = Literal["5080", "mac"]
JobType = Literal["gpu", "cpu", "mlx", "ollama", "build", "io"]
SourceKind = Literal[
    "antigravity_session",
    "cloud_web",
    "local_webui",
    "mac_service",
    "manual_cli",
]
SourceHost = Literal["5080", "mac", "laptop", "public_cloud"]
JobStatus = Literal[
    "queued",
    "blocked_external",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "paused",
]
JobAction = Literal[
    "cancel",
    "pause",
    "resume",
    "priority_up",
    "priority_down",
    "retry",
    "reassign_5080",
    "reassign_mac",
    "promote_top",
]
EtaConfidence = Literal[
    "live_progress",
    "user_override",
    "user_hint",
    "history_ema",
    "heuristic",
]

DEFAULT_SETTINGS: dict[str, str] = {
    "paused_5080": "0",
    "paused_mac": "0",
    "vram_guard_threshold_mb": "2500",
    "vram_safety_buffer_mb": "2048",
    "mac_max_concurrency": "2",
    "mac_min_free_mem_mb": "2048",
    "active_scenario": "service",
    "schedule_revision": "0",
}

ScenarioPreset = Literal["train_exclusive", "service", "night_drain"]

ACTIVE_JOB_STATUSES = ("queued", "blocked_external", "running", "paused")
PENDING_JOB_STATUSES = ("queued", "blocked_external")
# Empty safe default; actual controllable services come from ClusterConfig.controllable_worker_services()
CONTROLLABLE_WORKERS: frozenset[str] = frozenset()


class SubmitJobRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    command: str = Field(..., min_length=1, max_length=8000)
    cwd: str = Field(default="")
    target: TargetNode = Field(default="auto")
    job_type: JobType = Field(default="gpu")
    vram_gb: float = Field(default=8.0, ge=0.0, le=128.0)
    allow_shared: bool = Field(default=False)
    priority: int = Field(default=50, ge=0, le=1000)
    sync_dir: str = Field(default="")
    session_label: str = Field(default="")
    # v2 human-readable provenance & dynamic scheduling fields
    source_kind: SourceKind = Field(default="antigravity_session")
    source_host: SourceHost = Field(default="5080")
    conversation_id: str = Field(default="", max_length=128)
    session_title: str = Field(default="", max_length=200)
    project_name: str = Field(default="", max_length=120)
    human_summary: str = Field(default="", max_length=320)
    tier: int = Field(default=2, ge=0, le=3)
    migratable: bool | None = Field(default=None)
    # v3/v4 ETA & Gantt scheduling fields
    estimated_duration_sec: int | None = Field(default=None, ge=10, le=604800)
    not_before: float | None = Field(default=None, ge=0.0)
    on_reschedule_cmd: str = Field(default="", max_length=2000)


class JobActionRequest(BaseModel):
    action: JobAction


class BatchReassignRequest(BaseModel):
    job_ids: list[str] = Field(..., min_length=1, max_length=50)
    target: AssignedNode


class WorkerControlRequest(BaseModel):
    action: Literal["pause", "resume"]


class WorkerControlByIdRequest(BaseModel):
    worker_id: str = Field(..., min_length=1, max_length=160)
    action: Literal["pause", "resume"]


class ExternalHeartbeatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.:-]+$")
    node_id: str = Field(default="mac", min_length=1, max_length=64)
    human_title: str = Field(..., min_length=1, max_length=120)
    source_kind: SourceKind = Field(default="cloud_web")
    source_host: SourceHost = Field(default="public_cloud")
    direction: str = Field(default="", max_length=80)
    status: Literal["active", "queued", "idle", "stopped"] = Field(default="active")
    detail: str = Field(default="", max_length=240)
    active_task: str = Field(default="", max_length=120)
    progress_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    eta_sec: int | None = Field(default=None, ge=0, le=86400)
    cpu_percent: float = Field(default=0.0, ge=0.0, le=1600.0)
    mem_mb: int = Field(default=0, ge=0, le=524288)
    vram_mb: int = Field(default=0, ge=0, le=262144)
    queue_running: int = Field(default=0, ge=0, le=10000)
    queue_pending: int = Field(default=0, ge=0, le=10000)
    ttl_sec: int = Field(default=90, ge=10, le=300)
    reserves_slot: bool = Field(default=False)


class PauseNodeRequest(BaseModel):
    paused: bool


class ApplyScenarioRequest(BaseModel):
    scenario: ScenarioPreset


class SchedulePlanItem(BaseModel):
    job_id: str
    target_assigned: AssignedNode | None = None
    queue_order: float | None = None
    not_before: float | None = None
    clear_not_before: bool = False
    estimated_duration_sec: int | None = Field(default=None, ge=10, le=604800)
    tier: int | None = Field(default=None, ge=0, le=3)


class SchedulePlanRequest(BaseModel):
    items: list[SchedulePlanItem] = Field(..., min_length=1, max_length=100)
    source: str = Field(default="gantt", max_length=64)


class ScheduleEvent(BaseModel):
    id: int = 0
    revision: int = 0
    job_id: str
    conversation_id: str = ""
    action: str = ""
    summary: str = ""
    payload_json: str = "{}"
    created_at: float = 0.0


class JobProgress(BaseModel):
    percent: float | None = None
    label: str = ""
    eta: str = ""
    remaining_sec: int | None = None
    source: str = ""


class MetricPoint(BaseModel):
    ts: float
    vram_pct: float = 0.0
    gpu_util: float = 0.0
    ext_vram_mb: int = 0
    cpu_pct: float = 0.0
    mem_pct: float = 0.0


class UpdateSettingsRequest(BaseModel):
    vram_guard_threshold_mb: int | None = Field(default=None, ge=0, le=64000)
    vram_safety_buffer_mb: int | None = Field(default=None, ge=0, le=32000)
    mac_max_concurrency: int | None = Field(default=None, ge=1, le=8)
    mac_min_free_mem_mb: int | None = Field(default=None, ge=256, le=64000)


class JobRecord(BaseModel):
    id: str
    title: str
    command: str
    cwd: str
    target_requested: TargetNode
    target_assigned: AssignedNode | None = None
    job_type: JobType
    vram_gb: float
    allow_shared: bool
    priority: int
    sync_dir: str
    session_label: str
    status: JobStatus
    block_reason: str = ""
    pid: int | None = None
    remote_pid: int | None = None
    exit_code: int | None = None
    log_path: str = ""
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    # v2 fields
    source_kind: SourceKind = "antigravity_session"
    source_host: SourceHost = "5080"
    conversation_id: str = ""
    session_title: str = ""
    project_name: str = ""
    human_summary: str = ""
    tier: int = 2
    migratable: bool = False
    direction: str = ""
    progress: JobProgress | None = None
    wait_detail: str = ""
    # v3/v4 ETA & Gantt scheduling fields
    queue_order: float = 0.0
    estimated_duration_sec: int | None = None
    not_before: float | None = None
    duration_signature: str = ""
    on_reschedule_cmd: str = ""
    schedule_revision: int = 0
    # Dynamic projection fields (computed at read time, never stored)
    projected_start_at: float | None = None
    projected_end_at: float | None = None
    projected_duration_sec: int | None = None
    eta_confidence: EtaConfidence | None = None
    eta_label: str = ""
    slot_index: int = 0


class GpuProcess(BaseModel):
    pid: int
    name: str
    cmdline: str = ""
    used_vram_mb: int = 0
    sm_util_percent: int | None = None
    managed: bool = False
    job_id: str | None = None
    human_label: str = ""
    project_name: str = ""


class ExternalActivity(BaseModel):
    id: str
    source_kind: SourceKind
    source_host: SourceHost
    direction: str
    human_title: str
    detail: str = ""
    node_id: str = "5080"
    vram_mb: int = 0
    status: Literal["active", "idle", "queued", "stopped"] = "idle"
    can_control: bool = False
    service_name: str = ""
    queue_running: int = 0
    queue_pending: int = 0
    cpu_percent: float = 0.0
    mem_mb: int = 0
    progress_percent: float | None = None
    eta_sec: int | None = None
    active_task: str = ""
    reserves_slot: bool = False
    source_origin: Literal["probe", "heartbeat"] = "probe"
    updated_at: float = 0.0


class ScheduledTask(BaseModel):
    id: str
    source: Literal["systemd_timer", "crontab"]
    node_id: str = "5080"
    title: str
    schedule_expr: str = ""
    next_run_at: float | None = None
    last_run_at: float | None = None
    estimated_duration_sec: int = 180
    unit_or_command: str = ""
    active: bool = True


class ScheduleRecommendation(BaseModel):
    id: str
    message: str
    action: Literal["reassign_mac", "reassign_5080"]
    job_ids: list[str] = Field(default_factory=list)


class SessionSummary(BaseModel):
    key: str
    conversation_id: str = ""
    session_title: str = ""
    project_name: str = ""
    source_host: str = "5080"
    source_kind: str = "antigravity_session"
    running: int = 0
    queued: int = 0
    blocked_external: int = 0
    paused: int = 0
    succeeded: int = 0
    failed: int = 0
    total: int = 0


class DiskInfo(BaseModel):
    mount: str
    label: str = ""
    kind: Literal["internal_ssd", "internal_hdd", "external_ssd", "external_hdd", "nas", "disk"] = "disk"
    total_gb: float = 0.0
    used_gb: float = 0.0
    free_gb: float = 0.0
    is_system: bool = False


class NodeSnapshot(BaseModel):
    id: str
    label: str
    role: Literal["compute", "monitor"]
    online: bool = False
    hostname: str = ""
    chip: str = ""
    cpu_percent: float | None = None
    mem_total_mb: int | None = None
    mem_used_mb: int | None = None
    mem_available_mb: int | None = None
    disk_mount: str = ""
    disk_total_gb: float | None = None
    disk_used_gb: float | None = None
    disk_free_gb: float | None = None
    disks: list[DiskInfo] = Field(default_factory=list)
    gpu_name: str = ""
    vram_total_mb: int | None = None
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None
    gpu_util_percent: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    external_vram_mb: int = 0
    gpu_processes: list[GpuProcess] = Field(default_factory=list)
    ollama_models: list[str] = Field(default_factory=list)
    paused: bool = False
    running_jobs: int = 0
    queued_jobs: int = 0
    updated_at: float = 0.0
    error: str = ""
    history: list[MetricPoint] = Field(default_factory=list)
    zombie_warning: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)
