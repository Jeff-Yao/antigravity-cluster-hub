from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

SourceKind = Literal[
    "antigravity_session",
    "cloud_web",
    "local_webui",
    "mac_service",
    "manual_cli",
]


class LocalNodeConfig(BaseModel):
    id: str = "primary"
    label: str = "Primary GPU Host"
    role: Literal["compute", "monitor"] = "compute"
    disk_mount: str = "/"
    cpu_slots: int = Field(default=2, ge=1, le=16)


class RemoteNodeConfig(BaseModel):
    id: str
    label: str
    role: Literal["compute", "monitor"] = "monitor"
    ssh_host: str
    platform: Literal["macos", "linux", "qnap"] = "linux"
    disk_mount: str = "/"
    ollama_port: int | None = None
    poll_interval_sec: float = Field(default=10.0, ge=2.0, le=300.0)
    offline_poll_interval_sec: float = Field(default=20.0, ge=5.0, le=300.0)
    prefer_cached_disk: bool = False
    fallback_hostname: str = ""
    slots: int = Field(default=2, ge=1, le=16)


_PROTECTED_TOKENS = ("rustdesk", "cluster-hub-daemon")


def _is_protected_worker(w: "ExternalWorkerConfig") -> bool:
    """Return True if any worker identifier matches a protected lifeline service."""
    fields = (
        w.id,
        w.service_name,
        w.docker_container,
        w.launchd_plist,
        w.process_pattern,
    )
    for raw in fields:
        low = (raw or "").casefold()
        if any(tok in low for tok in _PROTECTED_TOKENS):
            return True
    return False


class ExternalWorkerConfig(BaseModel):
    id: str
    service_name: str = ""
    human_title: str
    source_kind: SourceKind = "local_webui"
    source_host: str = "primary"
    direction: str = ""
    node_id: str = "primary"
    lock_glob: str = ""
    log_path: str = ""
    can_control: bool = False
    match_keywords: list[str] = Field(default_factory=list)
    idle_hint: str = "Online"
    stopped_hint: str = "Stopped"
    active_hint: str = "Active"
    queue_url: str = ""
    queue_urls: list[str] = Field(default_factory=list)
    is_comfyui: bool = False
    # v0.6.0 cross-node remote worker probe & control fields
    service_manager: Literal["systemd_user", "launchd", "docker", "process", "heartbeat"] = "systemd_user"
    launchd_plist: str = ""
    launchd_domain: Literal["gui", "user"] = "gui"
    process_pattern: str = ""
    docker_container: str = ""
    health_url: str = ""
    cpu_active_threshold: float = Field(default=15.0, ge=0.0, le=1000.0)
    reserves_slot: bool = False


class ProcessLabelRule(BaseModel):
    keywords: list[str] = Field(default_factory=list)
    cwd_keywords: list[str] = Field(default_factory=list)
    proc_names: list[str] = Field(default_factory=list)
    label: str
    default_project: str = ""
    exclude_from_activity: bool = False


class ClusterConfig(BaseModel):
    allowed_cidrs: list[str] = Field(
        default_factory=lambda: ["127.0.0.0/8", "::1/128", "100.64.0.0/10"]
    )
    local_node: LocalNodeConfig = Field(default_factory=LocalNodeConfig)
    remote_nodes: list[RemoteNodeConfig] = Field(default_factory=list)
    external_workers: list[ExternalWorkerConfig] = Field(default_factory=list)
    shared_gpu_lock_globs: list[str] = Field(default_factory=list)
    extra_lock_paths: list[str] = Field(default_factory=list)
    process_label_rules: list[ProcessLabelRule] = Field(default_factory=list)
    ignored_path_names: list[str] = Field(
        default_factory=lambda: ["", "/", "home", "Users", "scratch", "projects"]
    )
    host_labels: dict[str, str] = Field(default_factory=dict)
    schedule_hook_cmd: str = ""
    enable_conversation_tags: bool = True

    def compute_node_ids(self) -> list[str]:
        ids = [self.local_node.id]
        for r in self.remote_nodes:
            if r.role == "compute" and r.id not in ids:
                ids.append(r.id)
        return ids

    def all_node_ids(self) -> list[str]:
        ids = [self.local_node.id]
        for r in self.remote_nodes:
            if r.id not in ids:
                ids.append(r.id)
        return ids

    def remote_by_id(self, node_id: str) -> RemoteNodeConfig | None:
        for r in self.remote_nodes:
            if r.id == node_id:
                return r
        return None

    def secondary_compute_node(self) -> RemoteNodeConfig | None:
        for r in self.remote_nodes:
            if r.role == "compute":
                return r
        return None

    def canonical_node_id(self, node_id: str) -> str:
        raw = (node_id or "").strip()
        if not raw:
            return self.local_node.id
        if raw in self.all_node_ids():
            return raw
        if raw == "5080":
            return self.local_node.id
        if raw == "mac":
            sec = self.secondary_compute_node()
            if sec:
                return sec.id
        return raw

    def is_same_node(self, a: str, b: str) -> bool:
        return self.canonical_node_id(a) == self.canonical_node_id(b)

    def find_worker(self, identifier: str) -> ExternalWorkerConfig | None:
        ident = (identifier or "").strip()
        if not ident:
            return None
        for w in self.external_workers:
            if w.id == ident:
                return w
        matches = [w for w in self.external_workers if w.service_name and w.service_name == ident]
        if len(matches) > 1:
            distinct_nodes = {self.canonical_node_id(w.node_id) for w in matches}
            if len(distinct_nodes) > 1 or len(matches) > 1:
                raise ValueError(f"Ambiguous service_name '{ident}': matches multiple workers")
        return matches[0] if matches else None

    def find_controllable_worker(self, identifier: str) -> ExternalWorkerConfig | None:
        w = self.find_worker(identifier)
        if not w:
            return None
        if not w.can_control:
            return None
        if w.service_manager in ("process", "heartbeat"):
            return None
        if _is_protected_worker(w):
            return None
        return w

    def controllable_worker_services(self) -> frozenset[str]:
        return frozenset(
            w.service_name
            for w in self.external_workers
            if w.can_control
            and w.service_name
            and w.service_manager not in ("process", "heartbeat")
            and not _is_protected_worker(w)
        )

    def excluded_activity_labels(self) -> set[str]:
        out = {r.label for r in self.process_label_rules if r.exclude_from_activity}
        out.update({"RustDesk 远程桌面", "桌面显示合成", "Antigravity 桌面渲染"})
        for w in self.external_workers:
            out.update(w.match_keywords)
        return out

    def host_label(self, host_id: str) -> str:
        if host_id in self.host_labels:
            return self.host_labels[host_id]
        if host_id == self.local_node.id:
            return self.local_node.id
        if host_id == "public_cloud":
            return "公有云"
        return host_id


def default_config_path() -> Path:
    env = os.environ.get("CLUSTER_HUB_CONFIG", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "antigravity-cluster-hub" / "cluster.toml"


def load_cluster_config(path: Path | None = None) -> ClusterConfig:
    """Load cluster configuration from TOML (preferred) or JSON.

    Falls back to a safe local-only configuration when no file exists.
    """
    cfg_path = (path or default_config_path()).expanduser()
    if not cfg_path.exists():
        return ClusterConfig()
    raw_bytes = cfg_path.read_bytes()
    if cfg_path.suffix.lower() == ".json":
        import json

        data = json.loads(raw_bytes.decode("utf-8"))
    else:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        return ClusterConfig()
    return ClusterConfig.model_validate(data)


_CACHED_CONFIG: ClusterConfig | None = None
_CACHED_MTIME: float = -1.0
_CACHED_PATH: str = ""


def get_cluster_config(force_reload: bool = False) -> ClusterConfig:
    """Return cached cluster config, auto-reloading if file mtime changes."""
    global _CACHED_CONFIG, _CACHED_MTIME, _CACHED_PATH
    cfg_path = default_config_path().expanduser()
    path_str = str(cfg_path)
    try:
        mtime = cfg_path.stat().st_mtime if cfg_path.exists() else -1.0
    except OSError:
        mtime = -1.0
    if force_reload or _CACHED_CONFIG is None or path_str != _CACHED_PATH or mtime != _CACHED_MTIME:
        _CACHED_CONFIG = load_cluster_config(cfg_path)
        _CACHED_MTIME = mtime
        _CACHED_PATH = path_str
    return _CACHED_CONFIG
