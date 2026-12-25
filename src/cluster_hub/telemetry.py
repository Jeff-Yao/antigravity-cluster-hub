from __future__ import annotations

import asyncio
import collections
import fcntl
import glob
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import httpx

from cluster_hub.config import (
    ClusterConfig,
    ExternalWorkerConfig,
    RemoteNodeConfig,
    get_cluster_config,
)
from cluster_hub.models import (
    DiskInfo,
    ExternalActivity,
    ExternalHeartbeatRequest,
    GpuProcess,
    MetricPoint,
    NodeSnapshot,
    ScheduledTask,
)
from cluster_hub.schedules import collect_local_scheduled_tasks
from cluster_hub.session_resolver import translate_gpu_process_label


def _parse_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val.strip()))
    except (ValueError, TypeError):
        return default


def _parse_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return default


def _read_proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        text = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        return text[:1024]
    except OSError:
        return ""


def _read_proc_cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def _read_proc_pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _is_pid_managed(pid: int, managed_pgids: dict[int, str]) -> str | None:
    """Return job_id if pid or its process group / ancestor matches a managed job PGID."""
    if not managed_pgids:
        return None
    if pid in managed_pgids:
        return managed_pgids[pid]
    pgid = _read_proc_pgid(pid)
    if pgid is not None and pgid in managed_pgids:
        return managed_pgids[pgid]
    cur = pid
    for _ in range(8):
        try:
            stat_txt = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen == -1:
                break
            fields = stat_txt[rparen + 2 :].split()
            ppid = int(fields[1])
            if ppid <= 1 or ppid == cur:
                break
            if ppid in managed_pgids:
                return managed_pgids[ppid]
            ppgid = _read_proc_pgid(ppid)
            if ppgid is not None and ppgid in managed_pgids:
                return managed_pgids[ppgid]
            cur = ppid
        except (OSError, ValueError, IndexError):
            break
    return None


def parse_nvidia_smi_gpu(stdout: str) -> dict[str, object]:
    """Parse CSV output of nvidia-smi --query-gpu=..."""
    line = next((ln.strip() for ln in stdout.splitlines() if ln.strip()), "")
    if not line:
        return {}
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 7:
        return {}
    return {
        "gpu_name": parts[0],
        "vram_total_mb": _parse_int(parts[1]),
        "vram_used_mb": _parse_int(parts[2]),
        "vram_free_mb": _parse_int(parts[3]),
        "gpu_util_percent": _parse_float(parts[4]),
        "gpu_temp_c": _parse_float(parts[5]),
        "gpu_power_w": _parse_float(parts[6]),
    }


def parse_nvidia_smi_pmon(stdout: str) -> dict[int, int]:
    """Parse `nvidia-smi pmon -c 1` output into {pid: sm_util_percent}."""
    sm_map: dict[int, int] = {}
    for raw in (stdout or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        pid = _parse_int(parts[1])
        if pid <= 0:
            continue
        sm_raw = parts[3].strip()
        sm = 0 if sm_raw in ("-", "N/A") else _parse_int(sm_raw)
        if pid not in sm_map or sm > sm_map[pid]:
            sm_map[pid] = max(0, min(100, sm))
    return sm_map


def parse_nvidia_smi_apps(
    stdout: str,
    managed_pgids: dict[int, str],
    cmdline_fn: Callable[[int], str] = _read_proc_cmdline,
    cwd_fn: Callable[[int], str] = _read_proc_cwd,
    managed_fn: Callable[[int, dict[int, str]], str | None] = _is_pid_managed,
    config: ClusterConfig | None = None,
) -> tuple[list[GpuProcess], int]:
    """Parse compute apps CSV and calculate total external (unmanaged) VRAM in MiB."""
    procs: list[GpuProcess] = []
    external_mb = 0
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = _parse_int(parts[0])
        proc_name = parts[1]
        used_mb = _parse_int(parts[2])
        if pid <= 0:
            continue
        job_id = managed_fn(pid, managed_pgids)
        managed = job_id is not None
        if not managed:
            external_mb += used_mb
        cmd = cmdline_fn(pid)
        cwd = cwd_fn(pid)
        raw_exe = (proc_name or "").strip().split()[0] if (proc_name or "").strip() else ""
        short_name = Path(raw_exe).name[:40] if raw_exe else f"pid-{pid}"
        full_cmd = cmd or proc_name
        human_label, proj = translate_gpu_process_label(
            short_name, full_cmd, cwd, managed=managed, job_id=job_id, config=config
        )
        procs.append(
            GpuProcess(
                pid=pid,
                name=short_name,
                cmdline=cmd,
                used_vram_mb=used_mb,
                managed=managed,
                job_id=job_id,
                human_label=human_label,
                project_name=proj,
            )
        )
    return procs, external_mb


def probe_flock_holder(path: Path) -> dict[str, object] | None:
    """Non-blocking probe of an flock file. Returns owner dict if currently locked by another process."""
    if not path.exists():
        return None
    try:
        fh = path.open("r", encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return None
        except BlockingIOError:
            raw = fh.read().strip()
            info: dict[str, object] = {"lock_path": str(path)}
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        info.update(parsed)
                except json.JSONDecodeError:
                    info["raw"] = raw[:160]
            return info
    except OSError:
        return None
    finally:
        fh.close()


def format_lock_holder_label(
    holder: dict[str, object] | None,
    config: ClusterConfig | None = None,
) -> str:
    if not holder:
        return ""
    lock_path = str(holder.get("lock_path", ""))
    task = str(holder.get("task") or holder.get("task_name") or "")
    task_low = task.lower()
    src = str(holder.get("source") or "").lower()
    if src == "cluster-hub":
        jid = str(holder.get("job_id") or "")
        stitle = str(holder.get("session_title") or "")
        return f"Cluster Hub 任务 {jid}" + (f" ({stitle})" if stitle else "")

    cfg = config or get_cluster_config()
    for w in cfg.external_workers:
        if w.match_keywords and any(k.lower() in task_low for k in w.match_keywords):
            return f"{w.human_title} ({task})" if task else w.human_title
        if w.lock_glob:
            base_hint = Path(w.lock_glob).name.split("*")[0].lower()
            if base_hint and base_hint in lock_path.lower():
                return f"{w.human_title} ({task})" if task else w.human_title

    return f"外部 GPU 锁 ({Path(lock_path).name})" + (f" · {task[:48]}" if task else "")


def parse_comfyui_queue(raw_json: str) -> tuple[int, int]:
    try:
        data = json.loads(raw_json)
        running = len(data.get("queue_running") or [])
        pending = len(data.get("queue_pending") or [])
        return running, pending
    except (ValueError, TypeError, AttributeError):
        return 0, 0


def parse_worker_queue_response(raw_json: str) -> tuple[int, int, str]:
    """Parse queue/health JSON from ComfyUI, inference endpoints, or Studio APIs.

    Returns (running, pending, active_title).
    """
    try:
        data = json.loads(raw_json)
    except (ValueError, TypeError):
        return 0, 0, ""
    if not isinstance(data, dict):
        return 0, 0, ""

    # 1. ComfyUI /queue format
    if isinstance(data.get("queue_running"), list) or isinstance(data.get("queue_pending"), list):
        running = len(data.get("queue_running") or [])
        pending = len(data.get("queue_pending") or [])
        return running, pending, ""

    # 2. Endpoint /health format (e.g. `tela serve`: jobs_in_progress / jobs_queued)
    if "jobs_in_progress" in data or "jobs_queued" in data:
        try:
            running = max(0, int(data.get("jobs_in_progress") or 0))
        except (ValueError, TypeError):
            running = 0
        try:
            pending = max(0, int(data.get("jobs_queued") or 0))
        except (ValueError, TypeError):
            pending = 0
        return running, pending, ""

    # 3. Studio /api/queue format (`active`, `pending_count`, `system_busy`, `system_title`)
    if "active" in data or "pending_count" in data or "system_busy" in data:
        active = data.get("active")
        running = 1 if (isinstance(active, dict) or bool(data.get("system_busy"))) else 0
        raw_pending = data.get("pending_count")
        if raw_pending is None:
            raw_pending = len(data.get("pending") or []) if isinstance(data.get("pending"), list) else 0
        try:
            pending = max(0, int(raw_pending or 0))
        except (ValueError, TypeError):
            pending = 0
        if isinstance(active, dict):
            active_title = str(active.get("title") or active.get("kind") or "")[:80]
        else:
            active_title = str(data.get("system_title") or "")[:80]
        return running, pending, active_title

    return 0, 0, ""


def _read_tail_lines(path: Path, n: int = 5) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:]).strip()
    except OSError:
        return ""


def parse_mac_vm_stat(vm_stat_out: str, total_mem_bytes: int) -> tuple[int, int, int]:
    """Compute (mem_total_mb, mem_used_mb, mem_available_mb) from macOS vm_stat."""
    m_page = re.search(r"page size of (\d+) bytes", vm_stat_out)
    page_size = int(m_page.group(1)) if m_page else 16384

    def _pages(label: str) -> int:
        m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", vm_stat_out, re.MULTILINE)
        return int(m.group(1)) if m else 0

    free_pages = _pages("Pages free")
    inactive_pages = _pages("Pages inactive")
    speculative_pages = _pages("Pages speculative")
    available_bytes = (free_pages + inactive_pages + speculative_pages) * page_size
    total_mb = max(0, total_mem_bytes // (1024 * 1024))
    avail_mb = min(total_mb, max(0, available_bytes // (1024 * 1024)))
    used_mb = max(0, total_mb - avail_mb)
    return total_mb, used_mb, avail_mb


def parse_mac_cpu(top_out: str) -> float | None:
    m = re.search(r"CPU usage:\s+([\d.]+)%\s+user,\s+([\d.]+)%\s+sys,\s+([\d.]+)%\s+idle", top_out)
    if not m:
        return None
    idle = float(m.group(3))
    return round(max(0.0, min(100.0, 100.0 - idle)), 1)


def parse_df_k(df_out: str, prefer_cached: bool = False) -> tuple[str, float, float, float] | None:
    """Parse `df -k` output (Linux, macOS 9-col, and wrapped NAS BusyBox lines)."""
    logical_lines: list[str] = []
    pending_fs = ""
    for raw in df_out.splitlines()[1:]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("df:"):
            continue
        if pending_fs:
            logical_lines.append(f"{pending_fs} {stripped}")
            pending_fs = ""
        elif len(stripped.split()) == 1:
            pending_fs = stripped
        else:
            logical_lines.append(stripped)

    best: tuple[str, float, float, float] | None = None
    best_cached: tuple[str, float, float, float] | None = None
    for line in logical_lines:
        parts = line.split()
        if len(parts) < 6:
            continue
        fs, total_k, used_k, avail_k = parts[0], parts[1], parts[2], parts[3]
        mount = parts[-1]
        if fs in ("tmpfs", "devtmpfs", "overlay", "shm", "cgroup", "cmfs") or mount.startswith("/dev"):
            continue
        if "/.qpkg/" in mount or "/overlay2/" in mount or "/docker/" in mount or mount.startswith("/share/external"):
            continue
        total = _parse_int(total_k)
        used = _parse_int(used_k)
        avail = _parse_int(avail_k)
        if total <= 0:
            continue
        cand = (
            mount,
            round(total / (1024 * 1024), 1),
            round(used / (1024 * 1024), 1),
            round(avail / (1024 * 1024), 1),
        )
        if prefer_cached and mount.startswith("/share/CACHEDEV"):
            if best_cached is None or cand[1] > best_cached[1] or (
                cand[1] == best_cached[1] and len(cand[0]) < len(best_cached[0])
            ):
                best_cached = cand
        if best is None or cand[1] > best[1] or (
            cand[1] == best[1] and len(cand[0]) < len(best[0])
        ):
            best = cand
    return best_cached or best


_LINUX_SKIP_FS = frozenset(
    {"swap", "squashfs", "vfat", "tmpfs", "devtmpfs", "overlay", "nfs", "nfs4", "cifs", "smb3", "efivarfs"}
)
_LINUX_SKIP_PREFIXES = ("/boot", "/snap", "/sys", "/proc", "/dev", "/run", "/tmp")


def parse_linux_lsblk_disks(
    lsblk_json: str,
    usage_fn: Callable[[str], object] = shutil.disk_usage,
) -> list[DiskInfo]:
    """Parse `lsblk -J -b -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINT,MODEL,TRAN,ROTA` into DiskInfo list."""
    try:
        data = json.loads(lsblk_json or "{}")
    except (ValueError, TypeError):
        return []
    devices = data.get("blockdevices") if isinstance(data, dict) else None
    if not isinstance(devices, list):
        return []

    found: dict[str, DiskInfo] = {}

    def _walk(node: dict[str, object], p_tran: str, p_rota: object, p_model: str) -> None:
        ntype = str(node.get("type") or "").lower()
        if ntype in ("loop", "rom"):
            return
        tran = str(node.get("tran") or p_tran or "").strip()
        rota = node.get("rota") if node.get("rota") is not None else p_rota
        model = str(node.get("model") or p_model or "").strip()
        fstype = str(node.get("fstype") or "").lower().strip()
        mount = str(node.get("mountpoint") or "").strip()

        if mount and fstype not in _LINUX_SKIP_FS and not fstype.startswith("fuse."):
            if not any(mount == p or mount.startswith(p + "/") for p in _LINUX_SKIP_PREFIXES):
                if mount not in found:
                    is_ext = tran.lower() in ("usb", "ieee1394", "thunderbolt")
                    is_hdd = rota in (True, 1, "1", "true", "True")
                    if is_ext:
                        kind = "external_hdd" if is_hdd else "external_ssd"
                    else:
                        kind = "internal_hdd" if is_hdd else "internal_ssd"
                    try:
                        du = usage_fn(mount)
                        total_gb = round(getattr(du, "total") / (1024**3), 1)
                        used_gb = round(getattr(du, "used") / (1024**3), 1)
                        free_gb = round(getattr(du, "free") / (1024**3), 1)
                    except (OSError, AttributeError, TypeError):
                        size_b = _parse_int(str(node.get("size") or 0))
                        total_gb = round(size_b / (1024**3), 1)
                        used_gb = 0.0
                        free_gb = 0.0

                    is_sys = mount == "/"
                    if is_sys:
                        label = "系统盘 (/)"
                    elif mount.startswith("/media/") or mount.startswith("/mnt/"):
                        label = Path(mount).name or mount
                    else:
                        label = mount
                    found[mount] = DiskInfo(
                        mount=mount,
                        label=label,
                        kind=kind,  # type: ignore[arg-type]
                        total_gb=total_gb,
                        used_gb=used_gb,
                        free_gb=free_gb,
                        is_system=is_sys,
                    )

        children = node.get("children")
        if isinstance(children, list):
            for ch in children:
                if isinstance(ch, dict):
                    _walk(ch, tran, rota, model)

    for dev in devices:
        if isinstance(dev, dict):
            _walk(dev, "", None, "")

    disks = list(found.values())
    disks.sort(key=lambda d: (not d.is_system, 0 if d.kind.startswith("internal") else 1, d.mount))
    return disks


def parse_macos_disks(df_out: str, diskutil_out: str) -> list[DiskInfo]:
    """Parse macOS `df -k` + `MP=...` `diskutil info` output into deduplicated DiskInfo list."""
    df_map: dict[str, tuple[int, int, int]] = {}
    for raw in (df_out or "").splitlines()[1:]:
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 8)
        if len(parts) < 9 or not parts[1].isdigit():
            continue
        total_k = _parse_int(parts[1])
        used_k = _parse_int(parts[2])
        avail_k = _parse_int(parts[3])
        mount = parts[8].strip()
        if mount == "/" or (mount.startswith("/Volumes/") and "/.timemachine" not in mount):
            df_map[mount] = (total_k, used_k, avail_k)

    meta_map: dict[str, dict[str, str]] = {}
    cur_mp = ""
    for raw in (diskutil_out or "").splitlines():
        line = raw.strip()
        if line.startswith("MP="):
            cur_mp = line[3:].strip()
            meta_map.setdefault(cur_mp, {})
        elif cur_mp and ":" in line:
            k, v = line.split(":", 1)
            meta_map[cur_mp][k.strip().lower()] = v.strip()

    disks: list[DiskInfo] = []
    for mount, (total_k, _used_k, avail_k) in df_map.items():
        total_gb = round(total_k / (1024 * 1024), 1)
        if total_gb < 1.0:
            continue
        free_gb = round(avail_k / (1024 * 1024), 1)
        used_gb = round(max(0.0, total_gb - free_gb), 1)
        meta = meta_map.get(mount, {})
        vol_name = meta.get("volume name", "").strip()
        proto_low = meta.get("protocol", "").lower()
        solid_low = meta.get("solid state", "").lower()
        is_ext = any(k in proto_low for k in ("usb", "thunderbolt", "external", "firewire"))
        is_ssd = solid_low != "no"
        if is_ext:
            kind = "external_ssd" if is_ssd else "external_hdd"
        else:
            kind = "internal_ssd" if is_ssd else "internal_hdd"
        is_sys = mount == "/"
        if is_sys:
            label = f"{vol_name} (/)" if vol_name else "系统盘 (/)"
        else:
            label = vol_name or Path(mount).name
        disks.append(
            DiskInfo(
                mount=mount,
                label=label,
                kind=kind,  # type: ignore[arg-type]
                total_gb=total_gb,
                used_gb=used_gb,
                free_gb=free_gb,
                is_system=is_sys,
            )
        )

    disks.sort(key=lambda d: (not d.is_system, 0 if d.kind.startswith("internal") else 1, d.mount))
    return disks


def parse_ollama_ps(stdout: str) -> list[str]:
    models: list[str] = []
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return models
    for ln in lines[1:]:
        name = ln.split()[0]
        if name and name != "NAME":
            models.append(name)
    return models


def _read_linux_cpu_times() -> tuple[int, int] | None:
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        nums = [int(x) for x in line.split()[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return total, idle
    except (OSError, ValueError, IndexError):
        return None


def _read_linux_mem() -> tuple[int, int, int]:
    info: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return 0, 0, 0
    total_mb = info.get("MemTotal", 0) // 1024
    avail_mb = info.get("MemAvailable", info.get("MemFree", 0)) // 1024
    used_mb = max(0, total_mb - avail_mb)
    return total_mb, used_mb, avail_mb


def _run_cmd_sync(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except OSError as exc:
        return -1, "", str(exc)


_MAX_HEARTBEATS = 64
_VALID_SOURCE_HOSTS = frozenset({"5080", "mac", "laptop", "public_cloud"})
_SAFE_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@-]*$")


def _normalize_source_host(raw: str, default: str = "5080") -> str:
    if raw in _VALID_SOURCE_HOSTS:
        return raw
    return default if default in _VALID_SOURCE_HOSTS else "5080"


def _parse_nonce_sections(out: str, nonce: str) -> dict[str, list[str]]:
    prefix = f"__CH_{nonce}_"
    sections: dict[str, list[str]] = {}
    cur = ""
    for ln in (out or "").splitlines():
        if ln.startswith(prefix) and ln.endswith("__"):
            cur = ln[len(prefix) : -2]
            sections[cur] = []
        elif cur:
            sections[cur].append(ln)
    return sections


def _has_ollama_worker(workers: list[ExternalWorkerConfig]) -> bool:
    for w in workers:
        hay = " ".join([w.id, w.service_name, w.process_pattern, *w.match_keywords]).lower()
        if "ollama" in hay:
            return True
    return False


def parse_remote_macos_workers(
    workers: list[ExternalWorkerConfig],
    sections: dict[str, list[str]],
    ollama_models: list[str] | None = None,
    host_label_fn: Callable[[str], str] | None = None,
    node_id: str = "mac",
    now: float | None = None,
) -> list[ExternalActivity]:
    """Pure parser converting macOS remote probe sections into ExternalActivity entries."""
    ts_now = time.time() if now is None else now
    lbl_fn = host_label_fn or (lambda x: x)
    models = list(ollama_models or [])

    launchd_map: dict[str, str] = {}
    for ln in sections.get("LAUNCHCTL", []):
        parts = ln.strip().split("|")
        if len(parts) >= 3 and parts[0] == "L":
            launchd_map[parts[1].strip()] = parts[2].strip().lower()

    docker_map: dict[str, str] = {}
    for ln in sections.get("DOCKER", []):
        parts = ln.strip().split("|")
        if len(parts) >= 2:
            cname = parts[0].strip().lstrip("/")
            docker_map[cname] = parts[1].strip().lower()

    http_map: dict[str, int] = {}
    for ln in sections.get("HTTP", []):
        parts = ln.strip().split("|", 1)
        if len(parts) >= 2:
            http_map[parts[0].strip()] = _parse_int(parts[1].strip(), 0)

    log_map: dict[str, str] = {}
    for ln in sections.get("LOGS", []):
        parts = ln.strip().split("|", 1)
        if len(parts) >= 2:
            wid = parts[0].strip()
            msg = parts[1].strip()
            if msg:
                log_map[wid] = msg[:160]

    ps_rows: list[tuple[int, float, int, str]] = []
    for ln in sections.get("PS", []):
        parts = ln.strip().split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        pid = _parse_int(parts[0])
        cpu = _parse_float(parts[1])
        rss_kb = _parse_int(parts[2])
        cmd = parts[3]
        low_cmd = cmd.lower()
        # Exclude SSH probe shell, ps itself, and Cluster Hub managed remote jobs
        if (
            "cluster-hub-jobs/" in low_cmd
            or "__ch_" in low_cmd
            or "ps -axo pid,%cpu,rss,command" in low_cmd
            or "launchctl print " in low_cmd
        ):
            continue
        ps_rows.append((pid, cpu, rss_kb // 1024, cmd))

    activities: list[ExternalActivity] = []
    node_lbl = lbl_fn(node_id)
    for w in workers:
        if w.service_manager == "heartbeat":
            continue
        src_host = _normalize_source_host(w.source_host, default="mac")
        direction = w.direction or f"{lbl_fn(src_host)} → {node_lbl}"
        is_ollama = "ollama" in " ".join([w.id, w.service_name, w.process_pattern, *w.match_keywords]).lower()

        svc_alive: bool | None = None
        if w.service_manager == "launchd" and w.service_name:
            st = launchd_map.get(w.service_name)
            svc_alive = st == "active" if st is not None else False
        elif w.service_manager == "docker" and w.docker_container:
            cst = docker_map.get(w.docker_container.lstrip("/"))
            svc_alive = cst in ("running", "restarting") if cst is not None else False

        matched_cpu = 0.0
        matched_mem_mb = 0
        matched_count = 0
        if w.process_pattern:
            pat = w.process_pattern.lower()
            for _pid, cpu, mem_mb, cmd in ps_rows:
                if pat in cmd.lower():
                    matched_cpu += cpu
                    matched_mem_mb += mem_mb
                    matched_count += 1
            if svc_alive is None:
                svc_alive = matched_count > 0

        http_code = http_map.get(w.id)
        http_ok = http_code is not None and 200 <= http_code < 400
        if svc_alive is None and http_code is not None:
            svc_alive = http_ok

        cpu_val = round(matched_cpu, 1)
        tail_msg = log_map.get(w.id, "")
        active_task = ""
        if is_ollama and models:
            status = "active"
            active_task = ", ".join(models[:3])
            detail = f"已加载模型: {', '.join(models)}"
        elif svc_alive is False:
            status = "stopped"
            detail = w.stopped_hint or "服务未运行"
        elif cpu_val >= w.cpu_active_threshold:
            status = "active"
            detail = f"{w.active_hint} · CPU {cpu_val}%" + (f" · 内存 {matched_mem_mb}MB" if matched_mem_mb > 0 else "")
        elif http_ok and w.health_url:
            status = "idle"
            detail = tail_msg or w.idle_hint or f"健康检查 OK (HTTP {http_code})"
        elif svc_alive:
            status = "idle"
            detail = tail_msg or w.idle_hint or "在线待命"
        else:
            status = "stopped"
            detail = w.stopped_hint or "服务未运行"

        can_ctrl = (
            w.can_control
            and w.service_manager in ("launchd", "docker")
            and not any(
                tok in " ".join([w.id, w.service_name, w.docker_container, w.launchd_plist, w.process_pattern]).casefold()
                for tok in ("rustdesk", "cluster-hub-daemon")
            )
        )
        activities.append(
            ExternalActivity(
                id=w.id,
                source_kind=w.source_kind,
                source_host=src_host,  # type: ignore[arg-type]
                direction=direction,
                human_title=w.human_title,
                detail=detail[:240],
                node_id=node_id,
                status=status,  # type: ignore[arg-type]
                can_control=can_ctrl,
                service_name=w.service_name or w.docker_container,
                cpu_percent=cpu_val,
                mem_mb=matched_mem_mb,
                active_task=active_task,
                reserves_slot=w.reserves_slot,
                source_origin="probe",
                updated_at=ts_now,
            )
        )
    return activities


class TelemetryCollector:
    def __init__(
        self,
        get_managed_pgids: Callable[[], dict[int, str]],
        config: ClusterConfig | None = None,
    ) -> None:
        self._get_managed_pgids = get_managed_pgids
        self.config = config or get_cluster_config()
        self._prev_cpu: tuple[int, int] | None = None
        self._lock = threading.RLock()

        self._snapshots: dict[str, NodeSnapshot] = {
            self.config.local_node.id: NodeSnapshot(
                id=self.config.local_node.id,
                label=self.config.local_node.label,
                role=self.config.local_node.role,
            )
        }
        for rn in self.config.remote_nodes:
            self._snapshots[rn.id] = NodeSnapshot(id=rn.id, label=rn.label, role=rn.role)

        self._activities_by_node: dict[str, list[ExternalActivity]] = {}
        self._heartbeats: dict[str, tuple[ExternalActivity, float]] = {}
        self._node_poll_locks: dict[str, asyncio.Lock] = {}
        self._scheduled_tasks: list[ScheduledTask] = []
        self._scheduled_updated_at: float = 0.0
        self._gpu_lock_holder: dict[str, object] | None = None
        self._histories: dict[str, collections.deque[MetricPoint]] = {
            nid: collections.deque(maxlen=100) for nid in self.config.all_node_ids()
        }
        self._zombie_since: float | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stop_event = asyncio.Event()
        self._force_refresh = asyncio.Event()

    def _get_node_lock(self, key: str) -> asyncio.Lock:
        lock = self._node_poll_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._node_poll_locks[key] = lock
        return lock

    def _prune_heartbeats_locked(self, now_mono: float) -> None:
        expired = [k for k, (_act, exp) in self._heartbeats.items() if exp <= now_mono]
        for k in expired:
            self._heartbeats.pop(k, None)

    def upsert_heartbeat(self, req: ExternalHeartbeatRequest) -> ExternalActivity:
        server_now = time.time()
        expires_mono = time.monotonic() + float(req.ttl_sec)
        canon_node = self.config.canonical_node_id(req.node_id)
        node_lbl = self.config.host_label(canon_node)
        src_host = _normalize_source_host(req.source_host, default="public_cloud")

        with self._lock:
            self._prune_heartbeats_locked(time.monotonic())
            cfg_worker = next((w for w in self.config.external_workers if w.id == req.id), None)
            if cfg_worker:
                auth_node = self.config.canonical_node_id(cfg_worker.node_id)
                auth_src = _normalize_source_host(cfg_worker.source_host, default=src_host)
                auth_dir = cfg_worker.direction or f"{self.config.host_label(auth_src)} → {self.config.host_label(auth_node)}"
                act = ExternalActivity(
                    id=cfg_worker.id,
                    source_kind=cfg_worker.source_kind,
                    source_host=auth_src,  # type: ignore[arg-type]
                    direction=auth_dir,
                    human_title=req.human_title or cfg_worker.human_title,
                    detail=req.detail or req.active_task or cfg_worker.active_hint,
                    node_id=auth_node,
                    vram_mb=req.vram_mb,
                    status=req.status,
                    can_control=bool(cfg_worker.can_control and cfg_worker.service_manager in ("systemd_user", "launchd", "docker")),
                    service_name=cfg_worker.service_name or cfg_worker.docker_container,
                    queue_running=req.queue_running,
                    queue_pending=req.queue_pending,
                    cpu_percent=req.cpu_percent,
                    mem_mb=req.mem_mb,
                    progress_percent=req.progress_percent,
                    eta_sec=req.eta_sec,
                    active_task=req.active_task,
                    reserves_slot=cfg_worker.reserves_slot,
                    source_origin="heartbeat",
                    updated_at=server_now,
                )
            else:
                if req.id not in self._heartbeats and len(self._heartbeats) >= _MAX_HEARTBEATS:
                    oldest_key = min(self._heartbeats, key=lambda k: self._heartbeats[k][1])
                    self._heartbeats.pop(oldest_key, None)
                direction = req.direction or f"{self.config.host_label(src_host)} → {node_lbl}"
                # Unknown dynamic IDs are strictly read-only and cannot reserve managed scheduler slots
                act = ExternalActivity(
                    id=req.id,
                    source_kind=req.source_kind,
                    source_host=src_host,  # type: ignore[arg-type]
                    direction=direction,
                    human_title=req.human_title,
                    detail=req.detail or req.active_task or ("运行中" if req.status == "active" else req.status),
                    node_id=canon_node,
                    vram_mb=req.vram_mb,
                    status=req.status,
                    can_control=False,
                    service_name="",
                    queue_running=req.queue_running,
                    queue_pending=req.queue_pending,
                    cpu_percent=req.cpu_percent,
                    mem_mb=req.mem_mb,
                    progress_percent=req.progress_percent,
                    eta_sec=req.eta_sec,
                    active_task=req.active_task,
                    reserves_slot=False,
                    source_origin="heartbeat",
                    updated_at=server_now,
                )
            self._heartbeats[act.id] = (act, expires_mono)
            return act.model_copy(deep=True)

    def remove_heartbeat(self, activity_id: str) -> bool:
        with self._lock:
            return self._heartbeats.pop(activity_id, None) is not None

    def get_snapshot(self, node_id: str) -> NodeSnapshot:
        with self._lock:
            if node_id in self._snapshots:
                return self._snapshots[node_id].model_copy(deep=True)
            canon = self.config.canonical_node_id(node_id)
            if canon in self._snapshots:
                return self._snapshots[canon].model_copy(deep=True)
        return NodeSnapshot(id=node_id, label=node_id, role="monitor", online=False)

    def get_all_snapshots(self) -> list[NodeSnapshot]:
        with self._lock:
            return [
                self._snapshots[nid].model_copy(deep=True)
                for nid in self.config.all_node_ids()
                if nid in self._snapshots
            ]

    def get_external_activities(self) -> list[ExternalActivity]:
        now_mono = time.monotonic()
        with self._lock:
            self._prune_heartbeats_locked(now_mono)
            merged_by_id: dict[str, ExternalActivity] = {}
            ordered_ids: list[str] = []

            for nid in self.config.all_node_ids():
                for act in self._activities_by_node.get(nid, []):
                    copy = act.model_copy(deep=True)
                    merged_by_id[copy.id] = copy
                    ordered_ids.append(copy.id)
            for nid, acts in self._activities_by_node.items():
                if nid in self.config.all_node_ids():
                    continue
                for act in acts:
                    if act.id not in merged_by_id:
                        merged_by_id[act.id] = act.model_copy(deep=True)
                        ordered_ids.append(act.id)

            for hb_id, (hb_act, _exp) in self._heartbeats.items():
                if hb_id in merged_by_id:
                    base = merged_by_id[hb_id]
                    merged_by_id[hb_id] = base.model_copy(
                        update={
                            "status": hb_act.status,
                            "detail": hb_act.detail or base.detail,
                            "active_task": hb_act.active_task,
                            "progress_percent": hb_act.progress_percent,
                            "eta_sec": hb_act.eta_sec,
                            "cpu_percent": hb_act.cpu_percent,
                            "mem_mb": hb_act.mem_mb,
                            "vram_mb": hb_act.vram_mb if hb_act.vram_mb > 0 else base.vram_mb,
                            "queue_running": hb_act.queue_running,
                            "queue_pending": hb_act.queue_pending,
                            "source_origin": "heartbeat",
                            "updated_at": hb_act.updated_at,
                        }
                    )
                else:
                    merged_by_id[hb_id] = hb_act.model_copy(deep=True)
                    ordered_ids.append(hb_id)

            return [merged_by_id[i] for i in ordered_ids]

    def get_active_external_slots(self, node_id: str) -> tuple[int, list[str]]:
        acts = self.get_external_activities()
        seen: set[str] = set()
        names: list[str] = []
        for a in acts:
            if a.id in seen:
                continue
            if not self.config.is_same_node(a.node_id, node_id):
                continue
            if a.reserves_slot and a.status in ("active", "queued"):
                seen.add(a.id)
                names.append(a.active_task or a.human_title)
        return len(names), names

    def get_scheduled_tasks(self) -> list[ScheduledTask]:
        with self._lock:
            return [t.model_copy(deep=True) for t in self._scheduled_tasks]

    def get_gpu_lock_holder(self) -> dict[str, object] | None:
        with self._lock:
            return dict(self._gpu_lock_holder) if self._gpu_lock_holder else None

    def trigger_refresh(self) -> None:
        self._scheduled_updated_at = 0.0
        self._force_refresh.set()

    async def poll_local_once(self) -> NodeSnapshot:
        async with self._get_node_lock(f"node:{self.config.local_node.id}"):
            return await asyncio.to_thread(self._collect_local_sync)

    async def poll_remote_once(self, rn: RemoteNodeConfig) -> NodeSnapshot:
        async with self._get_node_lock(f"node:{rn.id}"):
            if rn.platform == "macos":
                return await asyncio.to_thread(self._collect_macos_sync, rn)
            if rn.platform == "qnap":
                return await asyncio.to_thread(self._collect_qnap_sync, rn)
            return await asyncio.to_thread(self._collect_linux_remote_sync, rn)

    async def poll_remote_workers_once(self, rn: RemoteNodeConfig) -> list[ExternalActivity]:
        if rn.platform != "macos":
            return []
        async with self._get_node_lock(f"workers:{rn.id}"):
            return await asyncio.to_thread(self._collect_macos_workers_sync, rn)

    def _probe_worker_lock(self, worker: ExternalWorkerConfig) -> dict[str, object] | None:
        if not worker.lock_glob:
            return None
        for lp in sorted(glob.glob(worker.lock_glob)):
            h = probe_flock_holder(Path(lp))
            if h:
                return h
        return None

    def _collect_external_activities_sync(
        self, gpu_procs: list[GpuProcess], gpu_util: float | None = None
    ) -> tuple[list[ExternalActivity], dict[str, object] | None]:
        activities: list[ExternalActivity] = []
        now = time.time()
        local_id = self.config.local_node.id
        workers = [
            w
            for w in self.config.external_workers
            if self.config.is_same_node(w.node_id, local_id) and w.service_manager == "systemd_user"
        ]

        unit_names = [w.service_name for w in workers if w.service_name]
        svc_state: dict[str, str] = {}
        if unit_names:
            rc_u, out_u, _ = _run_cmd_sync(["systemctl", "--user", "is-active", *unit_names], timeout=2.0)
            states_list = [ln.strip() for ln in out_u.splitlines() if ln.strip()]
            for i, uname in enumerate(unit_names):
                svc_state[uname] = states_list[i] if i < len(states_list) else ("unknown" if rc_u < 0 else "inactive")

        lock_holders: list[dict[str, object]] = []
        for pattern in self.config.shared_gpu_lock_globs:
            for lp in sorted(glob.glob(pattern)):
                h = probe_flock_holder(Path(lp))
                if h:
                    lock_holders.append(h)
        for raw_path in self.config.extra_lock_paths:
            h = probe_flock_holder(Path(raw_path))
            if h:
                lock_holders.append(h)

        external_lock_holder: dict[str, object] | None = None
        for h in lock_holders:
            if str(h.get("source", "")).lower() != "cluster-hub":
                external_lock_holder = h
                break

        covered_pids: set[int] = set()
        for w in workers:
            active_svc = svc_state.get(w.service_name) == "active" if w.service_name else False
            holder = self._probe_worker_lock(w)
            is_ext_locked = False
            if holder and str(holder.get("source", "")).lower() != "cluster-hub":
                task_str = str(holder.get("task", "")).lower()
                if not w.match_keywords or any(k.lower() in task_str for k in w.match_keywords):
                    is_ext_locked = True
                elif w.source_kind == "local_webui" and not any(
                    any(k.lower() in task_str for k in ow.match_keywords)
                    for ow in workers
                    if ow.id != w.id and ow.lock_glob == w.lock_glob and ow.source_kind == "cloud_web"
                ):
                    is_ext_locked = True

            matched_procs = [
                p
                for p in gpu_procs
                if not p.managed
                and any(
                    k.lower() in p.human_label.lower()
                    or k.lower() in p.project_name.lower()
                    or k.lower() in p.name.lower()
                    for k in w.match_keywords
                )
            ]
            vram_mb = sum(p.used_vram_mb for p in matched_procs)
            max_sm = max((p.sm_util_percent or 0 for p in matched_procs), default=0)
            direction = w.direction or f"{self.config.host_label(w.source_host)} → {self.config.host_label(w.node_id)}"

            if w.is_comfyui and w.queue_url:
                comfy_run, comfy_pend = 0, 0
                if active_svc:
                    try:
                        with httpx.Client(timeout=1.0, trust_env=False) as client:
                            r = client.get(w.queue_url)
                        if r.status_code == 200:
                            comfy_run, comfy_pend = parse_comfyui_queue(r.text)
                    except httpx.HTTPError:
                        pass
                detail = (
                    f"运行 {comfy_run} · 排队 {comfy_pend}"
                    if (comfy_run or comfy_pend)
                    else (w.idle_hint if active_svc else w.stopped_hint)
                )
                status = "active" if comfy_run else ("queued" if comfy_pend else ("idle" if active_svc else "stopped"))
                if status in ("active", "queued"):
                    covered_pids.update(p.pid for p in matched_procs)
                activities.append(
                    ExternalActivity(
                        id=w.id,
                        source_kind=w.source_kind,
                        source_host=w.source_host if w.source_host in ("5080", "mac", "laptop", "public_cloud") else "5080",
                        direction=direction,
                        human_title=w.human_title,
                        detail=detail,
                        node_id=w.node_id,
                        vram_mb=vram_mb,
                        status=status,
                        can_control=w.can_control,
                        service_name=w.service_name,
                        queue_running=comfy_run,
                        queue_pending=comfy_pend,
                        reserves_slot=w.reserves_slot,
                        source_origin="probe",
                        updated_at=now,
                    )
                )
                continue

            q_urls = list(dict.fromkeys([u for u in ([w.queue_url] + list(w.queue_urls)) if u]))
            q_run = 0
            q_pend = 0
            q_title = ""
            if q_urls:
                try:
                    with httpx.Client(timeout=0.8, trust_env=False) as client:
                        for q_url in q_urls:
                            try:
                                r = client.get(q_url)
                            except httpx.HTTPError:
                                continue
                            if r.status_code == 200:
                                r_run, r_pend, r_title = parse_worker_queue_response(r.text)
                                q_run += r_run
                                q_pend += r_pend
                                if not q_title and r_title:
                                    q_title = r_title
                except httpx.HTTPError:
                    pass

            if q_run > 0:
                detail = (
                    f"运行 {q_run}"
                    + (f" · 排队 {q_pend}" if q_pend else "")
                    + (f" · {q_title}" if q_title else "")
                    + (f" · 显存 {vram_mb / 1024:.1f}GB" if vram_mb >= 1024 else "")
                )
                status = "active"
                covered_pids.update(p.pid for p in matched_procs)
            elif q_pend > 0:
                detail = f"排队 {q_pend}" + (f" · 显存 {vram_mb / 1024:.1f}GB" if vram_mb >= 1024 else "")
                status = "queued"
                covered_pids.update(p.pid for p in matched_procs)
            elif is_ext_locked and holder:
                task_lbl = str(holder.get("task", ""))
                sm_tail = f" · SM {max_sm}%" if max_sm > 0 else ""
                detail = (f"{w.active_hint}: {task_lbl}" if task_lbl else w.active_hint) + sm_tail
                status = "active"
                covered_pids.update(p.pid for p in matched_procs)
            elif max_sm >= 5:
                detail = f"正在推理 · SM {max_sm}% · 显存 {vram_mb / 1024:.1f}GB"
                status = "active"
                covered_pids.update(p.pid for p in matched_procs)
            elif vram_mb >= 2048 and (gpu_util or 0.0) >= 10.0:
                detail = f"正在推理 · GPU {int(round(gpu_util or 0))}% · 显存 {vram_mb / 1024:.1f}GB"
                status = "active"
                covered_pids.update(p.pid for p in matched_procs)
            elif active_svc:
                tail = _read_tail_lines(Path(w.log_path), 3) if w.log_path else ""
                base_idle = tail.splitlines()[-1][:140] if tail else w.idle_hint
                detail = (
                    f"模型驻留显存 {vram_mb / 1024:.1f}GB · {base_idle}"
                    if vram_mb >= 2048
                    else base_idle
                )
                status = "idle"
            else:
                detail = w.stopped_hint
                status = "stopped"

            activities.append(
                ExternalActivity(
                    id=w.id,
                    source_kind=w.source_kind,
                    source_host=w.source_host if w.source_host in ("5080", "mac", "laptop", "public_cloud") else "5080",
                    direction=direction,
                    human_title=w.human_title,
                    detail=detail,
                    node_id=w.node_id,
                    vram_mb=vram_mb,
                    status=status,
                    can_control=w.can_control,
                    service_name=w.service_name,
                    queue_running=q_run,
                    queue_pending=q_pend,
                    active_task=q_title,
                    reserves_slot=w.reserves_slot,
                    source_origin="probe",
                    updated_at=now,
                )
            )

        excluded_kws = self.config.excluded_activity_labels()
        seen_proj: set[str] = set()
        local_id = self.config.local_node.id
        local_lbl = self.config.host_label(local_id)
        for p in gpu_procs:
            if p.managed or p.pid in covered_pids:
                continue
            sm_val = p.sm_util_percent or 0
            is_busy_gpu = sm_val >= 5
            if not is_busy_gpu and p.used_vram_mb < 300:
                continue
            if not is_busy_gpu and any(k.lower() in p.human_label.lower() for k in excluded_kws if k):
                continue
            key = p.human_label or p.project_name or p.name
            if key in seen_proj:
                continue
            seen_proj.add(key)
            detail = (
                f"PID {p.pid} · SM {sm_val}% · 显存 {p.used_vram_mb} MiB"
                if is_busy_gpu
                else f"PID {p.pid} · 占用显存 {p.used_vram_mb} MiB"
            )
            activities.append(
                ExternalActivity(
                    id=f"ext-proc-{p.pid}",
                    source_kind="manual_cli",
                    source_host="5080" if local_id == "5080" else "5080",
                    direction=f"手动终端 → {local_lbl}",
                    human_title=p.human_label or f"外部进程 ({p.name})",
                    detail=detail,
                    node_id=local_id,
                    vram_mb=p.used_vram_mb,
                    status="active",
                    can_control=False,
                    reserves_slot=False,
                    source_origin="probe",
                    updated_at=now,
                )
            )

        return activities, external_lock_holder

    def _collect_local_sync(self) -> NodeSnapshot:
        now = time.time()
        local_cfg = self.config.local_node
        snap = NodeSnapshot(
            id=local_cfg.id,
            label=local_cfg.label,
            role=local_cfg.role,
            online=True,
            hostname=socket.gethostname(),
            updated_at=now,
        )
        cur_cpu = _read_linux_cpu_times()
        if cur_cpu and self._prev_cpu:
            dt = cur_cpu[0] - self._prev_cpu[0]
            di = cur_cpu[1] - self._prev_cpu[1]
            if dt > 0:
                snap.cpu_percent = round(max(0.0, min(100.0, 100.0 * (dt - di) / dt)), 1)
        self._prev_cpu = cur_cpu

        mem_total, mem_used, mem_avail = _read_linux_mem()
        snap.mem_total_mb = mem_total
        snap.mem_used_mb = mem_used
        snap.mem_available_mb = mem_avail

        rc_d, out_d, _ = _run_cmd_sync(
            ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,FSTYPE,MOUNTPOINT,MODEL,TRAN,ROTA"],
            timeout=2.5,
        )
        local_disks = parse_linux_lsblk_disks(out_d) if rc_d == 0 and out_d.strip() else []
        if local_disks:
            snap.disks = local_disks
            d0 = local_disks[0]
            snap.disk_mount = d0.mount
            snap.disk_total_gb = d0.total_gb
            snap.disk_used_gb = d0.used_gb
            snap.disk_free_gb = d0.free_gb
        else:
            try:
                du = shutil.disk_usage(local_cfg.disk_mount or "/")
                snap.disk_mount = local_cfg.disk_mount or "/"
                snap.disk_total_gb = round(du.total / (1024**3), 1)
                snap.disk_used_gb = round(du.used / (1024**3), 1)
                snap.disk_free_gb = round(du.free / (1024**3), 1)
                snap.disks = [
                    DiskInfo(
                        mount=snap.disk_mount,
                        label="系统盘 (/)" if snap.disk_mount == "/" else snap.disk_mount,
                        kind="disk",
                        total_gb=snap.disk_total_gb,
                        used_gb=snap.disk_used_gb,
                        free_gb=snap.disk_free_gb,
                        is_system=snap.disk_mount == "/",
                    )
                ]
            except OSError:
                pass

        rc, out, err = _run_cmd_sync(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            timeout=3.0,
        )
        if rc == 0:
            parsed = parse_nvidia_smi_gpu(out)
            if parsed:
                snap.gpu_name = str(parsed["gpu_name"])
                snap.vram_total_mb = int(parsed["vram_total_mb"])
                snap.vram_used_mb = int(parsed["vram_used_mb"])
                snap.vram_free_mb = int(parsed["vram_free_mb"])
                snap.gpu_util_percent = float(parsed["gpu_util_percent"])
                snap.gpu_temp_c = float(parsed["gpu_temp_c"])
                snap.gpu_power_w = float(parsed["gpu_power_w"])
                snap.chip = snap.gpu_name
        else:
            snap.error = f"nvidia-smi failed: {err.strip()[:120]}"

        rc_p, out_p, _ = _run_cmd_sync(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=3.0,
        )
        if rc_p == 0:
            managed_pgids = self._get_managed_pgids()
            procs, external_mb = parse_nvidia_smi_apps(out_p, managed_pgids, config=self.config)
            rc_pm, out_pm, _ = _run_cmd_sync(["nvidia-smi", "pmon", "-c", "1"], timeout=2.0)
            if rc_pm == 0 and out_pm.strip():
                pmon_map = parse_nvidia_smi_pmon(out_pm)
                for p in procs:
                    if p.pid in pmon_map:
                        p.sm_util_percent = pmon_map[p.pid]
            snap.gpu_processes = procs
            snap.external_vram_mb = external_mb

        acts, lock_holder = self._collect_external_activities_sync(
            snap.gpu_processes, gpu_util=snap.gpu_util_percent
        )
        with self._lock:
            self._activities_by_node[local_cfg.id] = acts
            self._gpu_lock_holder = lock_holder
        if lock_holder:
            snap.extra["gpu_lock_holder"] = lock_holder

        if self._scheduled_updated_at == 0.0 or (now - self._scheduled_updated_at) >= 30.0:
            sched = collect_local_scheduled_tasks(node_id=local_cfg.id, now=now)
            with self._lock:
                self._scheduled_tasks = sched
                self._scheduled_updated_at = now

        self._record_primary_health(snap, now)
        with self._lock:
            self._snapshots[local_cfg.id] = snap
        return snap

    def _record_node_history(self, node_id: str, snap: NodeSnapshot, now: float) -> MetricPoint:
        """Append a telemetry point for any node and expose the latest 60 points."""
        vram_pct = 0.0
        if snap.vram_total_mb and snap.vram_total_mb > 0 and snap.vram_used_mb is not None:
            vram_pct = round(max(0.0, min(100.0, 100.0 * snap.vram_used_mb / snap.vram_total_mb)), 1)
        gpu_util = round(float(snap.gpu_util_percent or 0.0), 1)
        cpu_pct = round(max(0.0, min(100.0, float(snap.cpu_percent or 0.0))), 1)
        mem_pct = 0.0
        if snap.mem_total_mb and snap.mem_total_mb > 0 and snap.mem_used_mb is not None:
            mem_pct = round(max(0.0, min(100.0, 100.0 * snap.mem_used_mb / snap.mem_total_mb)), 1)
        pt = MetricPoint(
            ts=now,
            vram_pct=vram_pct,
            gpu_util=gpu_util,
            ext_vram_mb=int(snap.external_vram_mb or 0),
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
        )
        dq = self._histories.setdefault(node_id, collections.deque(maxlen=100))
        dq.append(pt)
        snap.history = list(dq)[-60:]
        return pt

    def _record_primary_health(self, snap: NodeSnapshot, now: float) -> None:
        """Append primary GPU node telemetry point and evaluate sustained idle-VRAM zombie warning."""
        pt = self._record_node_history(snap.id, snap, now)
        gpu_util = pt.gpu_util

        has_managed_gpu = any(p.managed for p in snap.gpu_processes)
        is_zombie_state = (
            not has_managed_gpu
            and (snap.external_vram_mb or 0) >= 4096
            and gpu_util <= 3.0
        )
        if is_zombie_state:
            if self._zombie_since is None:
                self._zombie_since = now
            idle_sec = now - self._zombie_since
            if idle_sec >= 180.0:
                top_ext = sorted(
                    (p for p in snap.gpu_processes if not p.managed and p.used_vram_mb > 0),
                    key=lambda p: p.used_vram_mb,
                    reverse=True,
                )
                top_lbl = top_ext[0].human_label if top_ext else "外部进程"
                mins = int(idle_sec // 60)
                snap.zombie_warning = (
                    f"疑似僵尸占卡：{top_lbl} 等占用 {snap.external_vram_mb / 1024:.1f}GB 显存，"
                    f"但 GPU 利用率连续 {mins} 分钟 ≤ 3%，可检查是否残留模型缓存"
                )
        else:
            self._zombie_since = None
            snap.zombie_warning = ""

    def _parse_sections(self, out: str) -> dict[str, list[str]]:
        sections: dict[str, list[str]] = {}
        cur = ""
        for ln in out.splitlines():
            if ln.startswith("__") and ln.endswith("__"):
                cur = ln
                sections[cur] = []
            elif cur:
                sections[cur].append(ln)
        return sections

    def _collect_macos_sync(self, rn: RemoteNodeConfig) -> NodeSnapshot:
        now = time.time()
        script = (
            'echo "__HOST__"; hostname; '
            'echo "__CHIP__"; sysctl -n machdep.cpu.brand_string; '
            'echo "__MEMBYTES__"; sysctl -n hw.memsize; '
            'echo "__VMSTAT__"; vm_stat; '
            'echo "__TOP__"; top -l 1 -n 0 | grep "CPU usage"; '
            'echo "__DF__"; df -k; '
            'echo "__DISKS__"; '
            'for mp in "/" /Volumes/*; do '
            '[ -e "$mp" ] || continue; [ -L "$mp" ] && continue; '
            'echo "MP=$mp"; '
            'diskutil info "$mp" 2>/dev/null | grep -E "Volume Name:|Protocol:|Solid State:" || true; '
            'done; '
            'echo "__OLLAMA__"; (command -v ollama >/dev/null 2>&1 || [ -x /opt/homebrew/bin/ollama ]) '
            '&& /opt/homebrew/bin/ollama ps 2>/dev/null || true'
        )
        rc, out, err = _run_cmd_sync(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=2",
                "-o",
                "ServerAliveInterval=2",
                "-o",
                "ServerAliveCountMax=1",
                rn.ssh_host,
                script,
            ],
            timeout=6.0,
        )
        if rc != 0:
            snap = NodeSnapshot(
                id=rn.id,
                label=rn.label,
                role=rn.role,
                online=False,
                updated_at=now,
                error=err.strip()[:120] or "SSH unreachable",
            )
            with self._lock:
                self._snapshots[rn.id] = snap
                self._activities_by_node[rn.id] = []
            return snap

        sections = self._parse_sections(out)
        host = "\n".join(sections.get("__HOST__", [])).strip()
        chip = "\n".join(sections.get("__CHIP__", [])).strip()
        mem_bytes = _parse_int("\n".join(sections.get("__MEMBYTES__", [])).strip())
        mem_total, mem_used, mem_avail = parse_mac_vm_stat("\n".join(sections.get("__VMSTAT__", [])), mem_bytes)
        cpu_pct = parse_mac_cpu("\n".join(sections.get("__TOP__", [])))
        df_text = "\n".join(sections.get("__DF__", []))
        disks_text = "\n".join(sections.get("__DISKS__", []))
        mac_disks = parse_macos_disks(df_text, disks_text)
        df_info = parse_df_k(df_text)
        ollama_models = parse_ollama_ps("\n".join(sections.get("__OLLAMA__", [])))

        snap = NodeSnapshot(
            id=rn.id,
            label=rn.label,
            role=rn.role,
            online=True,
            hostname=host or rn.ssh_host,
            chip=chip,
            cpu_percent=cpu_pct,
            mem_total_mb=mem_total,
            mem_used_mb=mem_used,
            mem_available_mb=mem_avail,
            ollama_models=ollama_models,
            updated_at=now,
        )
        if mac_disks:
            snap.disks = mac_disks
            d0 = mac_disks[0]
            snap.disk_mount = d0.mount
            snap.disk_total_gb = d0.total_gb
            snap.disk_used_gb = d0.used_gb
            snap.disk_free_gb = d0.free_gb
        elif df_info:
            snap.disk_mount, snap.disk_total_gb, snap.disk_used_gb, snap.disk_free_gb = df_info
            snap.disks = [
                DiskInfo(
                    mount=snap.disk_mount,
                    label="系统盘 (/)" if snap.disk_mount == "/" else Path(snap.disk_mount).name,
                    kind="disk",
                    total_gb=snap.disk_total_gb,
                    used_gb=snap.disk_used_gb,
                    free_gb=snap.disk_free_gb,
                    is_system=snap.disk_mount == "/",
                )
            ]
        self._record_node_history(rn.id, snap, now)
        node_workers = [
            w
            for w in self.config.external_workers
            if self.config.is_same_node(w.node_id, rn.id) and w.service_manager != "heartbeat"
        ]
        with self._lock:
            self._snapshots[rn.id] = snap
            if not _has_ollama_worker(node_workers):
                existing = [
                    a for a in self._activities_by_node.get(rn.id, []) if a.id != f"ext-{rn.id}-ollama"
                ]
                if ollama_models:
                    existing.append(
                        ExternalActivity(
                            id=f"ext-{rn.id}-ollama",
                            source_kind="mac_service",
                            source_host="mac",
                            direction=f"{self.config.host_label(rn.id)} 服务 → {self.config.host_label(rn.id)}",
                            human_title=f"{rn.label} Ollama 本地推理",
                            detail=f"已加载模型: {', '.join(ollama_models)}",
                            node_id=rn.id,
                            status="active",
                            can_control=False,
                            active_task=", ".join(ollama_models[:3]),
                            reserves_slot=False,
                            source_origin="probe",
                            updated_at=now,
                        )
                    )
                self._activities_by_node[rn.id] = existing
        return snap

    def _collect_macos_workers_sync(self, rn: RemoteNodeConfig) -> list[ExternalActivity]:
        now = time.time()
        workers = [
            w
            for w in self.config.external_workers
            if self.config.is_same_node(w.node_id, rn.id) and w.service_manager != "heartbeat"
        ]
        if not workers:
            return []

        with self._lock:
            cur_snap = self._snapshots.get(rn.id)
            if cur_snap and not cur_snap.online:
                self._activities_by_node[rn.id] = []
                return []
            ollama_models = list(cur_snap.ollama_models) if cur_snap else []

        nonce = secrets.token_hex(4)
        parts_sh: list[str] = [
            'export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH";'
        ]

        launchd_labels = [
            w.service_name
            for w in workers
            if w.service_manager == "launchd" and w.service_name and _SAFE_LABEL_RE.fullmatch(w.service_name)
        ]
        if launchd_labels:
            parts_sh.append(f'echo "__CH_{nonce}_LAUNCHCTL__"; UID_NUM=$(id -u);')
            for lbl in launchd_labels:
                parts_sh.append(
                    f'/bin/launchctl print "gui/$UID_NUM/{lbl}" >/dev/null 2>&1 '
                    f'&& echo "L|{lbl}|active" || echo "L|{lbl}|stopped";'
                )

        docker_names = [
            w.docker_container.lstrip("/")
            for w in workers
            if w.service_manager == "docker"
            and w.docker_container
            and _SAFE_CONTAINER_RE.fullmatch(w.docker_container.lstrip("/"))
        ]
        if docker_names:
            q_containers = " ".join(shlex.quote(c) for c in docker_names)
            parts_sh.append(
                f'echo "__CH_{nonce}_DOCKER__"; '
                'DBIN=$(command -v docker || echo /usr/local/bin/docker); '
                f'if [ -x "$DBIN" ]; then "$DBIN" inspect --format "{{{{.Name}}}}|{{{{.State.Status}}}}" {q_containers} 2>/dev/null || true; fi;'
            )

        if any(w.process_pattern for w in workers):
            parts_sh.append(f'echo "__CH_{nonce}_PS__"; ps -axo pid,%cpu,rss,command 2>/dev/null || true;')

        http_workers = [
            w for w in workers if w.health_url and w.health_url.startswith(("http://127.0.0.1", "http://localhost"))
        ]
        if http_workers:
            parts_sh.append(f'echo "__CH_{nonce}_HTTP__";')
            for w in http_workers:
                q_url = shlex.quote(w.health_url)
                q_id = shlex.quote(w.id)
                parts_sh.append(
                    f'CODE=$(/usr/bin/curl -fsS -o /dev/null -w "%{{http_code}}" --connect-timeout 1 --max-time 2 --noproxy "*" {q_url} 2>/dev/null || echo 0); '
                    f'echo {q_id}"|$CODE";'
                )

        log_workers = [w for w in workers if w.log_path and "\n" not in w.log_path and "\r" not in w.log_path]
        if log_workers:
            parts_sh.append(f'echo "__CH_{nonce}_LOGS__";')
            for w in log_workers:
                q_id = shlex.quote(w.id)
                raw_lp = w.log_path
                if raw_lp.startswith("~/"):
                    lp_expr = '"$HOME"/' + shlex.quote(raw_lp[2:])
                else:
                    lp_expr = shlex.quote(raw_lp)
                parts_sh.append(
                    f'if [ -f {lp_expr} ]; then '
                    f'LINE=$(tail -c 512 {lp_expr} 2>/dev/null | tr "\\r" "\\n" | sed "s/__CH_/__ch_/g" | tail -n 1); '
                    f'echo {q_id}"|$LINE"; fi;'
                )

        parts_sh.append("exit 0")
        script = " ".join(parts_sh)

        rc, out, _err = _run_cmd_sync(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=2",
                "-o",
                "ServerAliveInterval=2",
                "-o",
                "ServerAliveCountMax=1",
                rn.ssh_host,
                script,
            ],
            timeout=8.0,
        )
        if rc != 0:
            with self._lock:
                self._activities_by_node[rn.id] = []
            return []

        sections = _parse_nonce_sections(out, nonce)
        parsed = parse_remote_macos_workers(
            workers=workers,
            sections=sections,
            ollama_models=ollama_models,
            host_label_fn=self.config.host_label,
            node_id=rn.id,
            now=now,
        )
        with self._lock:
            self._activities_by_node[rn.id] = parsed
        return [a.model_copy(deep=True) for a in parsed]

    def _collect_linux_remote_sync(self, rn: RemoteNodeConfig) -> NodeSnapshot:
        now = time.time()
        script = (
            'echo "__HOST__"; hostname; '
            'echo "__MEM__"; free -m 2>/dev/null | awk "/Mem:/ {print \\$2, \\$3, \\$7}"; '
            'echo "__LOAD__"; cut -d" " -f1 /proc/loadavg 2>/dev/null || true; '
            'echo "__NPROC__"; nproc 2>/dev/null || echo 1; '
            f'echo "__DF__"; df -k {rn.disk_mount or "/"} 2>/dev/null || true'
        )
        rc, out, err = _run_cmd_sync(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", rn.ssh_host, script],
            timeout=4.0,
        )
        if rc != 0:
            snap = NodeSnapshot(
                id=rn.id,
                label=rn.label,
                role=rn.role,
                online=False,
                updated_at=now,
                error=err.strip()[:100] or "Offline",
            )
            self._snapshots[rn.id] = snap
            return snap

        sections = self._parse_sections(out)
        host = "\n".join(sections.get("__HOST__", [])).strip()
        snap = NodeSnapshot(
            id=rn.id,
            label=rn.label,
            role=rn.role,
            online=True,
            hostname=host or rn.fallback_hostname or rn.ssh_host,
            updated_at=now,
        )
        mem_parts = "\n".join(sections.get("__MEM__", [])).split()
        if len(mem_parts) >= 3:
            snap.mem_total_mb = _parse_int(mem_parts[0])
            snap.mem_used_mb = _parse_int(mem_parts[1])
            snap.mem_available_mb = _parse_int(mem_parts[2])
        load1 = _parse_float("\n".join(sections.get("__LOAD__", [])).strip())
        nproc = max(1, _parse_int("\n".join(sections.get("__NPROC__", [])).strip(), 1))
        snap.cpu_percent = round(min(100.0, 100.0 * load1 / nproc), 1)
        df_info = parse_df_k("\n".join(sections.get("__DF__", [])))
        if df_info:
            snap.disk_mount, snap.disk_total_gb, snap.disk_used_gb, snap.disk_free_gb = df_info
            snap.disks = [
                DiskInfo(
                    mount=snap.disk_mount,
                    label="系统盘 (/)" if snap.disk_mount == "/" else snap.disk_mount,
                    kind="disk",
                    total_gb=snap.disk_total_gb,
                    used_gb=snap.disk_used_gb,
                    free_gb=snap.disk_free_gb,
                    is_system=snap.disk_mount == "/",
                )
            ]
        self._record_node_history(rn.id, snap, now)
        self._snapshots[rn.id] = snap
        return snap

    def _collect_qnap_sync(self, rn: RemoteNodeConfig) -> NodeSnapshot:
        now = time.time()
        script = (
            'echo "__HOST__"; hostname; '
            'echo "__UNAME__"; uname -m; '
            'echo "__LOAD__"; cut -d" " -f1 /proc/loadavg 2>/dev/null || true; '
            'echo "__NPROC__"; nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo 2>/dev/null || echo 1; '
            'echo "__DF__"; df -k 2>/dev/null || true; '
            'echo "__MEM__"; free -m 2>/dev/null | awk "/Mem:/ {print \\$2, \\$3, \\$7}" || true'
        )
        rc, out, err = _run_cmd_sync(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", rn.ssh_host, script],
            timeout=5.0,
        )
        if rc != 0:
            snap = NodeSnapshot(
                id=rn.id,
                label=rn.label,
                role=rn.role,
                online=False,
                updated_at=now,
                error=err.strip()[:100] or "SSH unreachable",
            )
            self._snapshots[rn.id] = snap
            return snap

        sections = self._parse_sections(out)
        snap = NodeSnapshot(
            id=rn.id,
            label=rn.label,
            role=rn.role,
            online=True,
            hostname="\n".join(sections.get("__HOST__", [])).strip() or rn.fallback_hostname or rn.ssh_host,
            chip="\n".join(sections.get("__UNAME__", [])).strip(),
            updated_at=now,
        )
        load_raw = "\n".join(sections.get("__LOAD__", [])).strip()
        if load_raw:
            load1 = _parse_float(load_raw)
            nproc = max(1, _parse_int("\n".join(sections.get("__NPROC__", [])).strip(), 1))
            snap.cpu_percent = round(min(100.0, 100.0 * load1 / nproc), 1)
        df_info = parse_df_k("\n".join(sections.get("__DF__", [])), prefer_cached=rn.prefer_cached_disk)
        if df_info:
            snap.disk_mount, snap.disk_total_gb, snap.disk_used_gb, snap.disk_free_gb = df_info
            snap.disks = [
                DiskInfo(
                    mount=snap.disk_mount,
                    label=snap.disk_mount,
                    kind="nas",
                    total_gb=snap.disk_total_gb,
                    used_gb=snap.disk_used_gb,
                    free_gb=snap.disk_free_gb,
                    is_system=False,
                )
            ]
        mem_parts = "\n".join(sections.get("__MEM__", [])).split()
        if len(mem_parts) >= 2:
            snap.mem_total_mb = _parse_int(mem_parts[0])
            snap.mem_used_mb = _parse_int(mem_parts[1])
            snap.mem_available_mb = (
                _parse_int(mem_parts[2])
                if len(mem_parts) >= 3
                else max(0, snap.mem_total_mb - snap.mem_used_mb)
            )
        self._record_node_history(rn.id, snap, now)
        self._snapshots[rn.id] = snap
        return snap

    async def _sleep_or_refresh(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _loop_local(self) -> None:
        while not self._stop_event.is_set():
            await self.poll_local_once()
            await self._sleep_or_refresh(3.0)

    async def _loop_remote(self, rn: RemoteNodeConfig) -> None:
        while not self._stop_event.is_set():
            snap = await self.poll_remote_once(rn)
            await self._sleep_or_refresh(rn.poll_interval_sec if snap.online else rn.offline_poll_interval_sec)

    async def _loop_remote_workers(self, rn: RemoteNodeConfig) -> None:
        while not self._stop_event.is_set():
            await self.poll_remote_workers_once(rn)
            await self._sleep_or_refresh(10.0)

    async def _refresh_watcher(self) -> None:
        while not self._stop_event.is_set():
            await self._force_refresh.wait()
            self._force_refresh.clear()
            self._scheduled_updated_at = 0.0
            coros: list[object] = [self.poll_local_once()] + [
                self.poll_remote_once(rn) for rn in self.config.remote_nodes
            ]
            await asyncio.gather(*coros, return_exceptions=True)
            worker_coros = [
                self.poll_remote_workers_once(rn)
                for rn in self.config.remote_nodes
                if rn.platform == "macos"
                and any(
                    self.config.is_same_node(w.node_id, rn.id) and w.service_manager != "heartbeat"
                    for w in self.config.external_workers
                )
            ]
            if worker_coros:
                await asyncio.gather(*worker_coros, return_exceptions=True)

    def start(self) -> None:
        if self._tasks:
            return
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._loop_local(), name=f"telemetry-{self.config.local_node.id}"),
            *[
                asyncio.create_task(self._loop_remote(rn), name=f"telemetry-{rn.id}")
                for rn in self.config.remote_nodes
            ],
            *[
                asyncio.create_task(self._loop_remote_workers(rn), name=f"telemetry-workers-{rn.id}")
                for rn in self.config.remote_nodes
                if rn.platform == "macos"
                and any(
                    self.config.is_same_node(w.node_id, rn.id) and w.service_manager != "heartbeat"
                    for w in self.config.external_workers
                )
            ],
            asyncio.create_task(self._refresh_watcher(), name="telemetry-refresh"),
        ]

    async def stop(self) -> None:
        self._stop_event.set()
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
