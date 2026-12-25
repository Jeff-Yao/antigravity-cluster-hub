from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from cluster_hub.config import ClusterConfig, get_cluster_config

_CONV_CACHE: dict[str, tuple[float, dict[str, str]]] = {}
_CACHE_TTL_SEC = 15.0

_DEFAULT_HOST_LABELS = {
    "5080": "5080",
    "mac": "Mac",
    "laptop": "Laptop",
    "public_cloud": "公有云",
}

_JOB_TYPE_LABELS = {
    "gpu": "GPU 算力任务",
    "cpu": "CPU 批处理",
    "mlx": "MLX 推理",
    "ollama": "Ollama 模型",
    "build": "构建/测试",
    "io": "文件/数据同步",
}


def _host_label(host_id: str | None, config: ClusterConfig | None = None) -> str:
    if not host_id:
        return "自动"
    cfg = config or get_cluster_config()
    if host_id in cfg.host_labels:
        return cfg.host_labels[host_id]
    return _DEFAULT_HOST_LABELS.get(host_id, host_id)


def infer_project_from_path(cwd: str, config: ClusterConfig | None = None) -> str:
    """Extract a concise, human-readable project name from a filesystem path."""
    if not cwd:
        return ""
    norm = cwd.replace("\\", "/").strip()
    patterns = (
        r"/(?:home/[^/]+|Users/[^/]+)/projects/worktrees/([^/]+)",
        r"/(?:home/[^/]+|Users/[^/]+)/\.gemini/antigravity/worktrees/([^/]+)",
        r"/(?:home/[^/]+|Users/[^/]+)/\.gemini/antigravity/scratch/([^/]+)",
        r"/(?:home/[^/]+|Users/[^/]+)/projects/gpu-compute/(?:robotics/)?([^/]+)",
        r"/(?:home/[^/]+|Users/[^/]+)/projects/(?:active|infra|open-source|courses)/([^/]+)",
        r"/(?:home/[^/]+|Users/[^/]+)/projects/([^/]+)",
    )
    for pat in patterns:
        m = re.search(pat, norm)
        if m:
            return m.group(1)
    name = Path(norm).name
    cfg = config or get_cluster_config()
    ignored = set(cfg.ignored_path_names) | {"", "/", "home", "Users", "scratch", "projects"}
    if name in ignored:
        return ""
    return name


def format_direction(
    source_kind: str,
    source_host: str,
    target: str | None,
    config: ClusterConfig | None = None,
) -> str:
    """Format a concise human-readable dispatch direction badge."""
    tgt_label = _host_label(target, config)
    if source_kind == "cloud_web":
        return f"公有云 → {tgt_label}"
    if source_kind == "local_webui":
        return f"本地 WebUI → {tgt_label}"
    if source_kind == "mac_service":
        return f"Mac 服务 → {tgt_label}"
    if source_kind == "manual_cli":
        src = _host_label(source_host, config)
        return f"{src} 终端 → {tgt_label}"
    src = _host_label(source_host, config)
    return f"{src} 会话 → {tgt_label}"


def build_human_summary(
    title: str,
    command: str,
    job_type: str,
    target: str | None,
    vram_gb: float,
    config: ClusterConfig | None = None,
) -> str:
    """Create a short human-readable Chinese description without raw shell noise."""
    tgt_label = _host_label(target, config) if target else "自动选节点"
    t_label = _JOB_TYPE_LABELS.get(job_type, job_type)
    vram_part = f" · 预估 {vram_gb:g}GB 显存" if vram_gb > 0 else ""
    clean_title = (title or "").strip()
    if clean_title:
        return f"在 {tgt_label} 执行{t_label}「{clean_title}」{vram_part}"
    cmd_head = (command or "").strip().split("\n")[0][:48]
    return f"在 {tgt_label} 执行{t_label} ({cmd_head}){vram_part}"


def resolve_local_conversation(conversation_id: str) -> dict[str, str]:
    """Query Antigravity's local ConversationService for human-readable title/project.

    Safe to call when env vars are absent: returns {} gracefully.
    """
    cid = (conversation_id or "").strip()
    if not cid:
        return {}
    now = time.time()
    cached = _CONV_CACHE.get(cid)
    if cached and (now - cached[0]) < _CACHE_TTL_SEC:
        return dict(cached[1])

    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_addr or not csrf:
        return {}

    url = f"http://{ls_addr}/product.v1.ConversationService/GetConversation"
    headers = {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
        "x-antigravity-csrf-token": csrf,
    }
    info: dict[str, str] = {}
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            resp = client.post(url, headers=headers, json={"conversationId": cid})
        if resp.status_code == 200:
            data: dict[str, Any] = resp.json()
            conv = data.get("conversation", data)
            ann = conv.get("annotations") or {}
            st = conv.get("state") or {}
            meta = conv.get("metadata") or {}
            title = (ann.get("title") or st.get("summary") or "").strip()
            if title:
                info["session_title"] = title[:120]
            proj_id = (meta.get("projectId") or "").strip()
            if proj_id and proj_id != "outside-of-project":
                info["project_id"] = proj_id
            run_state = (st.get("runState") or "").strip()
            if run_state:
                info["run_state"] = run_state
    except (httpx.HTTPError, ValueError):
        return {}

    _CONV_CACHE[cid] = (now, info)
    return dict(info)


def update_conversation_tags(conversation_id: str, new_tag: str, prefix: str = "hub:") -> bool:
    """Best-effort L4 writeback: update a single namespaced tag on a local conversation.

    Preserves existing non-matching tags. Silently returns False when LS env vars are absent.
    """
    cid = (conversation_id or "").strip()
    if not cid or not new_tag:
        return False
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_addr or not csrf:
        return False

    headers = {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
        "x-antigravity-csrf-token": csrf,
    }
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            r_get = client.post(
                f"http://{ls_addr}/product.v1.ConversationService/GetConversation",
                headers=headers,
                json={"conversationId": cid},
            )
            if r_get.status_code != 200:
                return False
            data: dict[str, Any] = r_get.json()
            conv = data.get("conversation", data)
            ann = conv.get("annotations") or {}
            existing = [str(t) for t in (ann.get("tags") or []) if not str(t).startswith(prefix)]
            existing.append(new_tag)
            r_upd = client.post(
                f"http://{ls_addr}/product.v1.ConversationService/UpdateConversation",
                headers=headers,
                json={"conversationId": cid, "annotations": {"tags": existing}},
            )
            return r_upd.status_code == 200
    except (httpx.HTTPError, ValueError):
        return False


def translate_gpu_process_label(
    proc_name: str,
    cmdline: str,
    cwd: str,
    managed: bool = False,
    job_id: str | None = None,
    config: ClusterConfig | None = None,
) -> tuple[str, str]:
    """Map raw GPU process metadata to (human_label, project_name) using ClusterConfig rules."""
    if managed:
        return f"Cluster Hub 托管 ({job_id or 'job'})", infer_project_from_path(cwd, config)

    low_cmd = (cmdline or "").lower()
    low_cwd = (cwd or "").lower()
    low_proc = (proc_name or "").lower()
    proj = infer_project_from_path(cwd, config)
    cfg = config or get_cluster_config()

    for rule in cfg.process_label_rules:
        kw_hit = any(k.lower() in low_cmd for k in rule.keywords)
        cwd_hit = any(k.lower() in low_cwd for k in rule.cwd_keywords)
        proc_hit = any(k.lower() == low_proc or k.lower() in low_proc for k in rule.proc_names)
        if kw_hit or cwd_hit or proc_hit:
            return rule.label, proj or rule.default_project

    if "comfyui" in low_cwd or ("main.py" in low_cmd and "8188" in low_cmd):
        return "🎨 ComfyUI WebUI 出图服务", "ComfyUI"
    if (
        "chrome" in low_cmd
        or "chromium" in low_cmd
        or "google-chrome" in low_cmd
        or "electron" in low_cmd
        or "firefox" in low_cmd
        or any(k in low_proc for k in ("chrome", "chromium", "electron", "firefox"))
    ):
        return "🌐 Chrome 浏览器渲染", "Browser"
    if "ollama" in low_cmd or "ollama" in low_proc:
        return "🤖 Ollama 本地模型推理", "Ollama"
    if "rustdesk" in low_cmd or "rustdesk" in low_proc:
        return "🖥️ RustDesk 远程桌面", "RustDesk"
    if "xorg" in low_cmd or "gnome-shell" in low_cmd or "wayland" in low_cmd:
        return "🖥️ 桌面显示合成", "Desktop"
    if "antigravity" in low_cmd:
        return "🧩 Antigravity 桌面渲染", "Antigravity"
    if proj:
        return f"⌨️ 终端任务 ({proj})", proj
    safe_name = Path((proc_name or "unknown").split()[0]).name[:28]
    return f"⚙️ 外部进程 ({safe_name})", ""
