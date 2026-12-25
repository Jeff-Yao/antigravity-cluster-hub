from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp import types
from mcp.server.mcpserver import MCPServer

from cluster_hub.session_resolver import (
    infer_project_from_path,
    resolve_local_conversation,
)

DAEMON_URL = os.environ.get("CLUSTER_HUB_URL", "http://127.0.0.1:18790").rstrip("/")
SOURCE_HOST = os.environ.get("CLUSTER_HUB_SOURCE_HOST", "5080")
APP_URI = "ui://cluster-hub/app.html"
SERVICE_NAME = "cluster-hub-daemon.service"

PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Cluster Hub", "hideFloatingComposer": True},
            {"type": "global", "title": "Cluster Hub"},
        ]
    },
}

APP_ONLY_META = {"ui": {"visibility": ["app"]}}


def _is_local_daemon() -> bool:
    host = (urlparse(DAEMON_URL).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _load_api_token() -> str:
    env_tok = os.environ.get("CLUSTER_HUB_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_path = Path(
        os.environ.get(
            "CLUSTER_HUB_TOKEN_FILE",
            str(Path.home() / ".local" / "share" / "antigravity-cluster-hub" / "api.token"),
        )
    ).expanduser()
    if tok_path.exists():
        try:
            return tok_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def _auth_headers() -> dict[str, str]:
    tok = _load_api_token()
    if tok and not _is_local_daemon():
        return {"Authorization": f"Bearer {tok}"}
    return {}


def _resolve_app_html_path() -> Path:
    env = os.environ.get("CLUSTER_HUB_APP_HTML")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[2] / "ui" / "dist" / "app.html"


def _check_health() -> bool:
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            return client.get(f"{DAEMON_URL}/api/health", headers=_auth_headers()).status_code == 200
    except httpx.HTTPError:
        return False


def _ensure_daemon_running() -> None:
    if not _is_local_daemon():
        return
    if _check_health():
        return

    try:
        subprocess.run(
            ["systemctl", "--user", "start", SERVICE_NAME],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass

    for _ in range(10):
        if _check_health():
            return
        time.sleep(0.25)

    plugin_root = Path(__file__).resolve().parents[2]
    py = plugin_root / ".venv" / "bin" / "python"
    if not py.exists():
        return
    try:
        log_dir = Path.home() / ".local" / "share" / "antigravity-cluster-hub"
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "daemon-fallback.log", "ab") as lf:
            subprocess.Popen(
                [str(py), "-m", "cluster_hub.daemon"],
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env={**os.environ, "PYTHONPATH": str(plugin_root / "src")},
            )
    except OSError:
        return

    for _ in range(12):
        if _check_health():
            return
        time.sleep(0.25)


def _api_request(
    method: str,
    path: str,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    _ensure_daemon_running()
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.request(
                method,
                f"{DAEMON_URL}{path}",
                json=json_body,
                params=params,
                headers=_auth_headers(),
            )
        if resp.status_code >= 400:
            return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
        return resp.json()
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"无法连接 Cluster Hub 守护进程 ({DAEMON_URL}): {exc}"}


def _enrich_provenance(
    cwd: str,
    conversation_id: str,
    session_title: str,
    project_name: str,
    session_label: str,
) -> tuple[str, str, str]:
    cid = (conversation_id or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "")).strip()
    stitle = (session_title or session_label or "").strip()
    pname = (project_name or infer_project_from_path(cwd)).strip()
    if cid and not stitle:
        resolved = resolve_local_conversation(cid)
        stitle = resolved.get("session_title", "")
    return cid, stitle, pname


def _fmt_clock(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return time.strftime("%H:%M", time.localtime(float(ts)))
    except (ValueError, TypeError, OSError):
        return ""


def _format_status_summary(state: dict[str, Any]) -> str:
    if state.get("ok") is False:
        return str(state.get("error", "获取状态失败"))
    lines = ["### Cluster Hub 实时集群全景状态"]
    for n in state.get("nodes", []):
        badge = "在线" if n.get("online") else "离线"
        pause_tag = " [队列已暂停]" if n.get("paused") else ""
        if not n.get("online"):
            lines.append(f"- **{n['label']} (`{n['id']}`)**: {badge} ({n.get('error') or '不可达'})")
            continue
        parts = [f"{badge}{pause_tag}"]
        if n.get("id") == "5080" and n.get("vram_total_mb"):
            parts.append(
                f"显存 {n.get('vram_used_mb', 0)}/{n['vram_total_mb']} MiB "
                f"(利用率 {n.get('gpu_util_percent', 0)}%, {n.get('gpu_temp_c', 0)}°C, 外部占卡 {n.get('external_vram_mb', 0)} MiB)"
            )
        if n.get("cpu_percent") is not None:
            parts.append(f"CPU {n['cpu_percent']}%")
        if n.get("mem_total_mb"):
            parts.append(f"内存可用 {n.get('mem_available_mb', 0)}/{n['mem_total_mb']} MiB")
        disks = n.get("disks") or []
        if len(disks) > 1:
            disk_items = [
                f"{d.get('label') or d.get('mount')} 余{d.get('free_gb', 0)}/{d.get('total_gb', 0)}G"
                for d in disks
            ]
            parts.append("磁盘: " + ", ".join(disk_items))
        elif n.get("disk_total_gb"):
            parts.append(f"磁盘余 {n.get('disk_free_gb', 0)}/{n['disk_total_gb']} GB ({n.get('disk_mount', '')})")
        if n.get("role") == "compute":
            parts.append(f"运行 {n.get('running_jobs', 0)} / 排队 {n.get('queued_jobs', 0)}")
        lines.append(f"- **{n['label']} (`{n['id']}`)**: " + " | ".join(parts))

    ext = state.get("external_activities") or []
    if ext:
        lines.append("\n### 公有云 & 本地服务")
        for a in ext:
            extra_bits: list[str] = []
            if a.get("source_origin") == "heartbeat":
                extra_bits.append("📡 实时上报")
            if a.get("progress_percent") is not None:
                extra_bits.append(f"{round(float(a['progress_percent']))}%")
            if a.get("cpu_percent"):
                extra_bits.append(f"CPU {a['cpu_percent']}%")
            if a.get("mem_mb"):
                extra_bits.append(f"内存 {round(float(a['mem_mb']) / 1024, 1)}G" if a["mem_mb"] >= 1024 else f"内存 {a['mem_mb']}MB")
            meta_txt = f" [{' · '.join(extra_bits)}]" if extra_bits else ""
            lines.append(f"- **[{a['direction']}] {a['human_title']}** ({a['status']}){meta_txt}: {a['detail']}")

    s = state.get("summary", {})
    lines.append(
        f"\n队列汇总: 运行 {s.get('running', 0)} | 外部阻塞 {s.get('blocked_external', 0)} | "
        f"排队 {s.get('queued', 0)} | 暂停 {s.get('paused', 0)} | "
        f"成功 {s.get('succeeded', 0)} | 失败 {s.get('failed', 0)}"
    )
    active = [
        j
        for j in state.get("jobs", [])
        if j.get("status") in ("running", "blocked_external", "queued")
    ]
    if active:
        lines.append("\n活跃任务:")
        for j in active[:10]:
            extra = f" — {j['block_reason']}" if j.get("block_reason") else ""
            eta_txt = f" | 预计 {_fmt_clock(j.get('projected_end_at'))} 完成" if j.get("projected_end_at") else ""
            src = j.get("session_title") or j.get("project_name") or j.get("source_host")
            lines.append(
                f"  - `{j['id']}` [{j['status']}] P{j.get('tier', 2)} ({j.get('direction', '')}) [{src}] {j['title']}{eta_txt}{extra}"
            )
    scheduled = state.get("scheduled_tasks") or []
    upcoming = [t for t in scheduled if t.get("next_run_at")][:3]
    if upcoming:
        lines.append("\n### 近期系统计划任务 (systemd / crontab)")
        for t in upcoming:
            src_lbl = "systemd" if t.get("source") == "systemd_timer" else "cron"
            lines.append(f"- `{_fmt_clock(t.get('next_run_at'))}` [{src_lbl}] {t.get('title', '')}")

    events = state.get("schedule_events") or []
    if events:
        lines.append("\n近期排期变更回执:")
        for ev in events[:5]:
            lines.append(f"  - rev#{ev.get('revision', 0)} ({_fmt_clock(ev.get('created_at'))}): {ev.get('summary', '')}")
    return "\n".join(lines)


def _tool_result(text: str, structured: dict[str, Any], is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structured_content=structured,
        is_error=is_error,
    )


mcp = MCPServer(
    name="cluster-hub",
    title="Cluster Hub 集群算力与队列",
    instructions="监控多节点异构集群与外部 Worker，提供动态 ETA 预测、甘特图拖拽排期与跨 Session 队列调度。",
    version="0.6.0",
)


@mcp.resource(
    APP_URI,
    name="Cluster Hub App",
    title="Cluster Hub",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def app_html() -> str:
    path = _resolve_app_html_path()
    if path.exists():
        return path.read_text(encoding="utf-8")
    return (
        "<!doctype html><html><body style='font-family:sans-serif;padding:24px'>"
        "<h3>Cluster Hub UI 尚未构建</h3>"
        "<p>请在项目 ui/ 目录执行 <code>npm run build</code>。</p>"
        "</body></html>"
    )


@mcp.tool(name="open_cluster_hub", title="Cluster Hub", meta=PANE_META)
def open_cluster_hub(filter_status: str = "all") -> types.CallToolResult:
    """打开 Cluster Hub 实时集群全景监控与会话反查调度面板（支持右侧栏与全屏视图）。"""
    state = _api_request("GET", "/api/state")
    if state.get("ok") is False:
        return _tool_result(str(state.get("error")), state, is_error=True)
    state["initialFilter"] = filter_status or "all"
    state["currentSourceHost"] = SOURCE_HOST
    return _tool_result(_format_status_summary(state), state)


@mcp.tool(name="cluster_status", title="查看集群实时状态")
def cluster_status() -> str:
    """获取 4 节点实时负载、公有云/本地服务状态、外部占卡进程及按会话汇总队列。"""
    state = _api_request("GET", "/api/state")
    return _format_status_summary(state)


@mcp.tool(name="cluster_submit_job", title="提交任务到集群队列")
def cluster_submit_job(
    title: str,
    command: str,
    cwd: str = "",
    target: str = "auto",
    job_type: str = "gpu",
    vram_gb: float = 8.0,
    allow_shared: bool = False,
    priority: int = 50,
    sync_dir: str = "",
    session_label: str = "",
    conversation_id: str = "",
    session_title: str = "",
    project_name: str = "",
    tier: int = 2,
    migratable: bool | None = None,
    estimated_duration_sec: int = 0,
    not_before_minutes: float = 0.0,
    on_reschedule_cmd: str = "",
) -> str:
    """将耗时 GPU 或 CPU/MLX/Ollama/构建批处理任务异步提交到 Cluster Hub 统一队列。

    自动记录来源节点与当前 Antigravity 会话标题，方便在面板中按 Session 秒级反查与甘特图拖拽改派。
    - title: 简明人类可读的任务名（例如「LoRA 风格微调 v3」）
    - target: 'auto' | '5080' | 'mac'
    - job_type: 'gpu' | 'cpu' | 'mlx' | 'ollama' | 'build' | 'io'
    - tier: 调度等级 0(紧急/置顶) / 1(当前交互) / 2(常规,默认) / 3(后台批处理)
    - estimated_duration_sec: 可选，初始预估耗时（秒），后续将由历史 EMA 自动优化
    - not_before_minutes: 可选，预约多少分钟后启动（错峰调度）
    - on_reschedule_cmd: 可选，L2 回调命令（当用户在甘特图改派/延后该任务时异步触发）
    """
    cid, stitle, pname = _enrich_provenance(cwd, conversation_id, session_title, project_name, session_label)
    eff_vram = 0.0 if (job_type != "gpu" and vram_gb == 8.0 and target == "auto") else vram_gb
    payload: dict[str, Any] = {
        "title": title,
        "command": command,
        "cwd": cwd,
        "target": target,
        "job_type": job_type,
        "vram_gb": eff_vram,
        "allow_shared": allow_shared,
        "priority": priority,
        "sync_dir": sync_dir,
        "session_label": session_label or stitle,
        "source_kind": "antigravity_session",
        "source_host": SOURCE_HOST,
        "conversation_id": cid,
        "session_title": stitle,
        "project_name": pname,
        "tier": tier,
        "migratable": migratable if migratable is not None else (job_type != "gpu" and eff_vram <= 0),
        "on_reschedule_cmd": on_reschedule_cmd,
    }
    if estimated_duration_sec >= 10:
        payload["estimated_duration_sec"] = int(estimated_duration_sec)
    if not_before_minutes > 0:
        payload["not_before"] = time.time() + float(not_before_minutes) * 60.0
    res = _api_request("POST", "/api/jobs", json_body=payload)
    if not res.get("ok"):
        return f"提交失败: {res.get('error', res)}"
    job = res["job"]
    return (
        f"已入队: `{job['id']}` | 流向: {job.get('direction', '')} | 会话: {job.get('session_title') or '(未标注)'} | "
        f"项目: {job.get('project_name') or '-'} | P{job.get('tier', 2)} | {job['title']}\n"
        f"可用 `cluster_job_logs(job_id='{job['id']}')` 查看进度，或在 Cluster Hub 面板反查管理。"
    )


@mcp.tool(name="cluster_list_jobs", title="列出集群队列任务")
def cluster_list_jobs(status: str = "all", limit: int = 30) -> str:
    """列出集群队列任务（含人类可读来源与派遣方向）。"""
    res = _api_request("GET", "/api/jobs", params={"status": status, "limit": limit})
    if not res.get("ok"):
        return f"查询失败: {res.get('error', res)}"
    jobs = res.get("jobs", [])
    if not jobs:
        return f"当前没有符合筛选条件（status={status}）的任务。"
    lines = [f"共 {len(jobs)} 个任务 (status={status}):"]
    for j in jobs:
        src = j.get("session_title") or j.get("project_name") or j.get("source_host")
        reason = f" | {j['block_reason']}" if j.get("block_reason") else ""
        code = f" | exit={j['exit_code']}" if j.get("exit_code") is not None else ""
        eta = f" | 预计 {_fmt_clock(j.get('projected_end_at'))} 完成" if j.get("projected_end_at") and j.get("status") in ("running", "queued", "blocked_external") else ""
        lines.append(
            f"- `{j['id']}` [{j['status']}] P{j.get('tier', 2)} ({j.get('direction', '')}) [{src}] {j['title']}{eta}{code}{reason}"
        )
    events = res.get("schedule_events") or []
    if events:
        lines.append("\n近期排期变更回执:")
        for ev in events[:5]:
            lines.append(f"  - rev#{ev.get('revision', 0)} ({_fmt_clock(ev.get('created_at'))}): {ev.get('summary', '')}")
    return "\n".join(lines)


@mcp.tool(name="cluster_job_logs", title="读取集群任务日志")
def cluster_job_logs(job_id: str, tail: int = 120) -> str:
    """读取指定集群任务的末尾日志。"""
    res = _api_request("GET", f"/api/jobs/{job_id}/logs", params={"tail": tail})
    if not res.get("ok"):
        return f"读取日志失败: {res.get('error', res)}"
    return f"=== {job_id} ({res.get('status')}) ===\n{res.get('logs') or '(暂无日志输出)'}"


@mcp.tool(name="cluster_cancel_job", title="取消集群任务")
def cluster_cancel_job(job_id: str) -> str:
    """取消排队中、阻塞中或正在运行的集群任务（安全终止进程组）。"""
    res = _api_request("POST", f"/api/jobs/{job_id}/action", json_body={"action": "cancel"})
    if not res.get("ok"):
        return f"取消失败: {res.get('error', res)}"
    job = res.get("job") or {}
    return f"已取消任务 `{job_id}`（当前状态: {job.get('status')}）。"


@mcp.tool(name="cluster_apply_scenario", title="切换集群工作场景")
def cluster_apply_scenario(scenario: str) -> str:
    """一键切换集群工作场景预设。

    - scenario: 'train_exclusive'（独占训练：暂停公有云拉取）| 'service'（线上服务：恢复公有云拉取）| 'night_drain'（夜间清队列：暂停公有云拉取并恢复所有暂停任务）
    """
    res = _api_request("POST", "/api/scenario", json_body={"scenario": scenario})
    if not res.get("ok"):
        return f"切换场景失败: {res.get('error', res)}"
    acts = "；".join(res.get("actions") or [])
    warns = res.get("warnings") or []
    tail = f"\n⚠️ 提示: {'; '.join(warns)}" if warns else ""
    return f"已切换至场景 `{res.get('scenario')}`：{acts}{tail}"


# ---- App-only tools (UI calls directly, hidden from model) ----


@mcp.tool(name="app_get_state", meta=APP_ONLY_META)
def app_get_state() -> types.CallToolResult:
    state = _api_request("GET", "/api/state")
    if isinstance(state, dict):
        state["currentSourceHost"] = SOURCE_HOST
    return _tool_result(json.dumps(state.get("summary", {})), state, is_error=state.get("ok") is False)


@mcp.tool(name="app_submit_job", meta=APP_ONLY_META)
def app_submit_job(
    title: str,
    command: str,
    cwd: str = "",
    target: str = "auto",
    job_type: str = "gpu",
    vram_gb: float = 8.0,
    allow_shared: bool = False,
    priority: int = 50,
    sync_dir: str = "",
    session_label: str = "",
    tier: int = 2,
) -> types.CallToolResult:
    cid, stitle, pname = _enrich_provenance(cwd, "", "", "", session_label)
    payload = {
        "title": title,
        "command": command,
        "cwd": cwd,
        "target": target,
        "job_type": job_type,
        "vram_gb": vram_gb,
        "allow_shared": allow_shared,
        "priority": priority,
        "sync_dir": sync_dir,
        "session_label": session_label or stitle,
        "source_kind": "antigravity_session",
        "source_host": SOURCE_HOST,
        "conversation_id": cid,
        "session_title": stitle,
        "project_name": pname,
        "tier": tier,
    }
    res = _api_request("POST", "/api/jobs", json_body=payload)
    return _tool_result(res.get("job", {}).get("id", "error"), res, is_error=not res.get("ok"))


@mcp.tool(name="app_control_job", meta=APP_ONLY_META)
def app_control_job(job_id: str, action: str) -> types.CallToolResult:
    res = _api_request("POST", f"/api/jobs/{job_id}/action", json_body={"action": action})
    return _tool_result(f"{job_id}:{action}", res, is_error=not res.get("ok"))


@mcp.tool(name="app_batch_reassign", meta=APP_ONLY_META)
def app_batch_reassign(job_ids: list[str], target: str) -> types.CallToolResult:
    res = _api_request("POST", "/api/jobs/batch_reassign", json_body={"job_ids": job_ids, "target": target})
    return _tool_result(f"reassign:{target}", res, is_error=not res.get("ok"))


@mcp.tool(name="app_control_worker", meta=APP_ONLY_META)
def app_control_worker(service_name: str, action: str) -> types.CallToolResult:
    res = _api_request("POST", "/api/workers/control", json_body={"worker_id": service_name, "action": action})
    return _tool_result(f"{service_name}:{action}", res, is_error=not res.get("ok"))


@mcp.tool(name="app_get_logs", meta=APP_ONLY_META)
def app_get_logs(job_id: str, tail: int = 200) -> types.CallToolResult:
    res = _api_request("GET", f"/api/jobs/{job_id}/logs", params={"tail": tail})
    return _tool_result(res.get("logs", ""), res, is_error=not res.get("ok"))


@mcp.tool(name="app_toggle_pause", meta=APP_ONLY_META)
def app_toggle_pause(node_id: str, paused: bool) -> types.CallToolResult:
    res = _api_request("POST", f"/api/nodes/{node_id}/pause", json_body={"paused": paused})
    return _tool_result(f"{node_id}:{paused}", res, is_error=not res.get("ok"))


@mcp.tool(name="app_refresh_nodes", meta=APP_ONLY_META)
def app_refresh_nodes() -> types.CallToolResult:
    res = _api_request("POST", "/api/refresh")
    return _tool_result("refreshed", res, is_error=not res.get("ok"))


@mcp.tool(name="app_refresh", meta=APP_ONLY_META)
def app_refresh() -> types.CallToolResult:
    _api_request("POST", "/api/refresh")
    state = _api_request("GET", "/api/state")
    if isinstance(state, dict):
        state["currentSourceHost"] = SOURCE_HOST
    return _tool_result(json.dumps(state.get("summary", {})), state, is_error=state.get("ok") is False)


@mcp.tool(name="app_apply_scenario", meta=APP_ONLY_META)
def app_apply_scenario(scenario: str) -> types.CallToolResult:
    res = _api_request("POST", "/api/scenario", json_body={"scenario": scenario})
    return _tool_result(f"scenario:{scenario}", res, is_error=not res.get("ok"))


@mcp.tool(name="app_apply_schedule_plan", meta=APP_ONLY_META)
def app_apply_schedule_plan(items: list[dict[str, Any]], source: str = "gantt") -> types.CallToolResult:
    res = _api_request("POST", "/api/schedule/plan", json_body={"items": items, "source": source})
    if isinstance(res, dict) and isinstance(res.get("state"), dict):
        res["state"]["currentSourceHost"] = SOURCE_HOST
    summary = f"rev#{res.get('revision', 0)} ({len(res.get('updated') or [])} updated)" if res.get("ok") else str(res.get("error", "error"))
    return _tool_result(summary, res, is_error=not res.get("ok"))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
