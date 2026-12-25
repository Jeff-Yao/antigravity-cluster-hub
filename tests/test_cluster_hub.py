from __future__ import annotations

import asyncio
import fcntl
import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cluster_hub.config import ClusterConfig, ExternalWorkerConfig, LocalNodeConfig, ProcessLabelRule
from cluster_hub.daemon import create_app
from cluster_hub.db import ClusterDB
from cluster_hub.estimator import compute_duration_signature, project_cluster_schedule
from cluster_hub.models import GpuProcess, NodeSnapshot, SchedulePlanItem, SubmitJobRequest
from cluster_hub.progress import parse_progress_from_log
from cluster_hub.scheduler import ClusterScheduler, acquire_shared_gpu_lock, compute_recommendations
from cluster_hub.session_resolver import (
    format_direction,
    infer_project_from_path,
    translate_gpu_process_label,
)
from cluster_hub.telemetry import (
    TelemetryCollector,
    parse_comfyui_queue,
    parse_df_k,
    parse_mac_cpu,
    parse_mac_vm_stat,
    parse_nvidia_smi_apps,
    parse_nvidia_smi_gpu,
    parse_ollama_ps,
    probe_flock_holder,
)


def _sample_config() -> ClusterConfig:
    return ClusterConfig(
        allowed_cidrs=["127.0.0.0/8", "::1/128", "192.168.10.0/24", "100.64.0.0/10"],
        local_node=LocalNodeConfig(id="5080", label="Primary GPU", role="compute", disk_mount="/", cpu_slots=2),
        host_labels={"5080": "5080", "mac": "Mac", "public_cloud": "公有云"},
        shared_gpu_lock_globs=["/tmp/mock_gpu_*.lock"],
        external_workers=[
            ExternalWorkerConfig(
                id="ext-cloud-a",
                service_name="cloud-a-worker.service",
                human_title="Cloud A Worker",
                source_kind="cloud_web",
                source_host="public_cloud",
                direction="公有云 → 5080",
                node_id="5080",
                can_control=True,
                match_keywords=["cloud_a", "Cloud A"],
            ),
            ExternalWorkerConfig(
                id="ext-cloud-b",
                service_name="cloud-b-worker.service",
                human_title="Cloud B Worker",
                source_kind="cloud_web",
                source_host="public_cloud",
                direction="公有云 → 5080",
                node_id="5080",
                can_control=True,
                match_keywords=["cloud_b", "Cloud B"],
            ),
        ],
        process_label_rules=[
            ProcessLabelRule(
                keywords=["cloud_a", "gpu_worker.py"],
                cwd_keywords=["demo-tryon"],
                label="☁️ Cloud A Worker",
                default_project="DemoTryOn",
                exclude_from_activity=True,
            ),
            ProcessLabelRule(
                keywords=["studio.worker.daemon"],
                cwd_keywords=["demo-dag"],
                label="☁️ Cloud B Worker",
                default_project="DemoDAG",
                exclude_from_activity=True,
            ),
            ProcessLabelRule(
                keywords=["browser-profile"],
                label="🎞️ Web Browser Render",
                default_project="WebRender",
                exclude_from_activity=False,
            ),
        ],
        enable_conversation_tags=False,
    )


class FakeTelemetry:
    def __init__(self, snap_5080: NodeSnapshot, snap_mac: NodeSnapshot) -> None:
        self.snaps = {"5080": snap_5080, "mac": snap_mac}
        self.lock_holder: dict[str, object] | None = None

    def get_snapshot(self, node_id: str) -> NodeSnapshot:
        return self.snaps[node_id].model_copy(deep=True)

    def get_gpu_lock_holder(self) -> dict[str, object] | None:
        return dict(self.lock_holder) if self.lock_holder else None


def test_parsers() -> None:
    gpu = parse_nvidia_smi_gpu("NVIDIA GeForce RTX 5080, 16303, 4200, 12103, 35, 58, 120.5")
    assert gpu["gpu_name"] == "NVIDIA GeForce RTX 5080"
    assert gpu["vram_total_mb"] == 16303
    assert gpu["vram_free_mb"] == 12103
    assert gpu["gpu_power_w"] == 120.5

    apps_out = "111, /usr/bin/python3, 4500\n222, /usr/bin/python3, 1200\n"
    procs, ext_mb = parse_nvidia_smi_apps(
        apps_out,
        managed_pgids={222: "job-abc"},
        cmdline_fn=lambda pid: "python3 comfyui main.py --port 8188" if pid == 111 else "python3 train.py",
        cwd_fn=lambda pid: "/home/demo/ComfyUI" if pid == 111 else "/home/demo/projects/Gaosi",
        managed_fn=lambda pid, m: m.get(pid),
        config=_sample_config(),
    )
    assert len(procs) == 2
    assert ext_mb == 4500
    assert "ComfyUI" in procs[0].human_label
    assert procs[1].managed is True

    vm_out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                     10000.\n"
        "Pages active:                                  200000.\n"
        "Pages inactive:                                200000.\n"
        "Pages speculative:                              10000.\n"
    )
    total, used, avail = parse_mac_vm_stat(vm_out, 16 * 1024**3)
    assert total == 16384
    assert avail == (220000 * 16384) // (1024 * 1024)
    assert used == total - avail

    assert parse_mac_cpu("CPU usage: 10.5% user, 14.5% sys, 75.0% idle") == 25.0

    df_out = (
        "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
        "tmpfs 16384 0 16384 0% /share\n"
        "/dev/mapper/cachedev1\n"
        "  10737418240 2147483648 8589934592 20% /share/CACHEDEV1_DATA\n"
        "overlay 10737418240 2147483648 8589934592 20% /share/CACHEDEV1_DATA/.qpkg/container-station/system-docker/overlay2/abc/merged\n"
        "cmfs 19913328 200 19913128 0% /share/external/.cm/1000/abc\n"
    )
    mount, t_gb, _, f_gb = parse_df_k(df_out, prefer_cached=True)
    assert mount == "/share/CACHEDEV1_DATA"
    assert t_gb == 10240.0
    assert f_gb == 8192.0

    mac_df = (
        "Filesystem 1024-blocks Used Available Capacity iused ifree %iused Mounted on\n"
        "/dev/disk3s1s1 1953280000 1048576000 804704000 57% 458735 4294508544 0% /\n"
    )
    m_mount, m_tot, _, _ = parse_df_k(mac_df)
    assert m_mount == "/"
    assert m_tot > 1800.0

    assert parse_ollama_ps("NAME ID SIZE PROCESSOR\nqwen2.5:7b abc 4.7 GB 100% GPU\n") == ["qwen2.5:7b"]
    assert parse_comfyui_queue('{"queue_running":[1],"queue_pending":[2,3]}') == (1, 2)


def test_session_resolver_and_semantic_labels() -> None:
    cfg = _sample_config()
    assert infer_project_from_path("/home/demo/projects/Demo-TryOn/main", cfg) == "Demo-TryOn"
    assert infer_project_from_path("/Users/demo/projects/AICAD-v2", cfg) == "AICAD-v2"
    assert infer_project_from_path("/home/demo/projects/gpu-compute/robotics/ASPIRE", cfg) == "ASPIRE"
    assert format_direction("antigravity_session", "mac", "5080", cfg) == "Mac 会话 → 5080"
    assert format_direction("antigravity_session", "5080", "mac", cfg) == "5080 会话 → Mac"
    assert format_direction("cloud_web", "public_cloud", "5080", cfg) == "公有云 → 5080"

    lbl, proj = translate_gpu_process_label("python3", "python3 worker/gpu_worker.py", "/home/demo/projects/demo-tryon/main", config=cfg)
    assert "Cloud A" in lbl and proj == "demo-tryon"
    lbl2, proj2 = translate_gpu_process_label("python3", "python3 -m studio.worker.daemon", "/home/demo/projects/demo-dag", config=cfg)
    assert "Cloud B" in lbl2 and proj2 == "demo-dag"

    long_chrome = (
        "chrome --type=gpu-process --gpu-preferences=YAAAAAAAAAcGAACDAAAAAAAAAAAAAAAGAAAA "
        "--shared-files --metrics-shmem-handle=4 --user-data-dir=/home/demo/.config/browser-profile"
    )
    apps_long = f"333, {long_chrome}, 85\n444, /opt/google/chrome/chrome --type=gpu-process --gpu-preferences=ZZZZ, 80\n"
    procs_long, ext_long = parse_nvidia_smi_apps(
        apps_long,
        managed_pgids={},
        cmdline_fn=lambda pid: "" if pid == 333 else "/opt/google/chrome/chrome --type=gpu-process --gpu-preferences=ZZZZ",
        cwd_fn=lambda pid: "",
        managed_fn=lambda pid, m: None,
        config=cfg,
    )
    assert ext_long == 165
    assert procs_long[0].human_label == "🎞️ Web Browser Render"
    assert procs_long[1].human_label == "🌐 Chrome 浏览器渲染"
    for p in procs_long:
        assert "--gpu-preferences" not in p.human_label
        assert len(p.human_label) < 32
        assert len(p.name) <= 40


def test_v1_to_v3_migration_and_list_order_consistency(tmp_path: Path) -> None:
    db_file = tmp_path / "cluster_hub.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY, title TEXT, command TEXT, cwd TEXT,
            target_requested TEXT, target_assigned TEXT, job_type TEXT,
            vram_gb REAL, allow_shared INTEGER, priority INTEGER,
            sync_dir TEXT, session_label TEXT, status TEXT, block_reason TEXT,
            pid INTEGER, remote_pid INTEGER, exit_code INTEGER, log_path TEXT,
            created_at REAL, started_at REAL, finished_at REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO jobs VALUES ('job-old','old-task','echo old','/home/demo/projects/Gaosi','5080','5080','gpu',4,0,50,'','s1','queued','',NULL,NULL,NULL,'',100.0,NULL,NULL)"
    )
    conn.commit()
    conn.close()

    db = ClusterDB(tmp_path)
    migrated = db.get_job("job-old")
    assert migrated is not None
    assert migrated.project_name == "Gaosi"
    assert migrated.tier == 2
    assert migrated.queue_order == 100.0

    # L-1 regression: list_jobs() pending order must match scheduler get_pending_jobs() (FIFO)
    p2_a = db.create_job(SubmitJobRequest(title="p2-first", command="echo a", tier=2, priority=50, job_type="gpu", vram_gb=4))
    time.sleep(0.005)
    p2_b = db.create_job(SubmitJobRequest(title="p2-second", command="echo b", tier=2, priority=50, job_type="gpu", vram_gb=4))
    p0 = db.create_job(SubmitJobRequest(title="p0", command="echo 0", tier=0, priority=10, job_type="gpu", vram_gb=4))

    sched_ids = [j.id for j in db.get_pending_jobs()]
    list_pending_ids = [j.id for j in db.list_jobs(status="queued")]
    assert sched_ids == list_pending_ids
    assert sched_ids[0] == p0.id
    assert sched_ids.index(p2_a.id) < sched_ids.index(p2_b.id)

    assert db.try_claim_job(p0.id, "5080") is True
    assert db.recover_stale_running() == 1
    assert db.get_job(p0.id).status == "failed"


def test_duration_ema_and_projection(tmp_path: Path) -> None:
    db = ClusterDB(tmp_path)
    sig = compute_duration_signature("MyProj", "gpu", "python3 /abs/path/train.py --epochs=10 20261225_120000")
    assert "train.py" in sig and "20261225" not in sig

    s1 = db.record_duration_sample(sig, "5080", 600.0)
    assert s1 and s1["ema_sec"] == 600.0 and s1["sample_count"] == 1
    s2 = db.record_duration_sample(sig, "5080", 1000.0)
    assert s2 and s2["sample_count"] == 2
    assert abs(s2["ema_sec"] - (0.65 * 600.0 + 0.35 * 1000.0)) < 0.2

    j1 = db.create_job(SubmitJobRequest(title="gpu-1", command="python3 /abs/path/train.py --epochs=10 20261226_090000", project_name="MyProj", target="5080", job_type="gpu", vram_gb=4))
    j2 = db.create_job(SubmitJobRequest(title="gpu-2", command="python3 /abs/path/train.py --epochs=10", project_name="MyProj", target="5080", job_type="gpu", vram_gb=4, estimated_duration_sec=1200))
    now = 10000.0
    projected = project_cluster_schedule(
        jobs=[j1, j2],
        nodes=[
            NodeSnapshot(id="5080", label="5080", role="compute", online=True),
            NodeSnapshot(id="mac", label="mac", role="compute", online=True),
        ],
        stats_map=db.get_all_duration_stats(),
        settings={"mac_max_concurrency": "2"},
        now=now,
    )
    by_id = {j.id: j for j in projected}
    assert by_id[j1.id].eta_confidence == "history_ema"
    assert by_id[j1.id].projected_duration_sec == 740
    assert by_id[j1.id].projected_start_at == now
    assert by_id[j2.id].eta_confidence == "user_override"
    assert by_id[j2.id].projected_start_at == now + 740
    assert by_id[j2.id].projected_end_at == now + 740 + 1200


@pytest.mark.asyncio
async def test_not_before_allows_backfill(tmp_path: Path) -> None:
    db = ClusterDB(tmp_path)
    delayed = db.create_job(
        SubmitJobRequest(
            title="delayed-cpu",
            command="echo later",
            target="mac",
            job_type="cpu",
            vram_gb=0,
            tier=0,
            not_before=time.time() + 3600,
        )
    )
    ready = db.create_job(
        SubmitJobRequest(
            title="ready-cpu",
            command="echo now",
            target="mac",
            job_type="cpu",
            vram_gb=0,
            tier=2,
        )
    )
    tel = FakeTelemetry(
        NodeSnapshot(id="5080", label="5080", role="compute", online=True, vram_total_mb=16303, vram_free_mb=15000),
        NodeSnapshot(id="mac", label="mac", role="compute", online=True, mem_available_mb=8000),
    )
    sched = ClusterScheduler(db, tel)  # type: ignore[arg-type]
    # Prevent actual SSH launch in unit test by stubbing _run_mac_job
    claimed_ids: list[str] = []

    async def fake_mac_run(job):
        claimed_ids.append(job.id)

    sched._run_mac_job = fake_mac_run  # type: ignore[method-assign]
    await sched.tick_once()
    await asyncio.sleep(0.05)

    assert "预约启动" in db.get_job(delayed.id).block_reason
    assert db.get_job(delayed.id).status == "queued"
    assert ready.id in claimed_ids


def test_schedule_plan_atomic_guards_and_hook(tmp_path: Path) -> None:
    marker = tmp_path / "hook_called.json"
    db = ClusterDB(tmp_path)
    gpu_job = db.create_job(SubmitJobRequest(title="gpu-locked", command="echo gpu", target="5080", job_type="gpu", vram_gb=8))
    cpu_job = db.create_job(
        SubmitJobRequest(
            title="cpu-move",
            command="echo cpu",
            target="5080",
            job_type="cpu",
            vram_gb=0,
            migratable=True,
            on_reschedule_cmd=f"printf '%s' \"$CLUSTER_HUB_EVENT_JSON\" > {marker}",
        )
    )

    app = create_app(db=db, api_token="secret-plan-token-1234567890", config=_sample_config())
    client = TestClient(app, client=("127.0.0.1", 55555))

    # Reject migrating non-migratable GPU job to Mac
    r_bad = client.post(
        "/api/schedule/plan",
        json={"items": [{"job_id": gpu_job.id, "target_assigned": "mac"}]},
    )
    assert r_bad.status_code == 400

    # Commit valid drag-and-drop move + duration adjustment + delay
    nb = time.time() + 1800
    r_ok = client.post(
        "/api/schedule/plan",
        json={
            "source": "gantt",
            "items": [
                {
                    "job_id": cpu_job.id,
                    "target_assigned": "mac",
                    "not_before": nb,
                    "estimated_duration_sec": 900,
                }
            ],
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ok"] is True
    assert body["revision"] == 1
    assert len(body["events"]) == 1
    updated_cpu = db.get_job(cpu_job.id)
    assert updated_cpu.target_assigned == "mac"
    assert updated_cpu.estimated_duration_sec == 900
    assert updated_cpu.not_before is not None

    # Verify L2 hook command actually ran with env JSON
    for _ in range(30):
        if marker.exists():
            break
        time.sleep(0.05)
    assert marker.exists()
    ev_data = json.loads(marker.read_text(encoding="utf-8"))
    assert ev_data["job_id"] == cpu_job.id
    assert ev_data["revision"] == 1

    # Verify running job rejects cross-node migration but allows duration update
    db.try_claim_job(gpu_job.id, "5080")
    r_run_bad = client.post(
        "/api/schedule/plan",
        json={"items": [{"job_id": gpu_job.id, "target_assigned": "mac"}]},
    )
    assert r_run_bad.status_code == 400
    r_run_ok = client.post(
        "/api/schedule/plan",
        json={"items": [{"job_id": gpu_job.id, "estimated_duration_sec": 2400}]},
    )
    assert r_run_ok.status_code == 200
    assert db.get_job(gpu_job.id).estimated_duration_sec == 2400


@pytest.mark.asyncio
async def test_shared_gpu_lock_cooperation(tmp_path: Path) -> None:
    lock_file = tmp_path / "mock_gpu_test.lock"
    fh = lock_file.open("w+", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fh.write(json.dumps({"pid": 12345, "task": "demo_gpu_task"}))
    fh.flush()

    holder = probe_flock_holder(lock_file)
    assert holder is not None
    assert holder["task"] == "demo_gpu_task"

    db = ClusterDB(tmp_path)
    job = db.create_job(SubmitJobRequest(title="gpu-wait", command="echo ok", target="5080", job_type="gpu", vram_gb=4))
    with acquire_shared_gpu_lock(job, lock_file) as ok:
        assert ok is False

    tel = FakeTelemetry(
        NodeSnapshot(id="5080", label="5080", role="compute", online=True, vram_total_mb=16303, vram_free_mb=15000),
        NodeSnapshot(id="mac", label="mac", role="compute", online=True, mem_available_mb=8000),
    )
    tel.lock_holder = holder
    sched = ClusterScheduler(db, tel)  # type: ignore[arg-type]
    await sched.tick_once()
    cur = db.get_job(job.id)
    assert cur.status == "blocked_external"
    assert "物理锁" in cur.block_reason

    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    fh.close()
    assert probe_flock_holder(lock_file) is None

    with acquire_shared_gpu_lock(job, lock_file) as ok:
        assert ok is True
        held = probe_flock_holder(lock_file)
        assert held is not None and held.get("source") == "cluster-hub"
    assert probe_flock_holder(lock_file) is None


@pytest.mark.asyncio
async def test_external_vram_guard_and_recommendations(tmp_path: Path) -> None:
    db = ClusterDB(tmp_path)
    job = db.create_job(SubmitJobRequest(title="gpu-train", command="echo gpu-done", target="auto", job_type="gpu", vram_gb=6.0))
    cpu_on_5080 = db.create_job(SubmitJobRequest(title="prep", command="echo prep", target="5080", job_type="cpu", vram_gb=0.0, migratable=True))

    busy_5080 = NodeSnapshot(
        id="5080", label="5080", role="compute", online=True,
        vram_total_mb=16303, vram_used_mb=6200, vram_free_mb=10103, external_vram_mb=4800,
        gpu_processes=[GpuProcess(pid=99999, name="python3", human_label="🎨 ComfyUI WebUI 出图服务", used_vram_mb=4800, managed=False)],
    )
    mac_idle = NodeSnapshot(id="mac", label="mac", role="compute", online=True, mem_available_mb=6000)

    recs = compute_recommendations([busy_5080, mac_idle], [job, cpu_on_5080], mac_max_concurrency=2)
    assert len(recs) == 1
    assert recs[0].action == "reassign_mac"
    assert cpu_on_5080.id in recs[0].job_ids

    tel = FakeTelemetry(busy_5080, mac_idle)
    sched = ClusterScheduler(db, tel)  # type: ignore[arg-type]
    await sched.tick_once()
    cur = db.get_job(job.id)
    assert cur.status == "blocked_external"
    assert "ComfyUI" in cur.block_reason


def test_lan_auth_middleware_and_worker_whitelist(tmp_path: Path) -> None:
    db = ClusterDB(tmp_path)
    app = create_app(db=db, api_token="secret-test-token-1234567890", config=_sample_config())

    lan_client = TestClient(app, client=("192.168.10.22", 55555))
    assert lan_client.get("/api/state").status_code == 403

    pub_client = TestClient(app, client=("8.8.8.8", 55555))
    assert pub_client.get("/api/state", headers={"Authorization": "Bearer secret-test-token-1234567890"}).status_code == 403

    r_ok = lan_client.get("/api/state", headers={"Authorization": "Bearer secret-test-token-1234567890"})
    assert r_ok.status_code == 200
    assert "external_activities" in r_ok.json()
    assert "recommendations" in r_ok.json()
    assert "schedule_events" in r_ok.json()
    assert r_ok.json()["version"] == "0.6.0"
    assert "scheduled_tasks" in r_ok.json()
    assert "scheduled_tasks" in r_ok.json()["summary"]

    r_bad = lan_client.post(
        "/api/workers/rustdesk.service/control",
        headers={"Authorization": "Bearer secret-test-token-1234567890"},
        json={"action": "pause"},
    )
    assert r_bad.status_code == 403

    r_sub = lan_client.post(
        "/api/jobs",
        headers={"Authorization": "Bearer secret-test-token-1234567890"},
        json={
            "title": "Mac dispatched build",
            "command": "echo hi",
            "target": "5080",
            "job_type": "build",
            "vram_gb": 0,
            "source_host": "mac",
            "conversation_id": "conv-mac-001",
            "session_title": "Demo 联调",
        },
    )
    assert r_sub.status_code == 200
    jid = r_sub.json()["job"]["id"]
    assert r_sub.json()["job"]["direction"] == "Mac 会话 → 5080"

    r_prom = lan_client.post(
        f"/api/jobs/{jid}/action",
        headers={"Authorization": "Bearer secret-test-token-1234567890"},
        json={"action": "promote_top"},
    )
    assert r_prom.status_code == 200
    assert r_prom.json()["job"]["tier"] == 0

    r_reas = lan_client.post(
        f"/api/jobs/{jid}/action",
        headers={"Authorization": "Bearer secret-test-token-1234567890"},
        json={"action": "reassign_mac"},
    )
    assert r_reas.status_code == 200
    assert r_reas.json()["job"]["target_assigned"] == "mac"
    assert r_reas.json()["job"]["direction"] == "Mac 会话 → Mac"


@pytest.mark.asyncio
async def test_mcp_server_registers_v4_tools() -> None:
    from cluster_hub.mcp_server import APP_URI, mcp

    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    for expected in (
        "open_cluster_hub",
        "cluster_status",
        "cluster_submit_job",
        "cluster_list_jobs",
        "cluster_job_logs",
        "cluster_cancel_job",
        "cluster_apply_scenario",
        "app_get_state",
        "app_submit_job",
        "app_control_job",
        "app_batch_reassign",
        "app_control_worker",
        "app_get_logs",
        "app_toggle_pause",
        "app_refresh_nodes",
        "app_apply_scenario",
        "app_apply_schedule_plan",
        "app_refresh",
    ):
        assert expected in names, f"missing MCP tool: {expected}"

    resources = await mcp.list_resources()
    assert any(str(r.uri) == APP_URI and r.mime_type == "text/html;profile=mcp-app" for r in resources)


def test_scenario_presets_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess as sp

    called_cmds: list[list[str]] = []

    def fake_run(cmd, _timeout=8.0):
        called_cmds.append(list(cmd))
        return 0, "", ""

    monkeypatch.setattr("cluster_hub.daemon._run_cmd_sync", fake_run)

    db = ClusterDB(tmp_path)
    paused_job = db.create_job(SubmitJobRequest(title="night-job", command="echo ok", job_type="cpu", vram_gb=0))
    db.update_job(paused_job.id, status="paused", block_reason="manual")

    app = create_app(db=db, api_token="secret-scenario-token-1234567890", config=_sample_config())
    client = TestClient(app, client=("127.0.0.1", 55555))

    r1 = client.post("/api/scenario", json={"scenario": "train_exclusive"})
    assert r1.status_code == 200
    assert db.get_settings()["active_scenario"] == "train_exclusive"
    assert all("rustdesk" not in " ".join(c).lower() for c in called_cmds)
    assert any("stop" in c and "cloud-a-worker.service" in c for c in called_cmds)
    assert any("stop" in c and "cloud-b-worker.service" in c for c in called_cmds)

    called_cmds.clear()
    r2 = client.post("/api/scenario", json={"scenario": "service"})
    assert r2.status_code == 200
    assert db.get_settings()["active_scenario"] == "service"
    assert any("start" in c and "cloud-a-worker.service" in c for c in called_cmds)

    called_cmds.clear()
    r3 = client.post("/api/scenario", json={"scenario": "night_drain"})
    assert r3.status_code == 200
    assert db.get_settings()["active_scenario"] == "night_drain"
    assert db.get_job(paused_job.id).status == "queued"


def test_progress_parser() -> None:
    tqdm_log = "loading...\n 20%|██        | 10/50 [00:10<00:40]\r 60%|██████    | 30/50 [00:30<00:20, 1.0it/s]"
    p1 = parse_progress_from_log(tqdm_log)
    assert p1 is not None and p1.percent == 60.0 and p1.label == "30/50" and p1.eta == "00:20" and p1.remaining_sec == 20 and p1.source == "tqdm"

    p2 = parse_progress_from_log("train log\nEpoch 12/50 loss=0.42", started_at=100.0, now=220.0)
    assert p2 is not None and p2.percent == 24.0 and p2.label == "Epoch 12/50" and p2.eta == "6m20s" and p2.remaining_sec == 380 and p2.source == "epoch"

    p3 = parse_progress_from_log("processing [405/416] images")
    assert p3 is not None and p3.label == "Step 405/416" and p3.source == "step" and p3.percent > 97.0

    # L-2 regression: pure percentage format now computes remaining_sec & ETA
    p4 = parse_progress_from_log("overall progress: 50%", started_at=100.0, now=200.0)
    assert p4 is not None and p4.percent == 50.0 and p4.source == "percent" and p4.remaining_sec == 100 and p4.eta == "1m40s"


def test_primary_history_and_zombie_detection() -> None:
    tc = TelemetryCollector(get_managed_pgids=lambda: {}, config=_sample_config())
    snap = NodeSnapshot(
        id="5080",
        label="5080",
        role="compute",
        online=True,
        vram_total_mb=16303,
        vram_used_mb=14000,
        gpu_util_percent=1.0,
        external_vram_mb=13500,
        gpu_processes=[
            GpuProcess(pid=101, name="worker", used_vram_mb=13500, managed=False, human_label="🎬 Demo Inference")
        ],
    )
    tc._record_primary_health(snap, now=1000.0)
    assert len(snap.history) == 1
    assert snap.zombie_warning == ""

    tc._record_primary_health(snap, now=1100.0)
    assert snap.zombie_warning == ""

    tc._record_primary_health(snap, now=1185.0)
    assert "疑似僵尸占卡" in snap.zombie_warning and "Demo Inference" in snap.zombie_warning

    snap_active = snap.model_copy(deep=True)
    snap_active.gpu_util_percent = 65.0
    tc._record_primary_health(snap_active, now=1200.0)
    assert snap_active.zombie_warning == ""
    assert tc._zombie_since is None

    mac_snap = NodeSnapshot(
        id="mac", label="Mac", role="compute", online=True,
        cpu_percent=37.5, mem_total_mb=16384, mem_used_mb=8192,
    )
    tc._record_node_history("mac", mac_snap, now=1200.0)
    assert mac_snap.history[0].cpu_pct == 37.5 and mac_snap.history[0].mem_pct == 50.0


def test_gpu_queue_guard_hook() -> None:
    import importlib.util

    hook_path = Path(__file__).resolve().parents[1] / "hooks" / "gpu_queue_guard.py"
    spec = importlib.util.spec_from_file_location("gpu_queue_guard", hook_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.evaluate_command("torchrun --nproc_per_node=1 train.py")["decision"] == "deny"
    assert mod.evaluate_command("python3 train.py --epochs 10")["decision"] == "deny"
    assert mod.evaluate_command("accelerate launch lora_finetune.py")["decision"] == "deny"
    assert mod.evaluate_command("CLUSTER_HUB_BYPASS=1 python3 train.py --epochs 10")["decision"] == "allow"
    assert mod.evaluate_command("nvidia-smi --query-gpu=name --format=csv")["decision"] == "allow"
    assert mod.evaluate_command("pytest -v")["decision"] == "allow"
    assert mod.evaluate_command("python3 -c 'print(123)'")["decision"] == "allow"


def test_repo_desensitization_no_private_strings() -> None:
    """Guardrail for open-source release: ensure zero private host/IP/user/business strings remain."""
    import base64

    repo = Path(__file__).resolve().parents[1]
    encoded_banned = [
        "MTkyLjE2OC4zLg==",
        "MTAwLjEwMi4=",
        "bWFjNC1qZWZm",
        "SmVmZi01MDgw",
        "SmVmZi1OQVM=",
        "eWpmMjc=",
        "VGVsYS1UcnlPbg==",
        "c2hlbHRlci13b3JrZXI=",
        "amlhbnpodS13b3JrZXI=",
        "L2hvbWUvamVmZg==",
    ]
    banned = [base64.b64decode(x).decode("utf-8") for x in encoded_banned]
    hits: list[str] = []
    for sub in ("src", "ui/src", "hooks", "rules", "skills"):
        base = repo / sub
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for word in banned:
                if word in txt:
                    hits.append(f"{f.relative_to(repo)}: contains '{word}'")
    for doc in ("README.md", "cluster.toml.example", "plugin.json", "pyproject.toml"):
        p = repo / doc
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for word in banned:
                if word in txt:
                    hits.append(f"{doc}: contains '{word}'")
    assert hits == [], "Private strings leaked:\n" + "\n".join(hits)


def test_parse_crontab_and_next_run() -> None:
    from datetime import datetime
    from cluster_hub.schedules import next_cron_run, parse_crontab

    base = datetime(2026, 6, 15, 10, 15, 0).timestamp()  # Monday
    nxt_6h = next_cron_run("23 */6 * * *", base)
    assert nxt_6h is not None
    dt_6h = datetime.fromtimestamp(nxt_6h)
    assert (dt_6h.hour, dt_6h.minute) == (12, 23)

    nxt_mon = next_cron_run("0 3 * * 1", base)
    assert nxt_mon is not None
    dt_mon = datetime.fromtimestamp(nxt_mon)
    assert dt_mon.weekday() == 0 and (dt_mon.hour, dt_mon.minute) == (3, 0)
    assert dt_mon.date() > datetime.fromtimestamp(base).date()

    nxt_daily = next_cron_run("@daily", base)
    assert nxt_daily is not None
    dt_daily = datetime.fromtimestamp(nxt_daily)
    assert (dt_daily.day, dt_daily.hour, dt_daily.minute) == (16, 0, 0)

    sample = "\n".join(
        [
            "# comment line",
            "PATH=/usr/bin:/bin",
            "",
            "23 */6 * * * /opt/demo/scripts/auto-update.sh >> /tmp/demo.log 2>&1",
            "0 3 * * 1 /usr/bin/python3 /opt/demo/weekly_audit.py >> /tmp/audit.log 2>&1",
            "@daily /opt/demo/backup_task.sh",
        ]
    )
    tasks = parse_crontab(sample, node_id="node-a", now=base)
    assert len(tasks) == 3
    assert [t.title for t in tasks] == ["auto-update.sh", "weekly_audit.py", "backup_task.sh"]
    assert all(t.source == "crontab" and t.node_id == "node-a" and t.next_run_at is not None for t in tasks)


def test_parse_systemd_timers_json() -> None:
    import json
    from cluster_hub.schedules import parse_systemd_timers_json

    raw = json.dumps(
        [
            {
                "next": 1798165807454078,
                "last": 1798165207434113,
                "unit": "demo-sync.timer",
                "activates": "demo-sync.service",
            },
            {
                "next": None,
                "last": 0,
                "unit": "demo-disabled.timer",
                "activates": "demo-disabled.service",
            },
        ]
    )
    tasks = parse_systemd_timers_json(raw, node_id="node-a")
    assert len(tasks) == 2
    assert tasks[0].title == "demo-sync"
    assert tasks[0].source == "systemd_timer"
    assert abs((tasks[0].next_run_at or 0) - 1798165807.454078) < 0.001
    assert abs((tasks[0].last_run_at or 0) - 1798165207.434113) < 0.001
    assert tasks[0].active is True
    assert tasks[1].title == "demo-disabled"
    assert tasks[1].next_run_at is None
    assert tasks[1].active is False


def test_api_state_includes_scheduled_tasks(tmp_path: Path) -> None:
    from cluster_hub.models import ScheduledTask

    db = ClusterDB(tmp_path)
    app = create_app(db=db, api_token="secret-sched-token-1234567890", config=_sample_config())
    app.state.telemetry._scheduled_tasks = [
        ScheduledTask(
            id="timer-5080-demo-job",
            source="systemd_timer",
            node_id="5080",
            title="demo-job",
            schedule_expr="demo-job.service",
            next_run_at=1800000000.0,
            unit_or_command="demo-job.timer",
        )
    ]
    client = TestClient(app, client=("127.0.0.1", 55555))
    r = client.get("/api/state")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "0.6.0"
    assert body["summary"]["scheduled_tasks"] == 1
    assert body["scheduled_tasks"][0]["title"] == "demo-job"
    assert body["scheduled_tasks"][0]["source"] == "systemd_timer"


def test_parse_linux_lsblk_disks() -> None:
    import json
    from types import SimpleNamespace
    from cluster_hub.telemetry import parse_linux_lsblk_disks

    raw = json.dumps(
        {
            "blockdevices": [
                {
                    "name": "loop0",
                    "type": "loop",
                    "size": 1024,
                    "fstype": "squashfs",
                    "mountpoint": "/snap/demo/1",
                    "model": None,
                    "tran": None,
                    "rota": False,
                },
                {
                    "name": "nvme1n1",
                    "type": "disk",
                    "size": 1000 * 1024**3,
                    "fstype": None,
                    "mountpoint": None,
                    "model": "NVMe-Sys",
                    "tran": "nvme",
                    "rota": False,
                    "children": [
                        {
                            "name": "nvme1n1p1",
                            "type": "part",
                            "size": 1024**3,
                            "fstype": "vfat",
                            "mountpoint": "/boot/efi",
                        },
                        {
                            "name": "nvme1n1p2",
                            "type": "part",
                            "size": 950 * 1024**3,
                            "fstype": "ext4",
                            "mountpoint": "/",
                        },
                    ],
                },
                {
                    "name": "nvme0n1",
                    "type": "disk",
                    "size": 2000 * 1024**3,
                    "fstype": None,
                    "mountpoint": None,
                    "model": "NVMe-Data",
                    "tran": "nvme",
                    "rota": False,
                    "children": [
                        {
                            "name": "nvme0n1p1",
                            "type": "part",
                            "size": 1900 * 1024**3,
                            "fstype": "ext4",
                            "mountpoint": "/data",
                        }
                    ],
                },
                {
                    "name": "sda",
                    "type": "disk",
                    "size": 2800 * 1024**3,
                    "fstype": None,
                    "mountpoint": None,
                    "model": "USB-HDD",
                    "tran": "usb",
                    "rota": True,
                    "children": [
                        {
                            "name": "sda2",
                            "type": "part",
                            "size": 2800 * 1024**3,
                            "fstype": "ntfs",
                            "mountpoint": "/media/demo/backup",
                        }
                    ],
                },
            ]
        }
    )

    usage_map = {
        "/": SimpleNamespace(total=937 * 1024**3, used=543 * 1024**3, free=394 * 1024**3),
        "/data": SimpleNamespace(total=1900 * 1024**3, used=900 * 1024**3, free=1000 * 1024**3),
        "/media/demo/backup": SimpleNamespace(total=2800 * 1024**3, used=400 * 1024**3, free=2400 * 1024**3),
    }
    disks = parse_linux_lsblk_disks(raw, usage_fn=lambda mp: usage_map[mp])
    assert len(disks) == 3
    assert [(d.mount, d.kind, d.is_system) for d in disks] == [
        ("/", "internal_ssd", True),
        ("/data", "internal_ssd", False),
        ("/media/demo/backup", "external_hdd", False),
    ]
    assert disks[0].label == "系统盘 (/)"
    assert disks[2].label == "backup"


def test_parse_macos_disks() -> None:
    from cluster_hub.telemetry import parse_macos_disks

    df_out = "\n".join(
        [
            "Filesystem     1024-blocks       Used Available Capacity  iused      ifree %iused  Mounted on",
            "/dev/disk5s2s1  1953276972   16114204 798065692     2%   458735 4286980105    0%   /",
            "/dev/disk5s1    1953276972 1112207700 798065692    59% 15670665 7980656920    0%   /System/Volumes/Data",
            "/dev/disk3s1     239362496   10718172 106738640    10%   409781 1067386400    0%   /Volumes/Macintosh HD",
        ]
    )
    diskutil_out = "\n".join(
        [
            "MP=/",
            "   Volume Name:               OS-Disk",
            "   Protocol:                  USB",
            "   Solid State:               Yes",
            "MP=/Volumes/Macintosh HD",
            "   Volume Name:               Macintosh HD",
            "   Protocol:                  Apple Fabric",
            "   Solid State:               Yes",
        ]
    )
    disks = parse_macos_disks(df_out, diskutil_out)
    assert len(disks) == 2
    assert disks[0].mount == "/" and disks[0].kind == "external_ssd" and disks[0].is_system is True
    assert disks[0].label == "OS-Disk (/)"
    assert abs(disks[0].used_gb - (disks[0].total_gb - disks[0].free_gb)) <= 0.1
    assert disks[1].mount == "/Volumes/Macintosh HD" and disks[1].kind == "internal_ssd"
    assert disks[1].label == "Macintosh HD"


def test_parse_nvidia_smi_pmon_and_active_gpu_activity() -> None:
    from cluster_hub.config import ProcessLabelRule
    from cluster_hub.telemetry import parse_nvidia_smi_pmon

    pmon_out = "\n".join(
        [
            "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command",
            "# Idx           #    C/G      %      %      %      %      %      %    name",
            "    0       2389     C      -      -      -      -      -      -    python",
            "    0     409598     C     98     20      -      -      -      -    infer",
        ]
    )
    sm_map = parse_nvidia_smi_pmon(pmon_out)
    assert sm_map == {2389: 0, 409598: 98}

    cfg = _sample_config()
    cfg.process_label_rules.append(
        ProcessLabelRule(
            keywords=["demo-infer"],
            label="🎬 Demo Inference",
            default_project="DemoInf",
            exclude_from_activity=True,
        )
    )
    tc = TelemetryCollector(get_managed_pgids=lambda: {}, config=cfg)
    procs = [
        GpuProcess(
            pid=409598,
            name="infer",
            used_vram_mb=13500,
            sm_util_percent=98,
            managed=False,
            human_label="🎬 Demo Inference",
            project_name="DemoInf",
        )
    ]
    acts, _holder = tc._collect_external_activities_sync(procs)
    active_proc = [a for a in acts if a.id == "ext-proc-409598"]
    assert len(active_proc) == 1
    assert active_proc[0].status == "active"
    assert active_proc[0].vram_mb == 13500
    assert "SM 98%" in active_proc[0].detail


def test_parse_remote_macos_workers_and_ollama_dedup() -> None:
    from cluster_hub.config import ExternalWorkerConfig
    from cluster_hub.telemetry import _has_ollama_worker, parse_remote_macos_workers

    workers = [
        ExternalWorkerConfig(
            id="ext-mac-cloud-bot",
            service_name="com.example.cloudbot",
            service_manager="launchd",
            launchd_plist="~/Library/LaunchAgents/com.example.cloudbot.plist",
            human_title="Example Mac Cloud Bot",
            source_kind="cloud_web",
            source_host="public_cloud",
            node_id="mac",
            can_control=True,
            process_pattern="cloudbot-runner",
            cpu_active_threshold=15.0,
        ),
        ExternalWorkerConfig(
            id="ext-mac-doc-engine",
            service_name="docreader",
            docker_container="example-docreader",
            service_manager="docker",
            human_title="Example Doc Engine",
            source_kind="mac_service",
            source_host="mac",
            node_id="mac",
            can_control=True,
        ),
        ExternalWorkerConfig(
            id="ext-mac-ollama",
            service_manager="process",
            process_pattern="ollama serve",
            match_keywords=["ollama"],
            human_title="Ollama Local",
            source_kind="mac_service",
            source_host="mac",
            node_id="mac",
            can_control=False,
        ),
    ]
    assert _has_ollama_worker(workers) is True
    sections = {
        "LAUNCHCTL": ["L|com.example.cloudbot|active"],
        "DOCKER": ["/example-docreader|running"],
        "PS": [
            "1234 22.5 204800 /usr/local/bin/cloudbot-runner --poll",
            "5678 99.0 102400 bash -lc cd ~/cluster-hub-jobs/job1 && cloudbot-runner",
            "9999 0.5 65536 /opt/homebrew/bin/ollama serve",
        ],
        "HTTP": ["ext-mac-cloud-bot|200"],
        "LOGS": ["ext-mac-cloud-bot|polling ok"],
    }
    acts = parse_remote_macos_workers(
        workers=workers,
        sections=sections,
        ollama_models=["qwen3:8b"],
        host_label_fn=lambda k: {"public_cloud": "公有云", "mac": "Mac"}.get(k, k),
        node_id="mac",
        now=1700000000.0,
    )
    by_id = {a.id: a for a in acts}
    # Managed cluster-hub-jobs process must be excluded from cloudbot CPU aggregation
    assert by_id["ext-mac-cloud-bot"].status == "active"
    assert by_id["ext-mac-cloud-bot"].cpu_percent == 22.5
    assert by_id["ext-mac-cloud-bot"].mem_mb == 200
    assert by_id["ext-mac-cloud-bot"].can_control is True
    assert by_id["ext-mac-doc-engine"].status == "idle"
    assert by_id["ext-mac-doc-engine"].can_control is True
    assert by_id["ext-mac-ollama"].status == "active"
    assert "qwen3:8b" in by_id["ext-mac-ollama"].detail
    assert by_id["ext-mac-ollama"].can_control is False


def test_external_heartbeat_ttl_merge_and_authority(tmp_path: Path) -> None:
    from cluster_hub.config import ExternalWorkerConfig, RemoteNodeConfig
    from cluster_hub.models import ExternalActivity, ExternalHeartbeatRequest

    cfg = _sample_config()
    cfg.remote_nodes.append(
        RemoteNodeConfig(id="mac-worker", label="Mac Worker", role="compute", ssh_host="mac-worker", platform="macos")
    )
    cfg.external_workers.append(
        ExternalWorkerConfig(
            id="ext-mac-bot",
            service_name="com.example.bot",
            service_manager="launchd",
            launchd_plist="~/Library/LaunchAgents/com.example.bot.plist",
            human_title="Configured Bot",
            source_kind="cloud_web",
            source_host="public_cloud",
            node_id="mac-worker",
            can_control=True,
            reserves_slot=True,
        )
    )
    db = ClusterDB(data_dir=tmp_path)
    app = create_app(db=db, api_token="tok-hb-test-1234567890", config=cfg)
    tc: TelemetryCollector = app.state.telemetry
    tc._activities_by_node["mac-worker"] = [
        ExternalActivity(
            id="ext-mac-bot",
            source_kind="cloud_web",
            source_host="public_cloud",
            direction="公有云 → Mac",
            human_title="Configured Bot",
            node_id="mac-worker",
            status="idle",
            can_control=True,
            service_name="com.example.bot",
            reserves_slot=True,
            source_origin="probe",
        )
    ]

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        r1 = client.post(
            "/api/external/heartbeat",
            json={
                "id": "ext-mac-bot",
                "node_id": "5080",  # attempt to spoof node_id
                "human_title": "Configured Bot",
                "status": "active",
                "active_task": "render-clip-42",
                "progress_percent": 60,
                "eta_sec": 300,
                "ttl_sec": 60,
                "reserves_slot": False,  # attempt to downgrade authoritative reserves_slot
            },
        )
        assert r1.status_code == 200
        merged = [a for a in tc.get_external_activities() if a.id == "ext-mac-bot"][0]
        assert merged.status == "active"
        assert merged.active_task == "render-clip-42"
        assert merged.progress_percent == 60
        assert merged.source_origin == "heartbeat"
        assert merged.node_id == "mac-worker"
        assert merged.can_control is True
        assert merged.reserves_slot is True

        # Unknown dynamic heartbeat is forced read-only and reserves_slot=False
        r2 = client.post(
            "/api/external/heartbeat",
            json={
                "id": "dyn-cloud-job-1",
                "node_id": "mac",
                "human_title": "Dynamic Cloud Job",
                "status": "active",
                "reserves_slot": True,
                "ttl_sec": 60,
            },
        )
        assert r2.status_code == 200
        dyn = [a for a in tc.get_external_activities() if a.id == "dyn-cloud-job-1"][0]
        assert dyn.can_control is False
        assert dyn.reserves_slot is False
        assert dyn.node_id == "mac-worker"

        # Delete removes dynamic entry
        r_del = client.delete("/api/external/heartbeat/dyn-cloud-job-1")
        assert r_del.status_code == 200 and r_del.json()["removed"] is True
        assert all(a.id != "dyn-cloud-job-1" for a in tc.get_external_activities())

        # Monotonic TTL expiry removes expired heartbeat and falls back cleanly to probe bucket
        with tc._lock:
            tc._activities_by_node["mac-worker"] = [
                ExternalActivity(
                    id="ext-mac-bot",
                    source_kind="cloud_web",
                    source_host="public_cloud",
                    direction="公有云 → Mac",
                    human_title="Configured Bot",
                    node_id="mac-worker",
                    status="idle",
                    can_control=True,
                    service_name="com.example.bot",
                    reserves_slot=True,
                    source_origin="probe",
                )
            ]
            act, _exp = tc._heartbeats["ext-mac-bot"]
            tc._heartbeats["ext-mac-bot"] = (act, time.monotonic() - 1.0)
        fallback = [a for a in tc.get_external_activities() if a.id == "ext-mac-bot"][0]
        assert fallback.source_origin == "probe"
        assert fallback.status == "idle"


@pytest.mark.asyncio
async def test_mac_external_slot_guard_estimator_and_auto_fallback(tmp_path: Path) -> None:
    from cluster_hub.estimator import project_cluster_schedule
    from cluster_hub.models import ExternalActivity

    db = ClusterDB(data_dir=tmp_path)
    db.set_setting("mac_max_concurrency", "2")
    mac_node = NodeSnapshot(id="mac", label="Mac", role="compute", online=True, mem_available_mb=8192)
    prim_node = NodeSnapshot(id="5080", label="GPU", role="compute", online=True, vram_free_mb=14000)

    ext_acts = [
        ExternalActivity(
            id="ext-mac-a",
            source_kind="cloud_web",
            source_host="public_cloud",
            direction="公有云 → Mac",
            human_title="Cloud Job A",
            node_id="mac",
            status="active",
            reserves_slot=True,
            eta_sec=900,
            updated_at=1000.0,
        ),
        ExternalActivity(
            id="ext-mac-b",
            source_kind="cloud_web",
            source_host="public_cloud",
            direction="公有云 → Mac",
            human_title="Cloud Job B",
            node_id="mac",
            status="queued",
            reserves_slot=True,
            eta_sec=600,
            updated_at=1000.0,
        ),
    ]

    class SlotTelemetry:
        def get_snapshot(self, node_id: str) -> NodeSnapshot:
            return mac_node if node_id == "mac" else prim_node

        def get_external_activities(self) -> list[ExternalActivity]:
            return ext_acts

        def get_active_external_slots(self, node_id: str) -> tuple[int, list[str]]:
            if node_id == "mac":
                return 2, ["Cloud Job A", "Cloud Job B"]
            return 0, []

        def get_gpu_lock_holder(self):
            return None

    sched = ClusterScheduler(db, SlotTelemetry())  # type: ignore[arg-type]
    j_mac = db.create_job(SubmitJobRequest(title="Pinned Mac", command="echo hi", target="mac", job_type="cpu", vram_gb=0))
    j_auto = db.create_job(SubmitJobRequest(title="Auto CPU", command="echo auto", target="auto", job_type="cpu", vram_gb=0))

    assert sched._choose_target(j_auto, mac_node) == "5080"
    can_run, next_status, reason = sched._check_mac_guard(mac_node, running_mac_count=0)
    assert can_run is False
    assert next_status == "blocked_external"
    assert "占 2/2 槽位" in reason

    # Recommendations must not suggest offloading to Mac when external slots fill capacity
    recs = compute_recommendations([prim_node, mac_node], [j_auto], mac_max_concurrency=2, external_activities=ext_acts)
    assert recs == []

    # Estimator must push pinned Mac job start time to the earliest external slot release (1000 + 600 = 1600)
    project_cluster_schedule(
        jobs=[j_mac],
        nodes=[prim_node, mac_node],
        stats_map={},
        settings={"mac_max_concurrency": "2"},
        primary_node_id="5080",
        secondary_node_id="mac",
        now=1000.0,
        external_activities=ext_acts,
    )
    assert j_mac.projected_start_at == pytest.approx(1600.0)


def test_worker_control_whitelist_id_routing_and_rustdesk_guard(tmp_path: Path) -> None:
    from cluster_hub.config import ExternalWorkerConfig, RemoteNodeConfig

    cfg = _sample_config()
    cfg.remote_nodes.append(
        RemoteNodeConfig(id="mac-worker", label="Mac Worker", role="compute", ssh_host="mac-worker", platform="macos")
    )
    cfg.external_workers.extend(
        [
            ExternalWorkerConfig(
                id="ext-rd-fake",
                service_name="com.safe.alias",
                docker_container="rustdesk-relay",
                service_manager="docker",
                human_title="Protected Lifeline",
                node_id="mac-worker",
                can_control=True,
            ),
            ExternalWorkerConfig(
                id="ext-proc-only",
                service_name="ollama",
                service_manager="process",
                process_pattern="ollama serve",
                human_title="Process Only",
                node_id="mac-worker",
                can_control=True,
            ),
            ExternalWorkerConfig(
                id="ext-self-daemon",
                service_name="cluster-hub-daemon.service",
                service_manager="systemd_user",
                human_title="Self Daemon",
                node_id=cfg.local_node.id,
                can_control=True,
            ),
        ]
    )
    assert cfg.find_controllable_worker("ext-rd-fake") is None
    assert cfg.find_controllable_worker("ext-proc-only") is None
    assert cfg.find_controllable_worker("ext-self-daemon") is None

    db = ClusterDB(data_dir=tmp_path)
    app = create_app(db=db, api_token="tok-ctrl-1234567890", config=cfg)
    with TestClient(app, client=("127.0.0.1", 50001)) as client:
        for wid in ("ext-rd-fake", "ext-proc-only", "ext-self-daemon", "nonexistent"):
            r = client.post("/api/workers/control", json={"worker_id": wid, "action": "pause"})
            assert r.status_code == 403
            assert "whitelist or protected" in r.json().get("detail", "")


def test_telemetry_bucketed_lock_no_lost_update() -> None:
    import threading
    from cluster_hub.models import ExternalActivity, ExternalHeartbeatRequest

    cfg = _sample_config()
    tc = TelemetryCollector(get_managed_pgids=lambda: {}, config=cfg)
    errors: list[Exception] = []

    def writer_node(nid: str) -> None:
        try:
            for i in range(100):
                with tc._lock:
                    tc._activities_by_node[nid] = [
                        ExternalActivity(
                            id=f"{nid}-act",
                            source_kind="local_webui",
                            source_host="5080",
                            direction="test",
                            human_title=f"{nid}-{i}",
                            node_id=nid,
                            status="idle",
                        )
                    ]
        except Exception as exc:
            errors.append(exc)

    def writer_hb() -> None:
        try:
            for i in range(100):
                tc.upsert_heartbeat(
                    ExternalHeartbeatRequest(
                        id="hb-concurrent",
                        node_id="mac",
                        human_title=f"HB-{i}",
                        status="active",
                    )
                )
        except Exception as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(100):
                _ = tc.get_external_activities()
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=writer_node, args=(cfg.local_node.id,)),
        threading.Thread(target=writer_node, args=("mac-worker",)),
        threading.Thread(target=writer_hb),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    ids = {a.id for a in tc.get_external_activities()}
    assert {f"{cfg.local_node.id}-act", "mac-worker-act", "hb-concurrent"}.issubset(ids)


def test_parse_worker_queue_response_variants() -> None:
    from cluster_hub.telemetry import parse_worker_queue_response

    # ComfyUI /queue
    assert parse_worker_queue_response('{"queue_running":[1,2],"queue_pending":[3]}') == (2, 1, "")
    # Endpoint /health (`jobs_in_progress` / `jobs_queued`)
    assert parse_worker_queue_response('{"ok":true,"jobs_in_progress":1,"jobs_queued":2}') == (1, 2, "")
    # Studio /api/queue with active dict
    assert parse_worker_queue_response(
        '{"active":{"title":"Render Video Shot"},"pending_count":3,"system_busy":false}'
    ) == (1, 3, "Render Video Shot")
    # Studio /api/queue with system_busy fallback
    assert parse_worker_queue_response(
        '{"active":null,"pending":[{},{}],"system_busy":true,"system_title":"Loading Model"}'
    ) == (1, 2, "Loading Model")
    # Invalid / empty JSON / unrelated dict
    assert parse_worker_queue_response("not-json") == (0, 0, "")
    assert parse_worker_queue_response("[]") == (0, 0, "")
    assert parse_worker_queue_response('{"ok":true}') == (0, 0, "")


def test_local_worker_active_via_queue_urls_and_blackwell_gpu_util_fallback(monkeypatch) -> None:
    from cluster_hub.config import ExternalWorkerConfig
    from cluster_hub.telemetry import httpx

    cfg = _sample_config()
    cfg.external_workers.extend(
        [
            ExternalWorkerConfig(
                id="ext-demo-studio",
                service_name="demo-studio.service",
                human_title="Demo Studio",
                source_kind="local_webui",
                source_host=cfg.local_node.id,
                node_id=cfg.local_node.id,
                match_keywords=["DemoStudio"],
                queue_urls=[
                    "http://127.0.0.1:19991/api/queue",
                    "http://127.0.0.1:19992/health",
                ],
                idle_hint="Idle",
                stopped_hint="Stopped",
            ),
            ExternalWorkerConfig(
                id="ext-demo-blackwell",
                service_name="demo-blackwell.service",
                human_title="Demo Blackwell",
                source_kind="local_webui",
                source_host=cfg.local_node.id,
                node_id=cfg.local_node.id,
                match_keywords=["DemoBW"],
                idle_hint="Idle",
                stopped_hint="Stopped",
            ),
        ]
    )

    class _FakeResp:
        def __init__(self, status_code: int, text: str) -> None:
            self.status_code = status_code
            self.text = text

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            if url.endswith("/api/queue"):
                return _FakeResp(200, '{"active":null,"pending_count":0,"system_busy":false}')
            if url.endswith("/health"):
                return _FakeResp(200, '{"ok":true,"jobs_in_progress":1,"jobs_queued":2}')
            raise httpx.ConnectError("unexpected url")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    tc = TelemetryCollector(get_managed_pgids=lambda: {}, config=cfg)
    procs = [
        GpuProcess(
            pid=91001,
            name="studio",
            used_vram_mb=4096,
            sm_util_percent=None,
            managed=False,
            human_label="DemoStudio",
            project_name="DemoStudio",
        ),
        GpuProcess(
            pid=91002,
            name="bw-infer",
            used_vram_mb=8192,
            sm_util_percent=None,
            managed=False,
            human_label="DemoBW",
            project_name="DemoBW",
        ),
    ]

    # (a) queue_urls reports jobs_in_progress=1 even when gpu_util is 1%
    acts_low, _ = tc._collect_external_activities_sync(procs, gpu_util=1.0)
    by_id_low = {a.id: a for a in acts_low}
    assert by_id_low["ext-demo-studio"].status == "active"
    assert by_id_low["ext-demo-studio"].queue_running == 1
    assert by_id_low["ext-demo-studio"].queue_pending == 2
    assert "运行 1 · 排队 2" in by_id_low["ext-demo-studio"].detail
    assert "ext-proc-91001" not in by_id_low
    assert by_id_low["ext-demo-blackwell"].status == "stopped"

    # (b) no queue_urls, high VRAM + gpu_util=85% triggers Blackwell fallback
    acts_hi, _ = tc._collect_external_activities_sync(procs, gpu_util=85.0)
    by_id_hi = {a.id: a for a in acts_hi}
    assert by_id_hi["ext-demo-blackwell"].status == "active"
    assert "GPU 85%" in by_id_hi["ext-demo-blackwell"].detail
    assert "ext-proc-91002" not in by_id_hi
