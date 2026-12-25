from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from cluster_hub.config import ClusterConfig, LocalNodeConfig, RemoteNodeConfig
from cluster_hub.daemon import create_app
from cluster_hub.db import ClusterDB


def _gpu_mac_config(local_id: str = "5080", mac_id: str = "mac") -> ClusterConfig:
    return ClusterConfig(
        local_node=LocalNodeConfig(id=local_id, label="GPU Node", role="compute"),
        remote_nodes=[
            RemoteNodeConfig(
                id=mac_id,
                label="Mac Node",
                role="compute",
                ssh_host="mac-fake",
                platform="macos",
            )
        ],
    )


def test_issue_001_non_migratable_gpu_job_cannot_reassign_to_mac(tmp_path: Path) -> None:
    """All three reassignment endpoints must reject moving a GPU / non-migratable job to mac."""
    db = ClusterDB(data_dir=tmp_path)
    app = create_app(db=db, api_token="qa-tok-0123456789abcdef0123", config=_gpu_mac_config())
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        rj = client.post(
            "/api/jobs",
            json={
                "title": "gpu-train",
                "command": "echo gpu",
                "job_type": "gpu",
                "vram_gb": 8.0,
                "migratable": False,
                "target": "5080",
            },
        )
        assert rj.status_code == 200
        jid = rj.json()["job"]["id"]

        r_plan = client.post(
            "/api/schedule/plan",
            json={"items": [{"job_id": jid, "target_assigned": "mac"}]},
        )
        assert r_plan.status_code == 400
        assert db.get_job(jid).target_assigned == "5080"

        r_act = client.post(f"/api/jobs/{jid}/action", json={"action": "reassign_mac"})
        assert r_act.status_code == 400
        assert db.get_job(jid).target_assigned == "5080"

        r_batch = client.post(
            "/api/jobs/batch_reassign",
            json={"job_ids": [jid], "target": "mac"},
        )
        assert r_batch.status_code == 400
        assert db.get_job(jid).target_assigned == "5080"


def test_issue_002_pause_endpoint_accepts_configured_node_ids(tmp_path: Path) -> None:
    """POST /api/nodes/{node_id}/pause must accept configured local & secondary compute node IDs."""
    cfg = _gpu_mac_config(local_id="primary-gpu", mac_id="mac-worker")
    db = ClusterDB(data_dir=tmp_path)
    app = create_app(db=db, api_token="qa-tok-0123456789abcdef0123", config=cfg)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        r_gpu = client.post("/api/nodes/primary-gpu/pause", json={"paused": True})
        assert r_gpu.status_code == 200
        assert r_gpu.json()["paused"] is True

        r_mac = client.post("/api/nodes/mac-worker/pause", json={"paused": True})
        assert r_mac.status_code == 200
        assert r_mac.json()["paused"] is True

        st = client.get("/api/state").json()
        paused_map = {n["id"]: n["paused"] for n in st["nodes"]}
        assert paused_map["primary-gpu"] is True
        assert paused_map["mac-worker"] is True


def test_issue_003_gpu_queue_guard_blocks_chained_heavy_commands() -> None:
    """Safe command prefixes must not bypass heavy GPU checks when chained with &&, ;, or |."""
    hook = Path(__file__).resolve().parents[1] / "hooks" / "gpu_queue_guard.py"
    for cmd in (
        "ls && python3 train_lora.py",
        "cat README.md; vllm serve my-model",
        "git status && python run.py --epochs 5",
        "nvidia-smi && accelerate launch train.py",
    ):
        payload = json.dumps({"tool_input": {"CommandLine": cmd}})
        proc = subprocess.run(
            [sys.executable, str(hook)],
            input=payload,
            text=True,
            capture_output=True,
            timeout=5,
            check=True,
        )
        assert proc.stderr == ""
        data = json.loads(proc.stdout.strip())
        assert data["decision"] == "deny", f"Expected deny for chained command: {cmd}"

    # Pure safe commands must still be allowed
    for safe_cmd in ("ls -la", "git status", "pytest -v", "nvidia-smi"):
        payload = json.dumps({"tool_input": {"CommandLine": safe_cmd}})
        proc = subprocess.run(
            [sys.executable, str(hook)],
            input=payload,
            text=True,
            capture_output=True,
            timeout=5,
            check=True,
        )
        assert json.loads(proc.stdout.strip())["decision"] == "allow"
