#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PreToolUse guard reminding agent sessions to queue heavy GPU jobs via Cluster Hub."""

from __future__ import annotations

import json
import re
import sys
from typing import Any

_SAFE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"nvidia-smi\b|"
    r"pytest\b|"
    r"env\s+[^\n]*\bpytest\b|"
    r"git\s+|"
    r"ls\b|"
    r"cat\s+|"
    r"head\s+|"
    r"tail\s+|"
    r"rg\s+|"
    r"grep\s+|"
    r"find\s+|"
    r"systemctl\s+|"
    r"curl\s+|"
    r"ps\s+|"
    r"df\b|"
    r"free\b|"
    r"python3?\s+-c\b|"
    r"python3?\s+-m\s+pytest\b"
    r")"
)

_HEAVY_GPU_PATTERNS = (
    re.compile(r"\btorchrun\b"),
    re.compile(r"\baccelerate\s+launch\b"),
    re.compile(r"\bdeepspeed\b"),
    re.compile(r"\bisaaclab\.sh\b"),
    re.compile(r"\bvllm\s+serve\b"),
    re.compile(
        r"\b(?:python3?|uv\s+run)\s+[^\n]*(?:train|finetune|lora|sdxl|flux|kohya|dreambooth|rl_train|isaac)[^\s]*\.py\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bpython3?\b[^\n]*--epochs\b", re.IGNORECASE),
)

_DENY_REASON = (
    "[Cluster Hub 防撞车护栏] 检测到重型 GPU/训练命令，请改用 antigravity-cluster-hub 的 "
    "cluster_submit_job 入队执行（自动避让外部占卡与公有云锁，防止 RTX 5080 OOM）。"
    "如确需直接裸跑，请在命令前加 CLUSTER_HUB_BYPASS=1。"
)


def evaluate_command(command: str) -> dict[str, str]:
    cmd = (command or "").strip()
    if not cmd:
        return {"decision": "allow"}
    if "CLUSTER_HUB_BYPASS=1" in cmd:
        return {"decision": "allow"}
    if _SAFE_PREFIX_RE.match(cmd) and not any(
        p.search(cmd) for p in (_HEAVY_GPU_PATTERNS[0], _HEAVY_GPU_PATTERNS[1], _HEAVY_GPU_PATTERNS[2])
    ):
        # Allow short read-only/test invocations unless chained with an explicit distributed launcher
        return {"decision": "allow"}
    for pat in _HEAVY_GPU_PATTERNS:
        if pat.search(cmd):
            return {"decision": "deny", "reason": _DENY_REASON}
    return {"decision": "allow"}


def _extract_command(payload: dict[str, Any]) -> str:
    ti = payload.get("tool_input") or payload.get("toolInput") or {}
    if isinstance(ti, str):
        return ti
    if isinstance(ti, dict):
        for key in ("CommandLine", "commandLine", "command", "cmd"):
            val = ti.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return ""


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            print(json.dumps({"decision": "allow"}, ensure_ascii=False))
            return 0
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            print(json.dumps({"decision": "allow"}, ensure_ascii=False))
            return 0
        cmd = _extract_command(payload)
        res = evaluate_command(cmd)
        print(json.dumps(res, ensure_ascii=False))
    except Exception:
        # Fail-open so daily shell usage is never broken
        print(json.dumps({"decision": "allow"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
