---
name: cluster-hub
description: >-
  打开与使用 Cluster Hub 集群算力监控与跨 Session 异构任务队列面板。支持动态 ETA 自优化、交互式甘特图拖拽调度、四级 Session/命令反写与外部显存守卫。
---

# Cluster Hub 使用指南

## 核心工具
- `open_cluster_hub(filter_status="all")`: 打开实时集群状态、趋势线与交互式甘特图调度面板。
- `cluster_status()`: 查看所有已配置节点的实时 CPU / 内存 / GPU / 显存状态、活跃队列（含预计完成时间）与近期排期变更回执。
- `cluster_submit_job(...)`: 提交 GPU / CPU / MLX / Ollama / 构建 / IO 任务到统一队列，支持 `estimated_duration_sec`、`not_before_minutes` 与 `on_reschedule_cmd`。
- `cluster_list_jobs(status="all", limit=30)`: 按真实执行顺序（`tier -> queue_order -> priority -> created_at`）查看队列任务及预计完成时间。
- `cluster_job_logs(job_id, tail=120)`: 读取任务末尾日志。
- `cluster_cancel_job(job_id)`: 安全取消排队中或运行中的任务进程组。
- `cluster_apply_scenario(scenario)`: 一键切换工作场景（`train_exclusive` / `service` / `night_drain`）。

## 配置文件与外部心跳接入
本机节点、Mac 远端 Worker（`launchd` / `docker` / `process`）与外部服务定义在 `~/.config/antigravity-cluster-hub/cluster.toml`（可参考仓库根部的 `cluster.toml.example`）。
公有云或 Mac 脚本亦可通过 `POST /api/external/heartbeat`（带 `Authorization: Bearer <token>` 与 `ttl_sec`）实时上报进度与 ETA，并在甘特图 Mac 泳道只读投影。
