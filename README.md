# Antigravity Cluster Hub

轻量级多节点异构 GPU / CPU / NAS 算力监控与跨 Session 任务队列调度插件，内置 **动态 ETA 自优化**、**交互式甘特图拖拽排期**、**四级反写机制** 与 **外部显存守卫**。

## 核心特性

- **多节点实时遥测与趋势线**：支持本地 GPU 主机（NVIDIA）、Apple Silicon（macOS）、Linux 节点与 QNAP/BusyBox NAS；展示 CPU/内存/显存实时占比、迷你趋势线及 GPU 长期空转僵尸占卡告警。
- **动态 ETA 预测与 EMA 自学习**：
  - 运行中任务自动从日志尾段解析 `tqdm` / `Epoch` / `Step` / `%` 实时剩余时间；
  - 每次同类任务成功完成后，按归一化指纹 `(project, job_type, cmd)` 与目标节点更新指数移动平均耗时（`EMA = 0.65 * old + 0.35 * actual`），持续修正排队任务的预计完成时间；
  - 多槽位离散事件前推模拟，支持预约启动时间 `not_before` 与空窗插队。
- **零依赖原生甘特图交互排期**（暗/亮双主题自适应，零外部 CDN）：
  - **同泳道拖动**：调整排队顺序（`queue_order`）；
  - **跨泳道拖动**：将 `migratable` 轻量任务改派至空闲节点（GPU 独占任务自动红框拦截防误拖）；
  - **向右拖动**：预约错峰启动时间（默认 5 分钟吸附，`Alt` 1 分钟微调）；
  - **拖动右边缘**：手动校准预估时长，后续排队任务 ETA 实时级联重算。
- **四级实时反写闭环**：
  - **L1 调度器命令层**：拖拽原子写入 SQLite（`queue_order` / `target_assigned` / `not_before` / `estimated_duration_sec`），下一调度周期（≤2s）立即生效；
  - **L2 外部命令 / Webhook 回调**：支持任务级 `on_reschedule_cmd` 与全局 `schedule_hook_cmd`，注入 `CLUSTER_HUB_EVENT_JSON` 等环境变量异步执行；
  - **L3 当前对话同步**：自动调用 MCP App `updateModelContext`，并提供一键「📤 同步到对话」（`sendMessage`）；
  - **L4 跨 Session 状态回执与可选标签**：维护 `schedule_revision` 与 `schedule_events`，其他 Session 调用 `cluster_status` / `cluster_list_jobs` 自动获得最新排期回执，并可选通过本地 `ConversationService` 更新标签。
- **配置驱动与隐私隔离**：所有节点地址、网段白名单、外部 Worker 服务名、共享 GPU 锁路径与进程标签规则均外置在 `~/.config/antigravity-cluster-hub/cluster.toml`，仓库内仅保留脱敏示例模板 `cluster.toml.example`。
- **防绕过安全护栏**：内置 `PreToolUse` Hook（`hooks/gpu_queue_guard.py`），提示多会话将裸跑训练命令改走队列，紧急情况可通过 `CLUSTER_HUB_BYPASS=1` 放行。

## 架构概览

```mermaid
flowchart LR
    UI["MCP App 甘特图 UI\n(ui/src/gantt.ts)"] -->|app_apply_schedule_plan| API["FastAPI Daemon\n(:18790)"]
    API --> DB[("SQLite WAL\njobs + duration_stats + schedule_events")]
    DB --> EST["动态 ETA 与排程投影\n(estimator.py)"]
    DB --> SCH["跨节点调度器\n(scheduler.py)"]
    API --> L2["L2 Hook 回调\non_reschedule_cmd"]
    UI --> L3["L3 当前 Session\nupdateModelContext / sendMessage"]
    DB --> L4["L4 跨 Session 回执\ncluster_list_jobs + tags"]
```

## 快速开始

### 1. 安装依赖与构建前端
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

cd ui
npm install
npm run build
cd ..
```

### 2. 配置集群（脱敏外置）
```bash
mkdir -p ~/.config/antigravity-cluster-hub
cp cluster.toml.example ~/.config/antigravity-cluster-hub/cluster.toml
chmod 600 ~/.config/antigravity-cluster-hub/cluster.toml
# 按需编辑节点 SSH 别名、allowed_cidrs、external_workers 与锁路径
```

### 3. 启动守护进程并运行测试
```bash
# 运行全部单元测试
.venv/bin/pytest -v

# 前台启动 Daemon（生产环境建议托管为 systemd --user 服务）
.venv/bin/python -m cluster_hub.daemon
```

### 4. Mac 远端服务与公有云任务双轨接入（v0.6.0）

支持两种方式将 Mac 侧由公有云项目调度的本地算力与常驻服务纳入监管、甘特图投影与防撞车体系：

1. **轨道 A：SSH 零侵入探活与远程软控制**  
   在 `~/.config/antigravity-cluster-hub/cluster.toml` 中追加 `service_manager = "launchd" | "docker" | "process"` 的 `[[external_workers]]` 条目（参考 `cluster.toml.example`）。
   - `launchd` / `docker` 支持白名单软控制（`POST /api/workers/control`），内置保护规则硬拒绝包含 `rustdesk` 或 `cluster-hub-daemon` 的任何标识。
   - `reserves_slot` 默认为 `false`（显式 opt-in），仅对真正独占算力槽位的 Worker 设为 `true`，防止常驻底座服务永久占死 Mac 槽位。
2. **轨道 B：轻量 HTTP 心跳上报 API（零配置上墙）**  
   任意公有云 Webhook 或 Mac 脚本可定期上报实时任务名、进度与 ETA（支持 TTL 自动过期，上限 300s；未知动态 ID 仅只读展示，不会抢占调度槽位）：
   ```bash
   # 上报 / 刷新任务状态
   curl -X POST "http://<primary-host>:18790/api/external/heartbeat" \
     -H "Authorization: Bearer <api_token>" \
     -H "Content-Type: application/json" \
     -d '{
       "id": "ext-mac-demo-job",
       "node_id": "mac",
       "human_title": "云端调度推理任务",
       "source_kind": "cloud_web",
       "source_host": "public_cloud",
       "status": "active",
       "active_task": "batch-042",
       "progress_percent": 55,
       "eta_sec": 300,
       "ttl_sec": 90
     }'

   # 任务结束后即时注销
   curl -X DELETE "http://<primary-host>:18790/api/external/heartbeat/ext-mac-demo-job" \
     -H "Authorization: Bearer <api_token>"
   ```

### 5. 安全说明
- 默认仅允许环回地址免鉴权；局域网 / Tailscale 客户端（如副机薄客户端）必须同时满足 `allowed_cidrs` 白名单与 `~/.local/share/antigravity-cluster-hub/api.token` 的 `Bearer` 鉴权。
- 切勿将 Daemon 端口 `:18790` 暴露至公网，切勿将 `cluster.toml` 或 `api.token` 提交到版本控制。

## License

MIT
