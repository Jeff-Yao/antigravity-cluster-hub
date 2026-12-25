# Cluster Hub 跨 Session 算力排队规范

当任意会话需要执行以下**耗时重任务**时，**优先调用 `antigravity-cluster-hub` 的 `cluster_submit_job` 入队**，禁止多个 Session 直接通过 `run_command` 裸跑造成 GPU OOM 撞车或长时间空置：

1. **人类可读来源标注（必须）**：
   - `title` 写清晰简洁的任务名（如 `"LoRA 风格微调 v3"`，勿只填 `"run script"`）；
   - 尽量传 `cwd`（当前项目绝对路径），系统会自动反查当前 Antigravity 会话标题、项目名与 `conversation://` 锚点，方便用户在看板按 Session 秒级反查与改派。
2. **GPU 计算任务**（PyTorch/RL 训练、仿真、批量出图、本地视频/音频重模型生成、重度 VLM 推理）：
   - 传 `target="auto", job_type="gpu", vram_gb=<预估显存GB>`；默认独占并与配置中的外部共享 GPU 文件锁双向礼让防 OOM。
3. **可分流次级算力节点（如 Apple Silicon / CPU 节点）的轻量任务**（纯 CPU 批处理、文档/PDF/OCR 解析、构建测试、Ollama/MLX 轻量推理）：
   - 传 `target="auto", job_type="cpu"|"mlx"|"ollama"|"build"|"io", vram_gb=0`；次级节点在线时自动路由（需同步目录时传 `sync_dir`），满载时自动溢出回主节点 CPU 槽位。
4. **甘特图排期与动态 ETA**：
   - 提交时可按需传 `estimated_duration_sec`（初始预估秒数，后续由历史 EMA 自动优化）、`not_before_minutes`（预约错峰启动）与 `on_reschedule_cmd`（拖拽排期时触发的 L2 回调命令）。
5. **防绕过护栏（PreToolUse Hook）**：本插件已挂载 `hooks/gpu_queue_guard.py`，会在多会话直接通过 `run_command` 裸跑 `torchrun`、`accelerate launch`、`deepspeed`、`vllm serve` 或训练脚本时自动拦截提醒改走 `cluster_submit_job`；确需临时绕过时在命令前加 `CLUSTER_HUB_BYPASS=1`。
