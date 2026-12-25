export interface GanttNode {
  id: string;
  label: string;
  role: 'compute' | 'monitor';
  online: boolean;
  paused: boolean;
}

export interface GanttJobProgress {
  percent?: number | null;
  label?: string;
  eta?: string;
  remaining_sec?: number | null;
  source?: string;
}

export interface GanttJob {
  id: string;
  title: string;
  job_type: string;
  vram_gb: number;
  status: string;
  target_requested: string;
  target_assigned?: string | null;
  tier?: number;
  migratable?: boolean;
  priority: number;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  session_title?: string;
  session_label?: string;
  project_name?: string;
  conversation_id?: string;
  block_reason?: string;
  queue_order?: number;
  estimated_duration_sec?: number | null;
  not_before?: number | null;
  projected_start_at?: number | null;
  projected_end_at?: number | null;
  projected_duration_sec?: number | null;
  eta_confidence?: string | null;
  eta_label?: string;
  slot_index?: number;
  progress?: GanttJobProgress | null;
}

export interface GanttPlanItem {
  job_id: string;
  target_assigned?: string;
  queue_order?: number;
  not_before?: number;
  clear_not_before?: boolean;
  estimated_duration_sec?: number;
  tier?: number;
}

export interface GanttExternalActivity {
  id: string;
  human_title: string;
  detail?: string;
  node_id: string;
  vram_mb: number;
  status: 'active' | 'idle' | 'queued' | 'stopped';
  direction?: string;
  queue_running?: number;
  queue_pending?: number;
  cpu_percent?: number;
  mem_mb?: number;
  progress_percent?: number | null;
  eta_sec?: number | null;
  active_task?: string;
  reserves_slot?: boolean;
  source_origin?: 'probe' | 'heartbeat';
  updated_at?: number;
}

export interface GanttScheduledTask {
  id: string;
  source: 'systemd_timer' | 'crontab';
  node_id: string;
  title: string;
  schedule_expr?: string;
  next_run_at?: number | null;
  last_run_at?: number | null;
  estimated_duration_sec?: number;
  unit_or_command?: string;
  active?: boolean;
}

export interface GanttOptions {
  nodes: GanttNode[];
  jobs: GanttJob[];
  externalActivities?: GanttExternalActivity[];
  scheduledTasks?: GanttScheduledTask[];
  primaryExternalVramMb?: number;
  vramGuardThresholdMb?: number;
  showScheduled?: boolean;
  windowHours: number;
  nowTs: number;
  canUndo: boolean;
  canSendMessage: boolean;
  lastSummary: string;
  esc: (s: unknown) => string;
}

interface LaneDef {
  key: string;
  nodeId: string;
  kind: 'gpu' | 'cpu' | 'secondary' | 'schedule';
  title: string;
  sub: string;
  paused: boolean;
  offline: boolean;
}

function fmtHM(ts: number): string {
  const d = new Date(ts * 1000);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function fmtShortDur(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  const rm = m % 60;
  return rm === 0 ? `${h}h` : `${h}h${rm}m`;
}

function confidenceIcon(conf?: string | null): string {
  switch (conf) {
    case 'live_progress':
      return '⚡';
    case 'history_ema':
      return '📈';
    case 'user_override':
      return '✋';
    default:
      return '~';
  }
}

export function buildLanes(nodes: GanttNode[]): LaneDef[] {
  const compute = nodes.filter((n) => n.role === 'compute');
  const lanes: LaneDef[] = [];
  if (compute.length > 0) {
    const primary = compute[0];
    lanes.push({
      key: `${primary.id}:gpu`,
      nodeId: primary.id,
      kind: 'gpu',
      title: `${primary.label}`,
      sub: 'GPU 独占槽位',
      paused: primary.paused,
      offline: !primary.online,
    });
    lanes.push({
      key: `${primary.id}:cpu`,
      nodeId: primary.id,
      kind: 'cpu',
      title: `${primary.label}`,
      sub: 'CPU 轻量槽位',
      paused: primary.paused,
      offline: !primary.online,
    });
  }
  for (let i = 1; i < compute.length; i++) {
    const sec = compute[i];
    lanes.push({
      key: `${sec.id}:sec`,
      nodeId: sec.id,
      kind: 'secondary',
      title: sec.label,
      sub: '并发执行槽位',
      paused: sec.paused,
      offline: !sec.online,
    });
  }
  return lanes;
}

function laneKeyForJob(job: GanttJob, lanes: LaneDef[]): string {
  const primary = lanes.find((l) => l.kind === 'gpu');
  const primaryId = primary ? primary.nodeId : '5080';
  const tgt = job.target_assigned || job.target_requested || primaryId;
  const isGpu = job.job_type === 'gpu' || job.vram_gb > 0;
  if (tgt === primaryId || tgt === '5080') {
    return isGpu ? `${primaryId}:gpu` : `${primaryId}:cpu`;
  }
  const sec = lanes.find((l) => l.kind === 'secondary' && (l.nodeId === tgt || tgt === 'mac'));
  if (sec) return sec.key;
  return isGpu ? `${primaryId}:gpu` : `${primaryId}:cpu`;
}

export function renderGanttHTML(opts: GanttOptions): string {
  const {
    nodes,
    jobs,
    externalActivities = [],
    scheduledTasks = [],
    primaryExternalVramMb = 0,
    vramGuardThresholdMb = 2500,
    showScheduled = true,
    windowHours,
    nowTs,
    canUndo,
    canSendMessage,
    lastSummary,
    esc,
  } = opts;
  const lanes = buildLanes(nodes);
  const primaryLane = lanes.find((l) => l.kind === 'gpu');
  const primaryId = primaryLane?.nodeId || '5080';
  const activeJobs = jobs.filter((j) => ['running', 'queued', 'blocked_external'].includes(j.status));

  const windowSec = Math.max(3600, windowHours * 3600);
  const originTs = nowTs - Math.min(900, windowSec * 0.08);
  const endTs = originTs + windowSec;
  const pct = (ts: number) => Math.max(0, Math.min(100, ((ts - originTs) / windowSec) * 100));

  const tickCount = windowHours <= 1 ? 6 : windowHours <= 3 ? 6 : 8;
  const tickStep = windowSec / tickCount;
  const ticks: Array<{ left: number; label: string }> = [];
  for (let i = 0; i <= tickCount; i++) {
    const t = originTs + i * tickStep;
    ticks.push({ left: (i / tickCount) * 100, label: fmtHM(t) });
  }
  const nowLeft = pct(nowTs);

  const grouped = new Map<string, GanttJob[]>();
  for (const l of lanes) grouped.set(l.key, []);
  for (const j of activeJobs) {
    const lk = laneKeyForJob(j, lanes);
    const arr = grouped.get(lk) || [];
    arr.push(j);
    grouped.set(lk, arr);
  }

  // External GPU occupation bars projected onto the primary GPU swimlane (read-only)
  interface ExtBarItem {
    id: string;
    title: string;
    meta: string;
    tip: string;
    startTs: number;
    durSec: number;
    slot: number;
    progressPct?: number;
    cls: string;
    readonlyReason: string;
  }
  const extGpuItems: ExtBarItem[] = [];
  const extByLane = new Map<string, ExtBarItem[]>();
  const activeExtOnPrimary = externalActivities.filter(
    (a) => a.node_id === primaryId && (a.status === 'active' || a.status === 'queued'),
  );
  const extSpanSec = Math.max(900, Math.round(windowSec * 0.14));
  const computeExtDurSec = (a: GanttExternalActivity): number => {
    if (a.eta_sec != null && a.eta_sec > 0) {
      const elapsed = a.updated_at && a.updated_at > 0 ? Math.max(0, nowTs - a.updated_at) : 0;
      const rem = a.eta_sec - elapsed;
      return Math.max(300, Math.min(windowSec, Math.round(rem > 0 ? rem : 300)));
    }
    return extSpanSec;
  };
  const managedGpuMaxSlot = (grouped.get(`${primaryId}:gpu`) || []).reduce(
    (acc, j) => Math.max(acc, (j.slot_index ?? 0) + 1),
    0,
  );
  if (activeExtOnPrimary.length > 0) {
    activeExtOnPrimary.forEach((a, idx) => {
      const vramTxt = a.vram_mb > 0 ? `${(a.vram_mb / 1024).toFixed(1)}G` : a.status === 'queued' ? '排队' : '活跃';
      const smMatch = (a.detail || '').match(/SM\s*\d+%/i);
      const smTxt = smMatch ? `${smMatch[0].replace(/\s+/g, ' ')} · ` : '';
      const pVal = a.progress_percent != null ? Math.max(0, Math.min(100, a.progress_percent)) : undefined;
      const progTxt = pVal != null ? `${Math.round(pVal)}% · ` : '';
      extGpuItems.push({
        id: a.id,
        title: `🔒 外部占卡 · ${a.human_title}`,
        meta: `${progTxt}${smTxt}${vramTxt} · 只读`,
        tip: `外部占卡（只读）\n${a.human_title}\n${a.direction || ''}\n${a.detail || ''}${a.vram_mb > 0 ? `\n显存: ${a.vram_mb} MiB` : ''}`,
        startTs: nowTs,
        durSec: computeExtDurSec(a),
        slot: managedGpuMaxSlot + idx,
        progressPct: pVal,
        cls: 'external-occ',
        readonlyReason: '外部占卡服务为只读参考（非托管队列任务），不可直接拖拽',
      });
    });
  } else if (primaryExternalVramMb > vramGuardThresholdMb) {
    extGpuItems.push({
      id: 'ext-vram-synth',
      title: `🔒 外部占卡 (${primaryExternalVramMb}MB)`,
      meta: `超阈值 · 只读`,
      tip: `外部进程占用显存 ${primaryExternalVramMb} MiB（超过保护阈值 ${vramGuardThresholdMb} MiB），只读参考`,
      startTs: nowTs,
      durSec: extSpanSec,
      slot: managedGpuMaxSlot,
      cls: 'external-occ',
      readonlyReason: '外部占卡服务为只读参考（非托管队列任务），不可直接拖拽',
    });
  }
  extByLane.set(`${primaryId}:gpu`, extGpuItems);

  let totalSecExtCount = 0;
  for (const l of lanes) {
    if (l.kind !== 'secondary') continue;
    const secActs = externalActivities.filter(
      (a) => (a.node_id === l.nodeId || a.node_id === 'mac') && (a.status === 'active' || a.status === 'queued'),
    );
    if (!secActs.length) continue;
    const managedMaxSlot = (grouped.get(l.key) || []).reduce(
      (acc, j) => Math.max(acc, (j.slot_index ?? 0) + 1),
      0,
    );
    const bars: ExtBarItem[] = secActs.map((a, idx) => {
      const pVal = a.progress_percent != null ? Math.max(0, Math.min(100, a.progress_percent)) : undefined;
      const metaBits: string[] = [];
      if (pVal != null) metaBits.push(`${Math.round(pVal)}%`);
      if (a.cpu_percent && a.cpu_percent > 0) metaBits.push(`CPU ${Math.round(a.cpu_percent)}%`);
      if (a.mem_mb && a.mem_mb > 0) {
        metaBits.push(a.mem_mb >= 1024 ? `${(a.mem_mb / 1024).toFixed(1)}G` : `${a.mem_mb}M`);
      }
      if (a.reserves_slot) metaBits.push('占槽');
      metaBits.push('只读');
      const originTxt = a.source_origin === 'heartbeat' ? '实时上报' : 'SSH 探活';
      const tip = `Mac 外部算力（只读 · ${originTxt}）\n${a.human_title}${a.active_task ? `\n当前任务: ${a.active_task}` : ''}\n${a.direction || ''}\n${a.detail || ''}`;
      return {
        id: a.id,
        title: `☁️ ${a.human_title}${a.active_task ? ` · ${a.active_task}` : ''}`,
        meta: metaBits.join(' · '),
        tip,
        startTs: nowTs,
        durSec: computeExtDurSec(a),
        slot: managedMaxSlot + idx,
        progressPct: pVal,
        cls: 'external-occ external-sec',
        readonlyReason: 'Mac 外部算力/公有云任务为只读投影，如需启停请使用下方来源面板按钮',
      };
    });
    extByLane.set(l.key, bars);
    totalSecExtCount += bars.length;
  }

  // Scheduled system tasks (systemd timers & crontab) in a dedicated read-only lane
  const scheduledInWindow: Array<{
    task: GanttScheduledTask;
    startTs: number;
    durSec: number;
    slot: number;
  }> = [];
  const scheduledOutsideWindow: GanttScheduledTask[] = [];
  if (scheduledTasks.length > 0) {
    const sortedSched = [...scheduledTasks].sort(
      (a, b) => (a.next_run_at ?? Number.MAX_SAFE_INTEGER) - (b.next_run_at ?? Number.MAX_SAFE_INTEGER),
    );
    const slotEndTs: number[] = [];
    const minVisualGapSec = windowSec * 0.16;
    for (const t of sortedSched) {
      if (t.next_run_at == null) continue;
      if (t.next_run_at < originTs) continue;
      if (t.next_run_at > endTs) {
        scheduledOutsideWindow.push(t);
        continue;
      }
      const dur = Math.max(60, t.estimated_duration_sec ?? 180);
      const effectiveEnd = t.next_run_at + Math.max(dur, minVisualGapSec);
      let slot = slotEndTs.findIndex((se) => se <= t.next_run_at!);
      if (slot === -1) {
        slot = slotEndTs.length;
        slotEndTs.push(effectiveEnd);
      } else {
        slotEndTs[slot] = effectiveEnd;
      }
      scheduledInWindow.push({ task: t, startTs: t.next_run_at, durSec: dur, slot });
    }
  }

  const allLanes: LaneDef[] = showScheduled
    ? [
        ...lanes,
        {
          key: 'schedule:local',
          nodeId: primaryId,
          kind: 'schedule',
          title: '计划任务',
          sub: 'systemd / crontab · 只读',
          paused: false,
          offline: false,
        },
      ]
    : lanes;

  const schedBtnCount = scheduledTasks.filter((t) => t.next_run_at != null).length;

  return `
    <div class="gantt-wrap" data-origin="${originTs}" data-window="${windowSec}" data-now="${nowTs}">
      <div class="gantt-toolbar">
        <div class="gantt-legend">
          <span>拖动条体：<strong>调序 / 跨机改派 / 右拖预约延迟</strong></span>
          <span>拖右边缘：<strong>修正时长（自动级联 ETA）</strong></span>
          <span class="pill">⚡实时进度 · 📈历史均值 · ✋手动 · ~估算 · 🔒外部占卡 · ⏰计划任务</span>
        </div>
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap">
          <button class="btn sm ${showScheduled ? 'primary' : ''}" data-action="gantt-toggle-scheduled">⏰ 计划任务 (${schedBtnCount})</button>
          <div class="tabs">
            ${[1, 3, 12, 24]
              .map(
                (h) =>
                  `<button class="tab ${windowHours === h ? 'active' : ''}" data-action="gantt-zoom" data-hours="${h}">${h}h</button>`,
              )
              .join('')}
          </div>
          ${canUndo ? `<button class="btn sm" data-action="gantt-undo">↩ 撤销</button>` : ''}
          ${canSendMessage ? `<button class="btn sm primary" data-action="gantt-sync-chat">📤 同步到对话</button>` : ''}
        </div>
      </div>

      ${
        lastSummary
          ? `<div class="gantt-receipt">✅ ${esc(lastSummary)}</div>`
          : ''
      }

      <div class="gantt-board">
        <div class="gantt-row gantt-ruler-row">
          <div class="gantt-lane-label ruler-label">泳道 / 时间线</div>
          <div class="gantt-track ruler-track">
            ${ticks
              .map(
                (t) =>
                  `<div class="gantt-tick" style="left:${t.left.toFixed(2)}%"><span>${esc(t.label)}</span></div>`,
              )
              .join('')}
            <div class="gantt-now-line" style="left:${nowLeft.toFixed(2)}%"><span class="gantt-now-tag">现在</span></div>
          </div>
        </div>

        ${allLanes
          .map((lane) => {
            if (lane.kind === 'schedule') {
              const maxSchedSlot = scheduledInWindow.reduce((acc, it) => Math.max(acc, it.slot), 0);
              const rowHeight = Math.max(54, 46 + maxSchedSlot * 34);
              const outsidePill =
                scheduledOutsideWindow.length > 0
                  ? `<button class="btn sm" style="margin-top:3px;width:fit-content" data-action="gantt-zoom" data-hours="24">窗口外 +${scheduledOutsideWindow.length} 项 → 24h</button>`
                  : '';
              return `
                <div class="gantt-row gantt-schedule-lane" data-lane-key="${esc(lane.key)}" data-lane-kind="schedule">
                  <div class="gantt-lane-label">
                    <div class="lane-title">⏰ ${esc(lane.title)}</div>
                    <div class="lane-sub">${esc(lane.sub)}</div>
                    ${outsidePill}
                  </div>
                  <div class="gantt-track" style="height:${rowHeight}px">
                    ${ticks
                      .map((t) => `<div class="gantt-grid-line" style="left:${t.left.toFixed(2)}%"></div>`)
                      .join('')}
                    <div class="gantt-now-line" style="left:${nowLeft.toFixed(2)}%"></div>
                    ${
                      scheduledInWindow.length === 0
                        ? `<div class="gantt-empty-lane">${
                            scheduledOutsideWindow.length > 0
                              ? `当前 ${windowHours}h 窗口内无触发，${scheduledOutsideWindow.length} 项在更晚时间触发（点击左侧切至 24h）`
                              : '未检测到本机 systemd timer / crontab 计划任务'
                          }</div>`
                        : scheduledInWindow
                            .map(({ task, startTs, durSec, slot }) => {
                              const left = pct(startTs);
                              const right = pct(startTs + durSec);
                              const width = Math.max(14, Math.min(100 - left, right - left));
                              const slotTop = 8 + slot * 34;
                              const srcTag = task.source === 'systemd_timer' ? 'systemd' : 'cron';
                              const tip = `系统计划任务（只读）\n名称: ${task.title}\n来源: ${srcTag}\n下次触发: ${fmtHM(startTs)}\n详情: ${task.unit_or_command || task.schedule_expr || ''}`;
                              return `
                                <div class="gantt-bar scheduled-task readonly"
                                     data-readonly="1"
                                     data-readonly-reason="系统计划任务为只读参考泳道（由 systemd / crontab 管理），不可直接拖拽"
                                     style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;top:${slotTop}px"
                                     title="${esc(tip)}">
                                  <div class="gantt-bar-content">
                                    <span class="gantt-bar-title">⏰ ${esc(task.title)}</span>
                                    <span class="gantt-bar-meta">${fmtHM(startTs)} · ${srcTag}</span>
                                  </div>
                                </div>
                              `;
                            })
                            .join('')
                    }
                  </div>
                </div>
              `;
            }

            const laneJobs = (grouped.get(lane.key) || []).sort(
              (a, b) => (a.projected_start_at ?? a.created_at) - (b.projected_start_at ?? b.created_at),
            );
            const laneExtBars = extByLane.get(lane.key) || [];
            const maxJobSlot = laneJobs.reduce((acc, j) => Math.max(acc, j.slot_index ?? 0), 0);
            const maxExtSlot = laneExtBars.reduce((acc, e) => Math.max(acc, e.slot), 0);
            const rowHeight = Math.max(54, 46 + Math.max(maxJobSlot, maxExtSlot) * 34);
            return `
              <div class="gantt-row gantt-drop-lane" data-lane-key="${esc(lane.key)}" data-node-id="${esc(lane.nodeId)}" data-lane-kind="${esc(lane.kind)}">
                <div class="gantt-lane-label">
                  <div class="lane-title">${esc(lane.title)}</div>
                  <div class="lane-sub">${esc(lane.sub)}${lane.offline ? ' · 离线' : lane.paused ? ' · 已暂停' : ''}</div>
                </div>
                <div class="gantt-track" style="height:${rowHeight}px">
                  ${ticks
                    .map((t) => `<div class="gantt-grid-line" style="left:${t.left.toFixed(2)}%"></div>`)
                    .join('')}
                  <div class="gantt-now-line" style="left:${nowLeft.toFixed(2)}%"></div>
                  ${
                    laneJobs.length === 0 && laneExtBars.length === 0
                      ? `<div class="gantt-empty-lane">空闲 — 可拖入可迁移任务</div>`
                      : `${laneJobs
                          .map((j) => {
                            const sTs = j.projected_start_at ?? Math.max(nowTs, j.not_before ?? nowTs);
                            const durSec = Math.max(60, j.projected_duration_sec ?? j.estimated_duration_sec ?? 300);
                            const eTs = j.projected_end_at ?? (sTs + durSec);
                            const left = pct(sTs);
                            const right = pct(eTs);
                            const width = Math.max(4.5, Math.min(100 - left, right - left));
                            const slotTop = 8 + (j.slot_index ?? 0) * 34;
                            const isRunning = j.status === 'running';
                            const isBlocked = j.status === 'blocked_external';
                            const pctDone = isRunning && j.progress?.percent != null ? Math.max(0, Math.min(100, j.progress.percent)) : 0;
                            const endOutside = eTs > endTs ? ' +' : '';
                            const icon = confidenceIcon(j.eta_confidence);
                            const cls = isRunning ? 'running' : isBlocked ? 'blocked' : 'queued';
                            const tip = `${j.title}\n状态: ${j.status}\n预计: ${fmtHM(sTs)} – ${fmtHM(eTs)} (${fmtShortDur(durSec)})\n来源: ${j.session_title || j.project_name || j.target_assigned || ''}\n${j.eta_label || ''}`;
                            return `
                              <div class="gantt-bar ${cls} ${j.migratable ? 'migratable' : 'locked-node'}"
                                   data-job-id="${esc(j.id)}"
                                   data-status="${esc(j.status)}"
                                   data-migratable="${j.migratable ? '1' : '0'}"
                                   data-is-gpu="${j.job_type === 'gpu' || j.vram_gb > 0 ? '1' : '0'}"
                                   data-start="${sTs}"
                                   data-duration="${durSec}"
                                   data-order="${j.queue_order ?? j.created_at}"
                                   style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;top:${slotTop}px"
                                   title="${esc(tip)}">
                                ${isRunning && pctDone > 0 ? `<div class="gantt-bar-fill" style="width:${pctDone}%"></div>` : ''}
                                <div class="gantt-bar-content">
                                  <span class="gantt-bar-title">${icon} ${esc(j.title)}</span>
                                  <span class="gantt-bar-meta">${fmtHM(eTs)}${endOutside} · ${fmtShortDur(durSec)}</span>
                                </div>
                                <div class="gantt-resize-handle" data-resize-job="${esc(j.id)}" title="拖动调整预估时长"></div>
                              </div>
                            `;
                          })
                          .join('')}${laneExtBars
                          .map((ext) => {
                            const left = pct(ext.startTs);
                            const right = pct(ext.startTs + ext.durSec);
                            const width = Math.max(18, Math.min(100 - left, right - left));
                            const slotTop = 8 + ext.slot * 34;
                            return `
                              <div class="gantt-bar ${esc(ext.cls)} readonly"
                                   data-readonly="1"
                                   data-readonly-reason="${esc(ext.readonlyReason)}"
                                   style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;top:${slotTop}px"
                                   title="${esc(ext.tip)}">
                                ${ext.progressPct != null && ext.progressPct > 0 ? `<div class="gantt-bar-fill ext-fill" style="width:${ext.progressPct.toFixed(1)}%"></div>` : ''}
                                <div class="gantt-bar-content">
                                  <span class="gantt-bar-title">${esc(ext.title)}</span>
                                  <span class="gantt-bar-meta">${esc(ext.meta)}</span>
                                </div>
                              </div>
                            `;
                          })
                          .join('')}`
                  }
                </div>
              </div>
            `;
          })
          .join('')}
      </div>
      ${
        activeJobs.length === 0 && extGpuItems.length === 0 && totalSecExtCount === 0 && (!showScheduled || scheduledInWindow.length === 0)
          ? `<div class="empty" style="padding:14px">当前窗口无运行、排队、外部占卡或计划任务。派遣任务后将在此自动生成动态 ETA 时间线并支持拖拽优化。</div>`
          : activeJobs.length === 0
            ? `<div class="empty" style="padding:10px 14px;font-size:11.5px">当前无托管排队任务（已展示外部占卡与系统计划任务只读参考）；提交排队任务后可在此拖拽调序与跨机改派。</div>`
            : ''
      }
      <div class="gantt-drag-hint" id="gantt-drag-hint" style="display:none"></div>
    </div>
  `;
}

export function bindGanttInteractions(
  root: HTMLElement,
  opts: {
    onCommitPlan: (items: GanttPlanItem[], undoSnapshot: GanttPlanItem[], description: string) => Promise<void>;
    onReject: (msg: string) => void;
    jobs: GanttJob[];
  },
): void {
  const wrap = root.querySelector<HTMLElement>('.gantt-wrap');
  if (!wrap) return;
  const hint = wrap.querySelector<HTMLElement>('#gantt-drag-hint');
  const originTs = Number(wrap.dataset.origin || 0);
  const windowSec = Number(wrap.dataset.window || 10800);
  const nowTs = Number(wrap.dataset.now || Date.now() / 1000);

  const jobsById = new Map(opts.jobs.map((j) => [j.id, j]));

  const showHint = (txt: string, danger = false) => {
    if (!hint) return;
    hint.textContent = txt;
    hint.style.display = 'block';
    hint.className = danger ? 'gantt-drag-hint danger' : 'gantt-drag-hint';
  };
  const hideHint = () => {
    if (hint) hint.style.display = 'none';
  };

  wrap.querySelectorAll<HTMLElement>('.gantt-bar').forEach((bar) => {
    if (bar.classList.contains('readonly') || bar.dataset.readonly === '1') {
      bar.addEventListener('click', () => {
        opts.onReject(bar.dataset.readonlyReason || '外部占卡/系统计划任务为只读参考泳道，不可直接拖拽');
      });
      return;
    }
    bar.addEventListener('pointerdown', (ev) => {
      if (ev.button !== 0) return;
      const targetEl = ev.target as HTMLElement;
      const isResize = targetEl.classList.contains('gantt-resize-handle');
      const jobId = bar.dataset.jobId || '';
      const job = jobsById.get(jobId);
      if (!job) return;

      const isRunning = job.status === 'running';
      if (isRunning && !isResize) {
        opts.onReject(`运行中任务「${job.title}」不可直接拖走，请拖动右缘修正预估时长或先取消重跑`);
        return;
      }

      ev.preventDefault();
      bar.setPointerCapture(ev.pointerId);
      const track = bar.closest<HTMLElement>('.gantt-track');
      const trackRect = track?.getBoundingClientRect();
      if (!trackRect || trackRect.width <= 0) return;

      const startX = ev.clientX;
      const origLeftPct = parseFloat(bar.style.left) || 0;
      const origWidthPct = parseFloat(bar.style.width) || 6;
      const origStartTs = Number(bar.dataset.start || nowTs);
      const origDurSec = Number(bar.dataset.duration || 300);
      const origTarget = job.target_assigned || job.target_requested;
      const origOrder = job.queue_order ?? job.created_at;
      const origNotBefore = job.not_before ?? undefined;
      const origEst = job.estimated_duration_sec ?? undefined;

      let curLaneEl = bar.closest<HTMLElement>('.gantt-drop-lane');
      let lastDeltaPx = 0;
      bar.classList.add('dragging');

      const onMove = (me: PointerEvent) => {
        const dx = me.clientX - startX;
        lastDeltaPx = dx;
        const deltaSec = (dx / trackRect.width) * windowSec;

        if (isResize) {
          const step = me.altKey ? 60 : 300;
          const nextDur = Math.max(60, Math.round((origDurSec + deltaSec) / step) * step);
          const nextW = Math.max(3.5, Math.min(100 - origLeftPct, (nextDur / windowSec) * 100));
          bar.style.width = `${nextW.toFixed(2)}%`;
          showHint(`松手将「${job.title}」预估时长设为 ${fmtShortDur(nextDur)}（预计 ${fmtHM(origStartTs + nextDur)} 完成）`);
          return;
        }

        const nextLeft = Math.max(0, Math.min(100 - origWidthPct, origLeftPct + (dx / trackRect.width) * 100));
        bar.style.left = `${nextLeft.toFixed(2)}%`;

        const elUnder = document.elementFromPoint(me.clientX, me.clientY) as HTMLElement | null;
        const overLane = elUnder?.closest<HTMLElement>('.gantt-drop-lane') || null;
        wrap.querySelectorAll('.gantt-drop-lane').forEach((l) => l.classList.remove('drop-ok', 'drop-deny'));
        if (overLane) {
          curLaneEl = overLane;
          const laneNode = overLane.dataset.nodeId || '';
          const laneKind = overLane.dataset.laneKind || '';
          const isGpu = bar.dataset.isGpu === '1';
          const migratable = bar.dataset.migratable === '1';
          const invalid = (laneKind === 'secondary' && (isGpu || !migratable)) || (laneKind === 'cpu' && isGpu) || (laneKind === 'gpu' && !isGpu);
          overLane.classList.add(invalid ? 'drop-deny' : 'drop-ok');
          const snapSec = me.altKey ? 60 : 300;
          const rawStart = originTs + (nextLeft / 100) * windowSec;
          const snappedStart = Math.round(rawStart / snapSec) * snapSec;
          const nbMsg = snappedStart > nowTs + 60 ? `预约 ${fmtHM(snappedStart)} 启动` : '立即排队';
          if (invalid) {
            showHint(`⚠️ 无法拖入此泳道（GPU 任务不可迁移到 CPU/非 GPU 节点）`, true);
          } else {
            showHint(`松手：「${job.title}」→ ${laneNode}（${nbMsg}）`);
          }
        }
      };

      const onUp = async (ue: PointerEvent) => {
        bar.releasePointerCapture(ue.pointerId);
        bar.removeEventListener('pointermove', onMove);
        bar.removeEventListener('pointerup', onUp);
        bar.removeEventListener('pointercancel', onUp);
        bar.classList.remove('dragging');
        wrap.querySelectorAll('.gantt-drop-lane').forEach((l) => l.classList.remove('drop-ok', 'drop-deny'));
        hideHint();

        if (Math.abs(lastDeltaPx) < 4 && curLaneEl === bar.closest('.gantt-drop-lane')) {
          bar.style.left = `${origLeftPct.toFixed(2)}%`;
          bar.style.width = `${origWidthPct.toFixed(2)}%`;
          return;
        }

        const step = ue.altKey ? 60 : 300;
        if (isResize) {
          const deltaSec = (lastDeltaPx / trackRect.width) * windowSec;
          const nextDur = Math.max(60, Math.round((origDurSec + deltaSec) / step) * step);
          if (nextDur === origDurSec) return;
          const undo: GanttPlanItem[] = [
            origEst != null
              ? { job_id: job.id, estimated_duration_sec: origEst }
              : { job_id: job.id, estimated_duration_sec: Math.round(origDurSec) },
          ];
          await opts.onCommitPlan(
            [{ job_id: job.id, estimated_duration_sec: nextDur }],
            undo,
            `已调整「${job.title}」预估时长为 ${fmtShortDur(nextDur)}`,
          );
          return;
        }

        const laneNode = curLaneEl?.dataset.nodeId || origTarget;
        const laneKind = curLaneEl?.dataset.laneKind || '';
        const isGpu = bar.dataset.isGpu === '1';
        const migratable = bar.dataset.migratable === '1';
        if ((laneKind === 'secondary' && (isGpu || !migratable)) || (laneKind === 'cpu' && isGpu) || (laneKind === 'gpu' && !isGpu)) {
          bar.style.left = `${origLeftPct.toFixed(2)}%`;
          opts.onReject(`「${job.title}」不支持迁移到该泳道`);
          return;
        }

        const curLeftPct = parseFloat(bar.style.left) || origLeftPct;
        const rawStart = originTs + (curLeftPct / 100) * windowSec;
        const snappedStart = Math.round(rawStart / step) * step;

        const planItem: GanttPlanItem = { job_id: job.id };
        const undoItem: GanttPlanItem = { job_id: job.id };
        const descParts: string[] = [];

        if (laneNode && laneNode !== origTarget) {
          planItem.target_assigned = laneNode;
          undoItem.target_assigned = origTarget;
          descParts.push(`改派至 ${laneNode}`);
        }

        if (snappedStart > nowTs + 60) {
          planItem.not_before = snappedStart;
          planItem.queue_order = snappedStart;
          undoItem.queue_order = origOrder;
          if (origNotBefore != null) undoItem.not_before = origNotBefore;
          else undoItem.clear_not_before = true;
          descParts.push(`预约 ${fmtHM(snappedStart)} 启动`);
        } else {
          // Dropped near/before now -> clear delay and set front order if dragged left
          if (origNotBefore != null) {
            planItem.clear_not_before = true;
            undoItem.not_before = origNotBefore;
            descParts.push('取消延迟');
          }
          const newOrder = Math.max(1, rawStart);
          if (Math.abs(newOrder - origOrder) > 10) {
            planItem.queue_order = newOrder;
            undoItem.queue_order = origOrder;
            descParts.push('调整顺序');
          }
        }

        if (descParts.length === 0) {
          bar.style.left = `${origLeftPct.toFixed(2)}%`;
          return;
        }

        await opts.onCommitPlan(
          [planItem],
          [undoItem],
          `已将「${job.title}」${descParts.join('，')}`,
        );
      };

      bar.addEventListener('pointermove', onMove);
      bar.addEventListener('pointerup', onUp);
      bar.addEventListener('pointercancel', onUp);
    });
  });
}
