import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import {
  bindGanttInteractions,
  GanttPlanItem,
  GanttScheduledTask,
  renderGanttHTML,
} from './gantt';

interface GpuProcess {
  pid: number;
  name: string;
  cmdline?: string;
  used_vram_mb: number;
  managed: boolean;
  job_id?: string | null;
  human_label?: string;
  project_name?: string;
}

interface MetricPoint {
  ts: number;
  vram_pct: number;
  gpu_util: number;
  ext_vram_mb: number;
  cpu_pct?: number;
  mem_pct?: number;
}

interface JobProgress {
  percent?: number | null;
  label?: string;
  eta?: string;
  remaining_sec?: number | null;
  source?: string;
}

interface DiskInfo {
  mount: string;
  label?: string;
  kind: 'internal_ssd' | 'internal_hdd' | 'external_ssd' | 'external_hdd' | 'nas' | 'disk';
  total_gb: number;
  used_gb: number;
  free_gb: number;
  is_system?: boolean;
}

interface NodeSnapshot {
  id: string;
  label: string;
  role: 'compute' | 'monitor';
  online: boolean;
  hostname?: string;
  chip?: string;
  cpu_percent?: number | null;
  mem_total_mb?: number | null;
  mem_used_mb?: number | null;
  mem_available_mb?: number | null;
  disk_mount?: string;
  disk_total_gb?: number | null;
  disk_used_gb?: number | null;
  disk_free_gb?: number | null;
  disks?: DiskInfo[];
  gpu_name?: string;
  vram_total_mb?: number | null;
  vram_used_mb?: number | null;
  vram_free_mb?: number | null;
  gpu_util_percent?: number | null;
  gpu_temp_c?: number | null;
  gpu_power_w?: number | null;
  external_vram_mb: number;
  gpu_processes: GpuProcess[];
  ollama_models: string[];
  paused: boolean;
  running_jobs: number;
  queued_jobs: number;
  updated_at: number;
  error?: string;
  history?: MetricPoint[];
  zombie_warning?: string;
}

interface ExternalActivity {
  id: string;
  source_kind: string;
  source_host: string;
  direction: string;
  human_title: string;
  detail: string;
  node_id: string;
  vram_mb: number;
  status: 'active' | 'idle' | 'queued' | 'stopped';
  can_control: boolean;
  service_name: string;
  queue_running: number;
  queue_pending: number;
  cpu_percent?: number;
  mem_mb?: number;
  progress_percent?: number | null;
  eta_sec?: number | null;
  active_task?: string;
  reserves_slot?: boolean;
  source_origin?: 'probe' | 'heartbeat';
  updated_at?: number;
}

interface ScheduleRecommendation {
  id: string;
  message: string;
  action: 'reassign_mac' | 'reassign_5080';
  job_ids: string[];
}

interface SessionSummary {
  key: string;
  conversation_id: string;
  session_title: string;
  project_name: string;
  source_host: string;
  source_kind: string;
  running: number;
  queued: number;
  blocked_external: number;
  paused: number;
  succeeded: number;
  failed: number;
  total: number;
}

interface JobRecord {
  id: string;
  title: string;
  command: string;
  cwd: string;
  target_requested: string;
  target_assigned?: string | null;
  job_type: string;
  vram_gb: number;
  allow_shared: boolean;
  priority: number;
  sync_dir: string;
  session_label: string;
  status: string;
  block_reason: string;
  exit_code?: number | null;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  source_kind?: string;
  source_host?: string;
  conversation_id?: string;
  session_title?: string;
  project_name?: string;
  human_summary?: string;
  tier?: number;
  migratable?: boolean;
  direction?: string;
  progress?: JobProgress | null;
  wait_detail?: string;
  queue_order?: number;
  estimated_duration_sec?: number | null;
  not_before?: number | null;
  projected_start_at?: number | null;
  projected_end_at?: number | null;
  projected_duration_sec?: number | null;
  eta_confidence?: string | null;
  eta_label?: string;
  slot_index?: number;
}

interface ScheduleEvent {
  id: number;
  revision: number;
  job_id: string;
  conversation_id: string;
  action: string;
  summary: string;
  created_at: number;
}

interface HubState {
  timestamp?: number;
  version?: string;
  schedule_revision?: number;
  nodes: NodeSnapshot[];
  jobs: JobRecord[];
  external_activities?: ExternalActivity[];
  scheduled_tasks?: GanttScheduledTask[];
  recommendations?: ScheduleRecommendation[];
  sessions?: SessionSummary[];
  schedule_events?: ScheduleEvent[];
  settings?: Record<string, string>;
  summary: {
    running: number;
    queued: number;
    blocked_external: number;
    paused: number;
    succeeded: number;
    failed: number;
    external_active?: number;
    scheduled_tasks?: number;
  };
  initialFilter?: string;
  currentSourceHost?: string;
  error?: string;
}

const UI_VERSION = '0.6.0';
const root = document.getElementById('root')!;
const app = new App({ name: 'Cluster Hub', version: UI_VERSION }, {});

let currentState: HubState | null = null;
let filterStatus = 'all';
let filterSessionKey = '';
let viewMode: 'list' | 'sessions' | 'gantt' = 'gantt';
let ganttWindowHours = 3;
let showScheduledInGantt = true;
let isManualRefreshing = false;
let lastUpdatedTs = 0;
let undoStack: GanttPlanItem[][] = [];
let lastScheduleSummary = '';
let showSubmitForm = false;
let selectedLogJobId: string | null = null;
let selectedLogText = '';
let selectedLogStatus = '';
let toastTimer: number | null = null;
let toastMsg = '';
let canSendMessage = false;
let canUpdateContext = false;
let isPolling = false;
let hasExplicitHostTheme = false;

function fmtClock(ts?: number | null): string {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function fmtClockSec(ts?: number | null): string {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`;
}

function esc(str: unknown): string {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg: string) {
  toastMsg = msg;
  render();
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastMsg = '';
    render();
  }, 2600);
}

function fmtPct(used?: number | null, total?: number | null): number {
  if (!total || total <= 0 || used == null) return 0;
  return Math.max(0, Math.min(100, Math.round((used / total) * 100)));
}

function fmtGbFromMb(mb?: number | null): string {
  if (mb == null) return '-';
  return (mb / 1024).toFixed(1) + 'G';
}

function fmtDuration(start?: number | null, end?: number | null): string {
  if (!start) return '';
  const sec = Math.max(0, Math.round((end ?? Date.now() / 1000) - start));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  if (m < 60) return `${m}m${s}s`;
  return `${Math.floor(m / 60)}h${m % 60}m`;
}

function sourceIcon(kind?: string): string {
  switch (kind) {
    case 'cloud_web': return '☁️';
    case 'local_webui': return '🎨';
    case 'mac_service': return '🤖';
    case 'manual_cli': return '⌨️';
    default: return '💬';
  }
}

function statusMeta(status: string): { label: string; cls: string } {
  switch (status) {
    case 'running': return { label: '运行中', cls: 'info' };
    case 'queued': return { label: '排队中', cls: '' };
    case 'blocked_external': return { label: '礼让/阻塞', cls: 'warn' };
    case 'paused': return { label: '已暂停', cls: 'purple' };
    case 'succeeded': return { label: '已完成', cls: 'ok' };
    case 'failed': return { label: '失败', cls: 'danger' };
    case 'cancelled': return { label: '已取消', cls: '' };
    default: return { label: status, cls: '' };
  }
}

function tierBadge(tier = 2): { label: string; cls: string } {
  if (tier === 0) return { label: 'P0 紧急', cls: 'danger' };
  if (tier === 1) return { label: 'P1 交互', cls: 'warn' };
  if (tier === 3) return { label: 'P3 后台', cls: '' };
  return { label: 'P2 常规', cls: '' };
}

function barColor(pct: number): string {
  if (pct >= 88) return 'danger';
  if (pct >= 70) return 'warn';
  return 'ok';
}

function diskKindBadge(kind: string): string {
  switch (kind) {
    case 'internal_ssd': return '内置SSD';
    case 'internal_hdd': return '内置HDD';
    case 'external_ssd': return '外挂SSD';
    case 'external_hdd': return '外挂HDD';
    case 'nas': return 'NAS';
    default: return '磁盘';
  }
}

function sessionKeyOf(j: JobRecord): string {
  return j.conversation_id || j.session_title || `${j.source_host || '5080'}:${j.source_kind || 'antigravity_session'}`;
}

function renderScenarioBar(): string {
  const active = currentState?.settings?.active_scenario || 'service';
  const presets: Array<{ id: string; label: string; title: string }> = [
    { id: 'train_exclusive', label: '🏋️ 独占训练', title: '暂停 SHELTER/Jianzhu 公有云拉取，释放 5080 专供本地训练' },
    { id: 'service', label: '☁️ 线上服务', title: '恢复公有云拉取，保持跨端队列礼让协同' },
    { id: 'night_drain', label: '🌙 夜间清队列', title: '暂停公有云拉取，并恢复所有已暂停任务入队清空' },
  ];
  return `
    <div class="scenario-bar">
      <span class="scenario-label">工作场景</span>
      <div class="scenario-pills">
        ${presets
          .map(
            (p) =>
              `<button class="btn sm ${active === p.id ? 'primary' : ''}" data-action="apply-scenario" data-scenario="${p.id}" title="${esc(p.title)}">${p.label}</button>`,
          )
          .join('')}
      </div>
    </div>
  `;
}

function renderSparkline(n: NodeSnapshot): string {
  const raw = n.history || [];
  if (!raw.length) return '';
  const points = raw.length === 1 ? [raw[0], raw[0]] : raw;
  const w = 200;
  const h = 32;
  const pad = 2;
  const stepX = (w - pad * 2) / Math.max(1, points.length - 1);
  const toY = (pct: number) => h - pad - (Math.max(0, Math.min(100, pct)) / 100) * (h - pad * 2);
  const mkLine = (vals: number[]) =>
    vals.map((v, idx) => `${(pad + idx * stepX).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');

  const cpuVals = points.map((pt) => pt.cpu_pct ?? 0);
  const avgCpu = Math.round(cpuVals.reduce((a, b) => a + b, 0) / cpuVals.length);
  const peakCpu = Math.round(Math.max(...cpuVals));
  const hasGpu = Boolean(n.vram_total_mb && n.vram_total_mb > 0);

  const linesSvg = hasGpu
    ? `
        <polyline points="${mkLine(points.map((pt) => pt.vram_pct))}" class="spark-vram" />
        <polyline points="${mkLine(points.map((pt) => pt.gpu_util))}" class="spark-util" />
        <polyline points="${mkLine(cpuVals)}" class="spark-cpu" />
      `
    : `
        <polyline points="${mkLine(points.map((pt) => pt.mem_pct ?? 0))}" class="spark-mem" />
        <polyline points="${mkLine(cpuVals)}" class="spark-cpu" />
      `;

  const legendSvg = hasGpu
    ? `<span class="lg-cpu">CPU</span><span class="lg-vram">显存</span><span class="lg-util">GPU</span>`
    : `<span class="lg-cpu">CPU</span><span class="lg-mem">内存</span>`;

  return `
    <div class="sparkline-box">
      <div class="sparkline-head">
        <span>CPU 均 ${avgCpu}% · 峰 ${peakCpu}%</span>
        <span class="sparkline-legend">${legendSvg}</span>
      </div>
      <svg class="sparkline-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" class="spark-grid" />
        ${linesSvg}
      </svg>
    </div>
  `;
}

function renderRecommendations(): string {
  const recs = currentState?.recommendations || [];
  if (!recs.length) return '';
  return recs
    .map(
      (r) => `
      <div class="rec-banner">
        <span>⚡ ${esc(r.message)}</span>
        <button class="btn sm primary" data-action="apply-rec" data-target="${r.action === 'reassign_mac' ? 'mac' : '5080'}" data-ids="${esc(r.job_ids.join(','))}">
          一键改派到 ${r.action === 'reassign_mac' ? 'Mac' : '5080'}
        </button>
      </div>
    `,
    )
    .join('');
}

function renderNodeCard(n: NodeSnapshot): string {
  const isGpuNode = Boolean(n.vram_total_mb && n.vram_total_mb > 0);
  const extThreshold = Number(currentState?.settings?.vram_guard_threshold_mb ?? 2500);
  const hasExtAlert = isGpuNode && n.external_vram_mb > extThreshold;
  const extProcs = (n.gpu_processes || []).filter((p) => !p.managed && p.used_vram_mb > 0);
  const cardCls = ['node-card', n.online ? '' : 'offline', hasExtAlert ? 'alert' : ''].filter(Boolean).join(' ');

  const pauseBtn =
    n.role === 'compute'
      ? `<button class="btn sm ${n.paused ? 'warn' : ''}" data-action="toggle-pause" data-node="${esc(n.id)}" data-paused="${n.paused ? '0' : '1'}">${n.paused ? '恢复队列' : '暂停队列'}</button>`
      : `<span class="pill">只读监控</span>`;

  if (!n.online) {
    return `
      <div class="${cardCls}">
        <div class="node-head">
          <div>
            <div class="node-title"><span class="dot offline"></span>${esc(n.label)}</div>
            <div class="node-sub">${esc(n.id)} · 已离线</div>
          </div>
          ${pauseBtn}
        </div>
        <div class="empty" style="padding:10px 4px" title="${esc(n.error || '')}">当前离线（休眠或未连网）</div>
      </div>
    `;
  }

  const vramPct = fmtPct(n.vram_used_mb, n.vram_total_mb);
  const extPct = fmtPct(n.external_vram_mb, n.vram_total_mb);
  const memPct = fmtPct(n.mem_used_mb, n.mem_total_mb);
  const diskPct = fmtPct(n.disk_used_gb, n.disk_total_gb);

  // Aggregate external GPU processes by human_label so cards stay compact
  const groupedExtMap = new Map<string, { label: string; vramMb: number; count: number }>();
  for (const p of extProcs) {
    const rawLbl = (p.human_label || p.name || '外部进程').trim();
    const key = rawLbl;
    const prev = groupedExtMap.get(key);
    if (prev) {
      prev.vramMb += p.used_vram_mb;
      prev.count += 1;
    } else {
      groupedExtMap.set(key, { label: rawLbl, vramMb: p.used_vram_mb, count: 1 });
    }
  }
  const groupedExt = Array.from(groupedExtMap.values()).sort((a, b) => b.vramMb - a.vramMb);
  const extHead = groupedExt.slice(0, 2);
  const extRest = groupedExt.slice(2);
  const fmtExtItem = (item: { label: string; vramMb: number; count: number }) =>
    `${esc(item.label)}${item.count > 1 ? ` ×${item.count}` : ''} (${item.vramMb}MB)`;

  const extSummaryBlock =
    groupedExt.length > 0
      ? `
        <div class="ext-box${hasExtAlert ? ' warn' : ''}">
          <div class="ext-box-head">
            <span>${hasExtAlert ? '⚠️ 外部占卡超阈值' : '外部占卡'} · ${n.external_vram_mb}MB</span>
            <span class="ext-box-count">${groupedExt.length} 类</span>
          </div>
          <div class="chips">
            ${extHead.map((it) => `<span class="pill ${hasExtAlert ? 'warn' : ''}">${fmtExtItem(it)}</span>`).join('')}
          </div>
          ${
            extRest.length > 0
              ? `<details class="ext-fold">
                  <summary>查看全部 ${groupedExt.length} 项占用</summary>
                  <div class="chips" style="margin-top:4px">
                    ${groupedExt.map((it) => `<span class="pill">${fmtExtItem(it)}</span>`).join('')}
                  </div>
                </details>`
              : ''
          }
        </div>
      `
      : '';

  const gpuBlock =
    isGpuNode && n.vram_total_mb
      ? `
        <div class="metric-row">
          <div class="metric-label">
            <span>VRAM 显存 (${esc(n.gpu_util_percent ?? 0)}% · ${esc(n.gpu_temp_c ?? 0)}°C)</span>
            <strong>${fmtGbFromMb(n.vram_used_mb)} / ${fmtGbFromMb(n.vram_total_mb)}</strong>
          </div>
          <div class="bar">
            <div class="bar-fill ${barColor(vramPct)}" style="width:${vramPct}%"></div>
            ${n.external_vram_mb > 0 ? `<div class="bar-ext" style="width:${extPct}%" title="外部占卡 ${n.external_vram_mb} MiB"></div>` : ''}
          </div>
        </div>
        ${n.zombie_warning ? `<div class="zombie-alert">🧟 ${esc(n.zombie_warning)}</div>` : ''}
        ${extSummaryBlock}
      `
      : '';

  const nodeExtActive = !isGpuNode && n.role === 'compute'
    ? (currentState?.external_activities || []).filter(
        (a) => (a.node_id === n.id || a.node_id === 'mac') && (a.status === 'active' || a.status === 'queued'),
      )
    : [];
  const secExtSummary = nodeExtActive.length > 0
    ? `<div class="ext-box">
        <div class="ext-box-head">
          <span>☁️ 外部算力活跃</span>
          <span class="ext-box-count">${nodeExtActive.length} 项</span>
        </div>
        <div class="chips">
          ${nodeExtActive
            .slice(0, 2)
            .map((a) => {
              const pTxt = a.progress_percent != null ? ` ${Math.round(Math.max(0, Math.min(100, a.progress_percent)))}%` : '';
              const cTxt = a.cpu_percent && a.cpu_percent > 0 ? ` · CPU ${Math.round(a.cpu_percent)}%` : '';
              return `<span class="pill warn">${esc(a.active_task || a.human_title)}${pTxt}${cTxt}</span>`;
            })
            .join('')}
        </div>
      </div>`
    : '';

  const ollamaBlock =
    n.ollama_models && n.ollama_models.length > 0
      ? `<div class="chips">${n.ollama_models.map((m) => `<span class="pill info">Ollama: ${esc(m)}</span>`).join('')}</div>`
      : '';

  return `
    <div class="${cardCls}">
      <div class="node-head">
        <div style="min-width:0">
          <div class="node-title"><span class="dot online"></span>${esc(n.label)}</div>
          <div class="node-sub">${esc(n.hostname || n.id)}${n.chip ? ' · ' + esc(n.chip) : ''}</div>
        </div>
        ${pauseBtn}
      </div>
      ${gpuBlock}
      ${
        n.cpu_percent != null
          ? `<div class="metric-row">
              <div class="metric-label"><span>CPU</span><strong>${esc(n.cpu_percent)}%</strong></div>
              <div class="bar"><div class="bar-fill ${barColor(n.cpu_percent)}" style="width:${Math.min(100, n.cpu_percent)}%"></div></div>
            </div>`
          : ''
      }
      ${
        n.mem_total_mb
          ? `<div class="metric-row">
              <div class="metric-label"><span>${!isGpuNode && n.role === 'compute' ? '统一内存 (真实可用)' : '内存'}</span><strong>余 ${fmtGbFromMb(n.mem_available_mb)} / ${fmtGbFromMb(n.mem_total_mb)}</strong></div>
              <div class="bar"><div class="bar-fill ${barColor(memPct)}" style="width:${memPct}%"></div></div>
            </div>`
          : ''
      }
      ${secExtSummary}
      ${
        n.disks && n.disks.length > 0
          ? n.disks
              .map((d) => {
                const dp = fmtPct(d.used_gb, d.total_gb);
                return `<div class="metric-row">
                  <div class="metric-label"><span><span class="disk-tag">${esc(diskKindBadge(d.kind))}</span>${esc(d.label || d.mount)}</span><strong>余 ${esc(d.free_gb)}G / ${esc(d.total_gb)}G</strong></div>
                  <div class="bar"><div class="bar-fill ${barColor(dp)}" style="width:${dp}%"></div></div>
                </div>`;
              })
              .join('')
          : n.disk_total_gb
            ? `<div class="metric-row">
                <div class="metric-label"><span>磁盘 (${esc(n.disk_mount || '/')})</span><strong>余 ${esc(n.disk_free_gb)}G / ${esc(n.disk_total_gb)}G</strong></div>
                <div class="bar"><div class="bar-fill ${barColor(diskPct)}" style="width:${diskPct}%"></div></div>
              </div>`
            : ''
      }
      ${renderSparkline(n)}
      ${ollamaBlock}
      ${
        n.role === 'compute'
          ? `<div class="node-foot"><span>运行 <strong>${n.running_jobs}</strong> · 排队 <strong>${n.queued_jobs}</strong></span><span>${n.paused ? '已暂停调度' : '自动调度中'}</span></div>`
          : `<div class="node-foot"><span>${esc(n.id)}</span><span>在线监控</span></div>`
      }
    </div>
  `;
}

function renderExternalActivities(): string {
  const acts = currentState?.external_activities || [];
  if (!acts.length) return '';
  const statusMap: Record<string, { label: string; cls: string }> = {
    active: { label: '运行中', cls: 'warn' },
    queued: { label: '排队中', cls: 'info' },
    idle: { label: '待命', cls: 'ok' },
    stopped: { label: '已暂停', cls: '' },
  };
  return `
    <section class="panel">
      <div class="panel-head">
        <strong>公有云与本地服务来源 (${acts.length})</strong>
        <span class="pill">含双向物理锁协同</span>
      </div>
      <div class="ext-grid">
        ${acts
          .map((a) => {
            const st = statusMap[a.status] || { label: a.status, cls: '' };
            const isStopped = a.status === 'stopped';
            const pauseLbl = a.source_kind === 'cloud_web' ? '暂停拉取' : '停止服务';
            const resumeLbl = a.source_kind === 'cloud_web' ? '恢复拉取' : '启动服务';
            const ctrlBtn = a.can_control
              ? `<button class="btn sm ${isStopped ? 'ok' : 'warn'}" data-action="ctrl-worker" data-worker-id="${esc(a.id)}" data-service="${esc(a.service_name)}" data-wact="${isStopped ? 'resume' : 'pause'}">${isStopped ? resumeLbl : pauseLbl}</button>`
              : '';
            const progVal = a.progress_percent != null ? Math.max(0, Math.min(100, Number(a.progress_percent))) : null;
            const memTxt = a.mem_mb && a.mem_mb > 0
              ? (a.mem_mb >= 1024 ? `${(a.mem_mb / 1024).toFixed(1)}G` : `${a.mem_mb}MB`)
              : '';
            return `
              <div class="ext-card ${esc(a.status)}">
                <div class="ext-head">
                  <div class="ext-title">${sourceIcon(a.source_kind)} ${esc(a.human_title)}</div>
                  <span class="pill ${st.cls}">${st.label}</span>
                </div>
                <div class="chips">
                  <span class="pill cyan">${esc(a.direction)}</span>
                  ${a.source_origin === 'heartbeat' ? `<span class="pill purple">📡 实时上报</span>` : ''}
                  ${a.reserves_slot ? `<span class="pill warn">占槽</span>` : ''}
                  ${a.vram_mb > 0 ? `<span class="pill warn">显存 ${esc(a.vram_mb)}MB</span>` : ''}
                  ${a.cpu_percent && a.cpu_percent > 0 ? `<span class="pill info">CPU ${esc(a.cpu_percent)}%</span>` : ''}
                  ${memTxt ? `<span class="pill">内存 ${esc(memTxt)}</span>` : ''}
                  ${a.queue_running + a.queue_pending > 0 ? `<span class="pill info">队列 ${a.queue_running}+${a.queue_pending}</span>` : ''}
                </div>
                ${a.active_task ? `<div class="ext-detail"><strong>当前任务：</strong>${esc(a.active_task)}</div>` : ''}
                ${
                  progVal != null
                    ? `<div class="ext-progress-row">
                        <div class="bar"><div class="bar-fill ${barColor(progVal)}" style="width:${progVal.toFixed(1)}%"></div></div>
                        <span>${Math.round(progVal)}%</span>
                      </div>`
                    : ''
                }
                <div class="ext-detail">${esc(a.detail)}</div>
                ${ctrlBtn ? `<div style="display:flex;justify-content:flex-end;margin-top:2px">${ctrlBtn}</div>` : ''}
              </div>
            `;
          })
          .join('')}
      </div>
    </section>
  `;
}

function renderSubmitForm(): string {
  if (!showSubmitForm) return '';
  return `
    <form class="panel" id="submit-form">
      <div class="panel-head">
        <strong>提交新任务到统一队列（当前视角：${esc(currentState?.currentSourceHost || '5080')}）</strong>
        <button type="button" class="btn sm" data-action="close-form">收起</button>
      </div>
      <div class="form-grid">
        <div class="field">
          <label>人类可读任务名 *</label>
          <input name="title" required placeholder="例如: 高斯泼溅场景重建 v2" />
        </div>
        <div class="field">
          <label>目标节点</label>
          <select name="target">
            <option value="auto">auto (自动路由 5080/Mac)</option>
            <option value="5080">5080 (RTX 5080)</option>
            <option value="mac">mac (Apple M4)</option>
          </select>
        </div>
        <div class="field">
          <label>任务类型</label>
          <select name="job_type">
            <option value="gpu">gpu (CUDA/训练/生图)</option>
            <option value="cpu">cpu (通用批处理)</option>
            <option value="mlx">mlx (Mac 推理)</option>
            <option value="ollama">ollama (本地模型)</option>
            <option value="build">build (编译/测试)</option>
            <option value="io">io (文件处理)</option>
          </select>
        </div>
        <div class="field">
          <label>调度等级 Tier</label>
          <select name="tier">
            <option value="0">P0 紧急/线上</option>
            <option value="1">P1 当前交互</option>
            <option value="2" selected>P2 常规</option>
            <option value="3">P3 后台批处理</option>
          </select>
        </div>
        <div class="field">
          <label>预估显存 (GB)</label>
          <input name="vram_gb" type="number" step="0.5" min="0" max="64" value="8" />
        </div>
        <div class="field">
          <label>会话/项目备注 (可选)</label>
          <input name="session_label" placeholder="留空自动读取当前会话标题" />
        </div>
        <div class="field full">
          <label>Shell 命令 *</label>
          <textarea name="command" required placeholder="python3 train.py --epochs 10"></textarea>
        </div>
        <div class="field">
          <label>工作目录 cwd (自动推导项目名)</label>
          <input name="cwd" placeholder="/path/to/your/project" />
        </div>
        <div class="field">
          <label>Mac 自动 rsync 目录 (可选)</label>
          <input name="sync_dir" placeholder="留空则零拷贝直跑" />
        </div>
        <div class="checkbox-row">
          <input type="checkbox" id="allow_shared" name="allow_shared" />
          <label for="allow_shared">允许共享 5080 显存</label>
        </div>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button type="submit" class="btn primary">入队执行</button>
      </div>
    </form>
  `;
}

function filterJobs(jobs: JobRecord[]): JobRecord[] {
  let out = jobs;
  if (filterStatus === 'active') out = out.filter((j) => ['running', 'blocked_external', 'queued', 'paused'].includes(j.status));
  else if (filterStatus === 'done') out = out.filter((j) => ['succeeded', 'failed', 'cancelled'].includes(j.status));
  else if (filterStatus !== 'all') out = out.filter((j) => j.status === filterStatus);
  if (filterSessionKey) out = out.filter((j) => sessionKeyOf(j) === filterSessionKey);
  return out;
}

function renderJobCard(j: JobRecord): string {
  const sm = statusMeta(j.status);
  const tb = tierBadge(j.tier ?? 2);
  const dur = fmtDuration(j.started_at, j.finished_at);
  const isPending = j.status === 'queued' || j.status === 'blocked_external';
  const isActive = isPending || j.status === 'running' || j.status === 'paused';
  const srcName = j.session_title || j.session_label || (j.source_host === 'mac' ? 'Mac 会话' : '本地会话');
  const curTarget = j.target_assigned || j.target_requested;
  const canReassign = (isPending || j.status === 'paused') && j.job_type !== 'gpu';
  const skey = sessionKeyOf(j);

  return `
    <div class="job-card ${esc(j.status)}">
      <div class="job-source-row">
        <div class="job-source-badges">
          <span class="pill ${sm.cls}">${sm.label}</span>
          <span class="pill ${tb.cls}">${tb.label}</span>
          <span class="pill cyan">${sourceIcon(j.source_kind)} ${esc(j.direction || curTarget)}</span>
          <span class="pill purple" title="点击按此会话筛选" style="cursor:pointer" data-action="filter-session" data-skey="${esc(skey)}">${esc(srcName)}</span>
          ${j.project_name ? `<span class="pill">${esc(j.project_name)}</span>` : ''}
        </div>
        <div class="job-actions">
          ${j.conversation_id ? `<button class="btn sm" data-action="copy-conv" data-cid="${esc(j.conversation_id)}" title="复制会话反查锚点">反查 ID</button>` : ''}
          ${isPending && (j.tier ?? 2) > 0 ? `<button class="btn sm" data-action="job-act" data-id="${esc(j.id)}" data-job-action="promote_top" title="置顶到 P0 紧急">⚡ 置顶</button>` : ''}
          ${canReassign ? `<button class="btn sm" data-action="job-act" data-id="${esc(j.id)}" data-job-action="${curTarget === 'mac' ? 'reassign_5080' : 'reassign_mac'}" title="动态改派目标节点">⇄ ${curTarget === 'mac' ? '改5080' : '改Mac'}</button>` : ''}
          ${isPending ? `<button class="btn sm warn" data-action="job-act" data-id="${esc(j.id)}" data-job-action="pause">暂停</button>` : ''}
          ${j.status === 'paused' ? `<button class="btn sm" data-action="job-act" data-id="${esc(j.id)}" data-job-action="resume">恢复</button>` : ''}
          <button class="btn sm" data-action="logs" data-id="${esc(j.id)}">日志</button>
          ${isActive ? `<button class="btn sm danger" data-action="job-act" data-id="${esc(j.id)}" data-job-action="cancel">取消</button>` : ''}
          ${!isActive ? `<button class="btn sm" data-action="job-act" data-id="${esc(j.id)}" data-job-action="retry">重试</button>` : ''}
        </div>
      </div>
      <div class="job-title">${esc(j.title)}</div>
      <div class="job-summary">${esc(j.human_summary || '')}</div>
      ${
        j.status === 'running' && j.progress
          ? `<div class="job-progress">
              <div class="job-progress-head">
                <span>${esc(j.progress.label || '运行中')}${j.progress.source ? ` <span class="pill" style="padding:0 5px;font-size:10px">${esc(j.progress.source)}</span>` : ''}</span>
                <span><strong>${j.progress.percent != null ? `${j.progress.percent}%` : ''}</strong>${j.progress.eta ? ` · ETA ${esc(j.progress.eta)}` : ''}</span>
              </div>
              <div class="bar"><div class="bar-fill ok" style="width:${Math.max(0, Math.min(100, j.progress.percent ?? 0))}%"></div></div>
            </div>`
          : ''
      }
      ${
        isPending && (j.wait_detail || j.block_reason)
          ? `<div class="${j.status === 'blocked_external' ? 'ext-alert' : 'wait-note'}">⏳ 等待原因：${esc(j.wait_detail || j.block_reason)}</div>`
          : j.block_reason
            ? `<div class="ext-alert">${esc(j.block_reason)}</div>`
            : ''
      }
      <details class="cmd-fold">
        <summary>展开技术详情（<code>${esc(j.id)}</code> · <code>${esc(j.job_type)}</code>${j.vram_gb > 0 ? ` · ${j.vram_gb}GB${j.allow_shared ? '共享' : '独占'}` : ''}${j.sync_dir ? ' · rsync' : ''}）</summary>
        <div class="job-cmd">${esc(j.command)}</div>
      </details>
      <div class="job-meta">
        <span>${j.conversation_id ? `会话锚点: <code>${esc(j.conversation_id.slice(0, 8))}…</code>` : `来源: ${esc(j.source_host || 'primary')}`}</span>
        <span>${j.projected_end_at && isActive ? `预计 <strong>${fmtClock(j.projected_end_at)}</strong> 完成 (${esc(j.eta_label || '')}) · ` : ''}${dur ? `已跑 ${dur}` : ''}${j.exit_code != null ? ` · exit=${j.exit_code}` : ''}</span>
      </div>
    </div>
  `;
}

function renderJobsArea(jobs: JobRecord[]): string {
  if (viewMode === 'gantt') {
    const primaryNode = (currentState?.nodes || []).find((n) => n.role === 'compute');
    const extThreshold = Number(currentState?.settings?.vram_guard_threshold_mb ?? 2500);
    return renderGanttHTML({
      nodes: currentState?.nodes || [],
      jobs: currentState?.jobs || [],
      externalActivities: currentState?.external_activities || [],
      scheduledTasks: currentState?.scheduled_tasks || [],
      primaryExternalVramMb: primaryNode?.external_vram_mb || 0,
      vramGuardThresholdMb: extThreshold,
      showScheduled: showScheduledInGantt,
      windowHours: ganttWindowHours,
      nowTs: currentState?.timestamp || Date.now() / 1000,
      canUndo: undoStack.length > 0,
      canSendMessage,
      lastSummary: lastScheduleSummary,
      esc,
    });
  }
  if (!jobs.length) {
    return `<div class="empty">当前筛选下暂无任务。新提交的任务将自动记录会话标题与来源节点，支持按 Session 一键反查与动态改派。</div>`;
  }
  if (viewMode === 'list') {
    return `<div class="job-list">${jobs.map(renderJobCard).join('')}</div>`;
  }
  // Grouped by Antigravity Session
  const groups = new Map<string, JobRecord[]>();
  for (const j of jobs) {
    const k = sessionKeyOf(j);
    const arr = groups.get(k) || [];
    arr.push(j);
    groups.set(k, arr);
  }
  return Array.from(groups.entries())
    .map(([key, items]) => {
      const sample = items[0];
      const title = sample.session_title || sample.session_label || sample.project_name || key;
      const runCnt = items.filter((i) => i.status === 'running').length;
      const blkCnt = items.filter((i) => i.status === 'blocked_external').length;
      const qCnt = items.filter((i) => i.status === 'queued').length;
      return `
        <div class="session-group">
          <div class="session-group-head">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <strong>${sourceIcon(sample.source_kind)} ${esc(title)}</strong>
              <span class="pill">${esc(sample.source_host || '5080')}</span>
              ${sample.project_name ? `<span class="pill cyan">${esc(sample.project_name)}</span>` : ''}
            </div>
            <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap">
              ${runCnt ? `<span class="pill info">运行 ${runCnt}</span>` : ''}
              ${blkCnt ? `<span class="pill warn">阻塞 ${blkCnt}</span>` : ''}
              ${qCnt ? `<span class="pill">排队 ${qCnt}</span>` : ''}
              <span class="pill">共 ${items.length}</span>
              ${sample.conversation_id ? `<button class="btn sm" data-action="copy-conv" data-cid="${esc(sample.conversation_id)}">复制反查链接</button>` : ''}
            </div>
          </div>
          <div class="job-list">${items.map(renderJobCard).join('')}</div>
        </div>
      `;
    })
    .join('');
}

function renderLogDrawer(): string {
  if (!selectedLogJobId) return '';
  return `
    <div class="log-drawer">
      <div class="log-head">
        <div>
          <strong>日志: <code>${esc(selectedLogJobId)}</code></strong>
          <span class="pill" style="margin-left:6px">${esc(selectedLogStatus || '-')}</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="btn sm" data-action="refresh-log">刷新日志</button>
          <button class="btn sm" data-action="copy-log">复制</button>
          ${canSendMessage ? `<button class="btn sm primary" data-action="send-log">回传到对话</button>` : ''}
          <button class="btn sm" data-action="close-log">关闭</button>
        </div>
      </div>
      <pre class="log-pre">${esc(selectedLogText || '(暂无输出)')}</pre>
    </div>
  `;
}

function render() {
  if (!currentState) {
    root.innerHTML = `<div class="app"><div class="empty">正在连接 Cluster Hub v2 控制面...</div></div>`;
    return;
  }
  if (currentState.error) {
    root.innerHTML = `
      <div class="app">
        <div class="ext-alert">错误: ${esc(currentState.error)}</div>
        <button class="btn" data-action="refresh">重试</button>
      </div>
    `;
    return;
  }

  const s = currentState.summary || { running: 0, queued: 0, blocked_external: 0, paused: 0, succeeded: 0, failed: 0 };
  const jobs = filterJobs(currentState.jobs || []);
  const tabs: Array<[string, string]> = [
    ['all', '全部'],
    ['active', '活跃'],
    ['running', '运行中'],
    ['blocked_external', '阻塞'],
    ['queued', '排队'],
    ['done', '已结束'],
  ];

  const versionMismatch = Boolean(currentState.version && currentState.version !== UI_VERSION);

  root.innerHTML = `
    <div class="app">
      <header class="header">
        <div class="brand">
          <span class="brand-mark">CH</span>
          <div>
            <div class="brand-title">Cluster Hub 全景调度中枢 <span class="pill">v${esc(currentState.version || UI_VERSION)} · ${esc(currentState.currentSourceHost || 'primary')}</span></div>
            <div class="summary-bar">
              <span class="pill info">运行 ${s.running}</span>
              ${s.blocked_external > 0 ? `<span class="pill warn">阻塞 ${s.blocked_external}</span>` : ''}
              <span class="pill">排队 ${s.queued}</span>
              ${s.external_active ? `<span class="pill warn">外部活跃 ${s.external_active}</span>` : ''}
              ${s.scheduled_tasks ? `<span class="pill">计划任务 ${s.scheduled_tasks}</span>` : ''}
              <span class="pill ok">成功 ${s.succeeded}</span>
              ${s.failed > 0 ? `<span class="pill danger">失败 ${s.failed}</span>` : ''}
              ${lastUpdatedTs ? `<span class="pill">更新于 ${fmtClockSec(lastUpdatedTs)}</span>` : ''}
            </div>
          </div>
        </div>
        <div class="header-actions">
          <button class="btn sm" data-action="refresh" ${isManualRefreshing ? 'disabled' : ''}>${isManualRefreshing ? '刷新中...' : '刷新'}</button>
          <button class="btn sm primary" data-action="toggle-form">${showSubmitForm ? '收起表单' : '+ 派遣任务'}</button>
        </div>
      </header>

      ${
        versionMismatch
          ? `<div class="version-banner">⚠️ 检测到界面版本 (v${UI_VERSION}) 与后台守护进程 (v${esc(currentState.version)}) 不一致，请在 Antigravity 中重载 Cluster Hub MCP 插件或重新打开侧边栏。</div>`
          : ''
      }
      ${renderScenarioBar()}
      ${renderRecommendations()}

      <section class="nodes-grid">
        ${(currentState.nodes || []).map(renderNodeCard).join('')}
      </section>

      ${renderExternalActivities()}
      ${renderSubmitForm()}
      ${renderLogDrawer()}

      <section class="panel">
        <div class="panel-head">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <strong>会话任务队列 (${jobs.length})</strong>
            <div class="tabs">
              <button class="tab ${viewMode === 'gantt' ? 'active' : ''}" data-action="view-mode" data-mode="gantt">📊 甘特图排期</button>
              <button class="tab ${viewMode === 'list' ? 'active' : ''}" data-action="view-mode" data-mode="list">📋 列表视图</button>
              <button class="tab ${viewMode === 'sessions' ? 'active' : ''}" data-action="view-mode" data-mode="sessions">按 Session 分组</button>
            </div>
            ${filterSessionKey ? `<button class="btn sm warn" data-action="clear-session-filter">清除会话筛选 ✕</button>` : ''}
          </div>
          <div class="tabs">
            ${tabs.map(([k, lbl]) => `<button class="tab ${filterStatus === k ? 'active' : ''}" data-action="filter" data-filter="${k}">${lbl}</button>`).join('')}
          </div>
        </div>
        ${renderJobsArea(jobs)}
      </section>
    </div>
    ${toastMsg ? `<div class="toast">${esc(toastMsg)}</div>` : ''}
  `;

  bindEvents();
}

async function fetchState() {
  if (isPolling) return;
  isPolling = true;
  try {
    const res = await app.callServerTool({ name: 'app_get_state', arguments: {} });
    if (res?.structuredContent) {
      currentState = res.structuredContent as unknown as HubState;
      lastUpdatedTs = currentState.timestamp || Date.now() / 1000;
      render();
    }
    if (selectedLogJobId) {
      const target = currentState?.jobs.find((j) => j.id === selectedLogJobId);
      if (target && (target.status === 'running' || target.status !== selectedLogStatus)) {
        await fetchLogs(selectedLogJobId, false);
      }
    }
  } catch {
    // Silent retry next tick
  } finally {
    isPolling = false;
  }
}

async function fetchLogs(jobId: string, openRender = true) {
  selectedLogJobId = jobId;
  try {
    const res = await app.callServerTool({
      name: 'app_get_logs',
      arguments: { job_id: jobId, tail: 250 },
    });
    const sc = (res?.structuredContent || {}) as { status?: string; logs?: string; error?: string };
    selectedLogStatus = sc.status || '';
    selectedLogText = sc.error ? `错误: ${sc.error}` : (sc.logs || '(暂无日志输出)');
  } catch (err) {
    selectedLogText = `读取日志失败: ${String(err)}`;
  }
  if (openRender) render();
}

async function syncModelContext(summaryText: string) {
  if (!canUpdateContext || !currentState) return;
  try {
    const active = (currentState.jobs || [])
      .filter((j) => ['running', 'queued', 'blocked_external'].includes(j.status))
      .slice(0, 10)
      .map(
        (j) =>
          `- ${j.id} [${j.status}] -> ${j.target_assigned || j.target_requested} | ${j.title} | 预计 ${fmtClock(j.projected_end_at)} 完成`,
      )
      .join('\n');
    await app.updateModelContext({
      content: [
        {
          type: 'text',
          text: `Cluster Hub 排期已更新（rev#${currentState.schedule_revision ?? 0}）：${summaryText}\n当前排期：\n${active || '(无活跃任务)'}`,
        },
      ],
    });
  } catch {
    // Non-fatal if host rejects updateModelContext
  }
}

async function commitSchedulePlan(items: GanttPlanItem[], undoSnap: GanttPlanItem[], desc: string) {
  const res = await app.callServerTool({
    name: 'app_apply_schedule_plan',
    arguments: { items, source: 'gantt' },
  });
  const sc = (res?.structuredContent || {}) as { ok?: boolean; error?: string; state?: HubState };
  if (sc.ok === false) {
    showToast(`排期未生效: ${sc.error || '校验失败'}`);
    await fetchState();
    return;
  }
  if (undoSnap.length > 0) {
    undoStack.push(undoSnap);
    if (undoStack.length > 20) undoStack.shift();
  }
  lastScheduleSummary = desc;
  if (sc.state) {
    currentState = sc.state;
  } else {
    await fetchState();
  }
  render();
  showToast(desc);
  void syncModelContext(desc);
}

function bindEvents() {
  if (viewMode === 'gantt' && currentState) {
    bindGanttInteractions(root, {
      jobs: currentState.jobs || [],
      onCommitPlan: commitSchedulePlan,
      onReject: (msg) => showToast(msg),
    });
  }

  root.querySelectorAll<HTMLElement>('[data-action]').forEach((el) => {
    const act = el.dataset.action;
    el.onclick = async () => {
      if (act === 'refresh') {
        if (isManualRefreshing) return;
        isManualRefreshing = true;
        render();
        try {
          const refRes = await app.callServerTool({ name: 'app_refresh', arguments: {} }).catch(() => null);
          const sc = refRes?.structuredContent as HubState | undefined;
          if (sc && Array.isArray(sc.nodes)) {
            currentState = sc;
            lastUpdatedTs = sc.timestamp || Date.now() / 1000;
          } else {
            await app.callServerTool({ name: 'app_refresh_nodes', arguments: {} }).catch(() => {});
            await fetchState();
          }
          showToast('已刷新节点、队列与计划任务');
        } finally {
          isManualRefreshing = false;
          render();
        }
      } else if (act === 'toggle-form') {
        showSubmitForm = !showSubmitForm;
        render();
      } else if (act === 'close-form') {
        showSubmitForm = false;
        render();
      } else if (act === 'filter') {
        filterStatus = el.dataset.filter || 'all';
        render();
      } else if (act === 'view-mode') {
        const m = el.dataset.mode;
        viewMode = m === 'sessions' ? 'sessions' : m === 'list' ? 'list' : 'gantt';
        render();
      } else if (act === 'gantt-zoom') {
        ganttWindowHours = Number(el.dataset.hours || 3);
        render();
      } else if (act === 'gantt-toggle-scheduled') {
        showScheduledInGantt = !showScheduledInGantt;
        render();
      } else if (act === 'gantt-undo') {
        const prev = undoStack.pop();
        if (prev && prev.length > 0) {
          await commitSchedulePlan(prev, [], '已撤销上一次拖拽排期');
        }
      } else if (act === 'gantt-sync-chat') {
        const active = (currentState?.jobs || [])
          .filter((j) => ['running', 'queued', 'blocked_external'].includes(j.status))
          .slice(0, 12)
          .map(
            (j) =>
              `- \`${j.id}\` [${j.status}] → \`${j.target_assigned || j.target_requested}\`｜${j.title}（预计 ${fmtClock(j.projected_end_at)} 完成，${j.eta_label || ''}）`,
          )
          .join('\n');
        await app.sendMessage({
          role: 'user',
          content: [
            {
              type: 'text',
              text: `Cluster Hub 甘特图排期已更新（rev#${currentState?.schedule_revision ?? 0}${lastScheduleSummary ? ` · ${lastScheduleSummary}` : ''}），请以此为准继续协同：\n${active || '(当前无活跃任务)'}`,
            },
          ],
        });
        showToast('已同步最新排期到当前对话');
      } else if (act === 'filter-session') {
        filterSessionKey = el.dataset.skey || '';
        render();
      } else if (act === 'clear-session-filter') {
        filterSessionKey = '';
        render();
      } else if (act === 'copy-conv') {
        const cid = el.dataset.cid || '';
        await navigator.clipboard?.writeText(`conversation://${cid}`).catch(() => {});
        showToast(`已复制反查锚点: conversation://${cid.slice(0, 8)}…`);
      } else if (act === 'apply-scenario') {
        const scenario = el.dataset.scenario || 'service';
        el.setAttribute('disabled', 'true');
        try {
          const res = await app.callServerTool({ name: 'app_apply_scenario', arguments: { scenario } });
          const sc = (res?.structuredContent || {}) as { ok?: boolean; error?: string; actions?: string[]; warnings?: string[] };
          await fetchState();
          if (res?.isError || sc.ok === false) {
            showToast(`❌ 场景切换失败: ${sc.error || '请检查后端日志'}`);
          } else {
            const msg = (sc.actions || []).join(' · ') || `已切换至 ${scenario}`;
            const warnTail = sc.warnings && sc.warnings.length ? `（提示: ${sc.warnings.length} 项警告）` : '';
            showToast(`${msg}${warnTail}`);
          }
        } catch (err) {
          showToast(`❌ 场景切换异常: ${String(err)}`);
        } finally {
          el.removeAttribute('disabled');
        }
      } else if (act === 'apply-rec') {
        const target = el.dataset.target || 'mac';
        const ids = (el.dataset.ids || '').split(',').filter(Boolean);
        if (ids.length) {
          await app.callServerTool({ name: 'app_batch_reassign', arguments: { job_ids: ids, target } });
          await fetchState();
          showToast(`已改派 ${ids.length} 个任务到 ${target}`);
        }
      } else if (act === 'ctrl-worker') {
        const workerId = el.dataset.workerId || el.dataset.service || '';
        const wact = el.dataset.wact || 'pause';
        el.setAttribute('disabled', 'true');
        try {
          const res = await app.callServerTool({ name: 'app_control_worker', arguments: { service_name: workerId, action: wact } });
          const sc = (res?.structuredContent || {}) as { ok?: boolean; error?: string; service?: string };
          await fetchState();
          if (res?.isError || sc.ok === false) {
            showToast(`❌ 操作失败: ${sc.error || '服务控制未生效'}`);
          } else {
            const label = sc.service || workerId;
            showToast(`${label} 已${wact === 'pause' ? '暂停/停止' : '恢复/启动'}`);
          }
        } catch (err) {
          showToast(`❌ 控制异常: ${String(err)}`);
        } finally {
          el.removeAttribute('disabled');
        }
      } else if (act === 'toggle-pause') {
        const nodeId = el.dataset.node!;
        const paused = el.dataset.paused === '1';
        await app.callServerTool({ name: 'app_toggle_pause', arguments: { node_id: nodeId, paused } });
        await fetchState();
        showToast(`${nodeId} 队列已${paused ? '暂停' : '恢复'}`);
      } else if (act === 'job-act') {
        const id = el.dataset.id!;
        const jobAction = el.dataset.jobAction!;
        await app.callServerTool({ name: 'app_control_job', arguments: { job_id: id, action: jobAction } });
        await fetchState();
        showToast(`操作成功: ${id} (${jobAction})`);
      } else if (act === 'logs') {
        await fetchLogs(el.dataset.id!);
      } else if (act === 'refresh-log' && selectedLogJobId) {
        await fetchLogs(selectedLogJobId);
      } else if (act === 'close-log') {
        selectedLogJobId = null;
        render();
      } else if (act === 'copy-log') {
        await navigator.clipboard?.writeText(selectedLogText).catch(() => {});
        showToast('已复制日志');
      } else if (act === 'send-log' && selectedLogJobId) {
        const tail = selectedLogText.slice(-3000);
        await app.sendMessage({
          role: 'user',
          content: [
            {
              type: 'text',
              text: `请查看 Cluster Hub 任务 \`${selectedLogJobId}\`（状态：${selectedLogStatus}）的日志输出并分析下一步：\n\`\`\`\n${tail}\n\`\`\``,
            },
          ],
        });
        showToast('已回传日志到当前对话');
      }
    };
  });

  const form = document.getElementById('submit-form') as HTMLFormElement | null;
  if (form) {
    form.onsubmit = async (ev) => {
      ev.preventDefault();
      const fd = new FormData(form);
      const jobType = String(fd.get('job_type') || 'gpu');
      const rawVram = Number(fd.get('vram_gb') ?? 0);
      await app.callServerTool({
        name: 'app_submit_job',
        arguments: {
          title: String(fd.get('title') || '').trim(),
          command: String(fd.get('command') || '').trim(),
          cwd: String(fd.get('cwd') || '').trim(),
          target: String(fd.get('target') || 'auto'),
          job_type: jobType,
          vram_gb: jobType === 'gpu' ? rawVram : 0,
          allow_shared: fd.get('allow_shared') === 'on',
          priority: 50,
          tier: Number(fd.get('tier') ?? 2),
          sync_dir: String(fd.get('sync_dir') || '').trim(),
          session_label: String(fd.get('session_label') || '').trim(),
        },
      });
      showSubmitForm = false;
      await fetchState();
      showToast('任务已派遣入队');
    };
  }
}

function applyTheme(ctx: ReturnType<App['getHostContext']>) {
  let theme = ctx?.theme;
  if (theme) {
    hasExplicitHostTheme = true;
  } else if (typeof window !== 'undefined' && window.matchMedia) {
    theme = window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  if (theme) {
    try {
      applyDocumentTheme(theme);
    } catch {
      // ignore if SDK helper throws on unsupported value
    }
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.style.colorScheme = theme;
  }
  if (ctx?.styles?.variables) {
    try {
      applyHostStyleVariables(ctx.styles.variables);
    } catch {
      // ignore
    }
  }
}

app.ontoolresult = (result) => {
  if (result?.structuredContent) {
    currentState = result.structuredContent as unknown as HubState;
    lastUpdatedTs = currentState.timestamp || Date.now() / 1000;
    if (currentState.initialFilter) {
      filterStatus = currentState.initialFilter;
    }
    render();
  }
};

app.onhostcontextchanged = (ctx) => {
  applyTheme(ctx);
};

async function init() {
  if (typeof window !== 'undefined' && window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: light)');
    const onMqChange = () => {
      if (!hasExplicitHostTheme) applyTheme(app.getHostContext());
    };
    if (mq.addEventListener) mq.addEventListener('change', onMqChange);
    else if ('addListener' in mq) (mq as MediaQueryList).addListener(onMqChange);
  }
  applyTheme(undefined);
  render();
  try {
    await app.connect();
    applyTheme(app.getHostContext());
    const caps = app.getHostCapabilities();
    canSendMessage = Boolean(caps?.message);
    canUpdateContext = Boolean(caps?.updateModelContext);
    if (!currentState) {
      await fetchState();
    } else {
      render();
    }
    window.setInterval(() => {
      void fetchState();
    }, 3000);
  } catch (err) {
    currentState = {
      nodes: [],
      jobs: [],
      summary: { running: 0, queued: 0, blocked_external: 0, paused: 0, succeeded: 0, failed: 0 },
      error: `MCP App 初始化失败: ${String(err)}`,
    };
    render();
  }
}

void init();
