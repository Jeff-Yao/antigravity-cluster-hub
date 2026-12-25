from __future__ import annotations

import calendar
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from cluster_hub.models import ScheduledTask

_CRON_MACROS = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
}

_WRAPPER_BINS = {"python", "python3", "bash", "sh", "zsh", "env", "timeout", "nice", "ionice"}
_ENV_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*=")
_REDIR_RE = re.compile(r"(?:\d*>>?|\d*>&\d+|&>).*$")


def _parse_cron_field(expr: str, min_v: int, max_v: int, is_dow: bool = False) -> set[int] | None:
    raw = (expr or "").strip()
    if not raw:
        return None
    if raw == "*":
        return set(range(min_v, max_v + 1))

    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            return None
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            try:
                step = int(step_s)
            except ValueError:
                return None
            if step <= 0:
                return None
        else:
            base = part

        if base == "*":
            lo, hi = min_v, max_v
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                return None
        else:
            try:
                val = int(base)
            except ValueError:
                return None
            lo, hi = val, val

        if is_dow:
            if lo == 7 and hi == 7:
                lo = hi = 0
            elif hi == 7:
                # Expand e.g. 5-7 into 5..6 + 0
                hi = 6
                out.add(0)

        if lo < min_v or hi > max_v or lo > hi:
            return None
        for v in range(lo, hi + 1, step):
            out.add(0 if (is_dow and v == 7) else v)

    return out if out else None


def next_cron_run(expr: str, after_ts: float) -> float | None:
    """Compute the next local-time trigger timestamp for a 5-field cron expression or macro."""
    raw = (expr or "").strip()
    if not raw:
        return None
    if raw.startswith("@"):
        mapped = _CRON_MACROS.get(raw.lower())
        if not mapped:
            return None
        raw = mapped

    fields = raw.split()
    if len(fields) != 5:
        return None
    min_f, hour_f, dom_f, mon_f, dow_f = fields

    mins = _parse_cron_field(min_f, 0, 59)
    hours = _parse_cron_field(hour_f, 0, 23)
    doms = _parse_cron_field(dom_f, 1, 31)
    mons = _parse_cron_field(mon_f, 1, 12)
    dows = _parse_cron_field(dow_f, 0, 6, is_dow=True)
    if not (mins and hours and doms and mons and dows):
        return None

    dom_wild = dom_f.strip() == "*"
    dow_wild = dow_f.strip() == "*"
    mins_sorted = sorted(mins)
    hours_sorted = sorted(hours)

    start_dt = datetime.fromtimestamp(after_ts) + timedelta(minutes=1)
    cur = start_dt.replace(second=0, microsecond=0)
    limit = cur + timedelta(days=366)

    while cur <= limit:
        if cur.month not in mons:
            year = cur.year + (1 if cur.month == 12 else 0)
            month = 1 if cur.month == 12 else cur.month + 1
            cur = datetime(year, month, 1, 0, 0)
            continue

        cron_dow = (cur.weekday() + 1) % 7
        dom_match = cur.day in doms
        dow_match = cron_dow in dows
        if not dom_wild and not dow_wild:
            day_ok = dom_match or dow_match
        elif not dom_wild:
            day_ok = dom_match
        elif not dow_wild:
            day_ok = dow_match
        else:
            day_ok = True

        if not day_ok:
            days_in_month = calendar.monthrange(cur.year, cur.month)[1]
            if cur.day < days_in_month:
                cur = datetime(cur.year, cur.month, cur.day + 1, 0, 0)
            else:
                year = cur.year + (1 if cur.month == 12 else 0)
                month = 1 if cur.month == 12 else cur.month + 1
                cur = datetime(year, month, 1, 0, 0)
            continue

        if cur.hour not in hours:
            next_hour = next((h for h in hours_sorted if h > cur.hour), None)
            if next_hour is not None:
                cur = cur.replace(hour=next_hour, minute=mins_sorted[0])
            else:
                cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)
            continue

        if cur.minute not in mins:
            next_min = next((m for m in mins_sorted if m > cur.minute), None)
            if next_min is not None:
                cur = cur.replace(minute=next_min)
            else:
                cur = (cur + timedelta(hours=1)).replace(minute=0)
            continue

        return cur.timestamp()

    return None


def _extract_cron_title(cmd: str) -> str:
    cleaned = _REDIR_RE.sub("", (cmd or "").strip()).strip()
    if not cleaned:
        return "cron job"
    tokens = cleaned.split()
    chosen = tokens[0]
    for tok in tokens:
        if _ENV_LINE_RE.match(tok) or tok.startswith("-"):
            continue
        base = Path(tok).name.lower()
        if base in _WRAPPER_BINS:
            continue
        chosen = Path(tok).name
        break
    else:
        chosen = Path(tokens[0]).name
    return (chosen or cleaned)[:64]


def _normalize_systemd_ts(raw: object) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (ValueError, TypeError):
        return None
    if val <= 0:
        return None
    if val > 1e12:
        return val / 1_000_000.0
    if val > 1e10:
        return val / 1000.0
    return val


def parse_crontab(raw_text: str, node_id: str = "5080", now: float | None = None) -> list[ScheduledTask]:
    base_ts = now if now is not None else time.time()
    tasks: list[ScheduledTask] = []
    idx = 0
    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or _ENV_LINE_RE.match(line):
            continue
        if line.startswith("@"):
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            expr, cmd = parts[0], parts[1].strip()
        else:
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            expr = " ".join(parts[:5])
            cmd = parts[5].strip()
        if not cmd:
            continue
        idx += 1
        title = _extract_cron_title(cmd)
        next_run = next_cron_run(expr, base_ts)
        tasks.append(
            ScheduledTask(
                id=f"cron-{node_id}-{idx}",
                source="crontab",
                node_id=node_id,
                title=title,
                schedule_expr=expr,
                next_run_at=next_run,
                last_run_at=None,
                estimated_duration_sec=180,
                unit_or_command=cmd[:240],
                active=True,
            )
        )
    return tasks


def parse_systemd_timers_json(
    raw_json: str, node_id: str = "5080", now: float | None = None
) -> list[ScheduledTask]:
    del now
    try:
        items = json.loads(raw_json or "[]")
    except (ValueError, TypeError):
        return []
    if not isinstance(items, list):
        return []

    tasks: list[ScheduledTask] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        unit = str(item.get("unit") or "").strip()
        if not unit:
            continue
        next_ts = _normalize_systemd_ts(item.get("next"))
        last_ts = _normalize_systemd_ts(item.get("last"))
        title = unit[:-6] if unit.endswith(".timer") else unit
        tasks.append(
            ScheduledTask(
                id=f"timer-{node_id}-{title}",
                source="systemd_timer",
                node_id=node_id,
                title=title[:64],
                schedule_expr=str(item.get("activates") or "").strip(),
                next_run_at=next_ts,
                last_run_at=last_ts,
                estimated_duration_sec=180,
                unit_or_command=unit,
                active=next_ts is not None,
            )
        )
    return tasks


def _run_text_cmd(cmd: list[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return -1, ""


def collect_local_scheduled_tasks(node_id: str = "5080", now: float | None = None) -> list[ScheduledTask]:
    base_ts = now if now is not None else time.time()
    tasks: list[ScheduledTask] = []

    rc_t, out_t = _run_text_cmd(
        ["systemctl", "--user", "list-timers", "--all", "--output=json", "--no-pager"],
        timeout=2.5,
    )
    if rc_t == 0 and out_t.strip():
        tasks.extend(parse_systemd_timers_json(out_t, node_id=node_id, now=base_ts))

    rc_c, out_c = _run_text_cmd(["crontab", "-l"], timeout=2.0)
    if rc_c == 0 and out_c.strip():
        tasks.extend(parse_crontab(out_c, node_id=node_id, now=base_ts))

    tasks.sort(key=lambda t: (t.next_run_at is None, t.next_run_at or 0.0, t.title))
    return tasks
