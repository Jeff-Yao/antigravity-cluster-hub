from __future__ import annotations

import re
import time

from cluster_hub.models import JobProgress

_TQDM_RE = re.compile(
    r"(\d{1,3})%\|[^|\n]*\|\s*(\d+)/(\d+)(?:\s*\[[^<\]]+<([^,\]]+))?"
)
_EPOCH_RE = re.compile(r"(?i)\bepoch\s*[:=\s\[]*(\d+)\s*/\s*(\d+)")
_STEP_RE = re.compile(
    r"(?i)(?:\b(?:step|iter|iteration|batch)\s*[:=\s]*|\[)(\d+)\s*/\s*(\d+)\]?"
)
_PERCENT_RE = re.compile(
    r"(?i)(?:progress|done|completed|进度)[^0-9\n]{0,12}(\d{1,3}(?:\.\d+)?)%"
)


def _clamp_pct(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def _fmt_eta_seconds(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _parse_eta_to_seconds(raw: str) -> int | None:
    """Parse tqdm ETA strings like '01:23', '1:02:03', '45s', '2m10s' into seconds."""
    text = (raw or "").strip().lower()
    if not text or text == "?":
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [int(p) for p in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            return max(0, nums[0] * 60 + nums[1])
        if len(nums) == 3:
            return max(0, nums[0] * 3600 + nums[1] * 60 + nums[2])
        return None
    total = 0
    matched = False
    for val, unit in re.findall(r"(\d+)\s*([hms])", text):
        matched = True
        n = int(val)
        if unit == "h":
            total += n * 3600
        elif unit == "m":
            total += n * 60
        else:
            total += n
    return total if matched else None


def _estimate_eta(cur: float, tot: float, started_at: float | None, now: float) -> tuple[str, int | None]:
    if started_at is None or cur <= 0 or tot <= cur:
        return "", None
    elapsed = now - started_at
    if elapsed < 1.0:
        return "", None
    remaining = max(0, int(round(elapsed * (tot - cur) / cur)))
    return _fmt_eta_seconds(remaining), remaining


def parse_progress_from_log(
    log_text: str,
    started_at: float | None = None,
    now: float | None = None,
) -> JobProgress | None:
    """Parse training/batch progress & ETA from the tail of a job log.

    Splits on both ``\\n`` and ``\\r`` to support tqdm carriage-return updates,
    scanning at most the last 40 segments from newest to oldest.
    """
    if not log_text:
        return None
    ts_now = time.time() if now is None else now
    segments = [s.strip() for s in re.split(r"[\r\n]+", log_text) if s.strip()]
    tail = segments[-40:]

    for line in reversed(tail):
        m = _TQDM_RE.search(line)
        if m:
            pct_raw = float(m.group(1))
            cur, tot = int(m.group(2)), int(m.group(3))
            if tot > 0:
                eta_raw = (m.group(4) or "").strip()
                if eta_raw == "?":
                    eta_raw = ""
                rem_sec = _parse_eta_to_seconds(eta_raw) if eta_raw else None
                if eta_raw:
                    eta = eta_raw
                else:
                    eta, rem_sec = _estimate_eta(cur, tot, started_at, ts_now)
                pct = _clamp_pct(pct_raw if pct_raw > 0 or cur == 0 else (100.0 * cur / tot))
                return JobProgress(
                    percent=pct,
                    label=f"{cur}/{tot}",
                    eta=eta,
                    remaining_sec=rem_sec,
                    source="tqdm",
                )

        m = _EPOCH_RE.search(line)
        if m:
            cur, tot = int(m.group(1)), int(m.group(2))
            if tot > 0 and 0 <= cur <= tot:
                eta, rem_sec = _estimate_eta(cur, tot, started_at, ts_now)
                return JobProgress(
                    percent=_clamp_pct(100.0 * cur / tot),
                    label=f"Epoch {cur}/{tot}",
                    eta=eta,
                    remaining_sec=rem_sec,
                    source="epoch",
                )

        m = _STEP_RE.search(line)
        if m:
            cur, tot = int(m.group(1)), int(m.group(2))
            if tot > 1 and 0 <= cur <= tot:
                eta, rem_sec = _estimate_eta(cur, tot, started_at, ts_now)
                return JobProgress(
                    percent=_clamp_pct(100.0 * cur / tot),
                    label=f"Step {cur}/{tot}",
                    eta=eta,
                    remaining_sec=rem_sec,
                    source="step",
                )

        m = _PERCENT_RE.search(line)
        if m:
            pct = _clamp_pct(float(m.group(1)))
            eta, rem_sec = _estimate_eta(pct, 100.0, started_at, ts_now)
            return JobProgress(
                percent=pct,
                label=f"{pct:g}%",
                eta=eta,
                remaining_sec=rem_sec,
                source="percent",
            )

    return None
