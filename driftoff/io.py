"""Module 1 — logger / importer: raw timestamped logs in, clean integer slot paths out. No Markov math here.

Log format (CSV with a header, or a JSON list of objects)::

    timestamp,state
    2026-01-05 09:00,Deep Work
    2026-01-05 09:12,Quick Check

Each row means "from this time on I am doing *state*". :func:`to_slots` cuts the timeline into fixed
``SLOT_MINUTES`` slots and forward-fills the last reported state into each slot. A gap longer than ``MAX_GAP_HOURS``
between two rows is treated as sleep / away: the path is cut there and no transition is counted across it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from driftoff.config import MAX_GAP_HOURS, SLOT_MINUTES, SLOTS_PER_DAY, STATES
from driftoff.synthetic import simulate

__all__ = [
    "canonical_state",
    "read_log",
    "to_slots",
    "load_paths",
    "append_checkin",
    "write_log",
    "events_from_path",
    "make_preset",
]

COLUMNS = ["timestamp", "state"]
_HEARTBEAT_SLOTS = 12  # presets repeat a long-running state every hour so no stretch looks like a sleep gap


def canonical_state(name, states=STATES):
    """The official spelling of ``name`` (case/whitespace-insensitive), or ``None`` if it is not a known state."""
    key = str(name).strip().casefold()
    return next((s for s in states if s.casefold() == key), None)


def _is_json(src, fmt):
    if fmt:
        return fmt.lower() == "json"
    name = getattr(src, "name", None) if hasattr(src, "read") else src
    return str(name or "").lower().endswith(".json")


def read_log(src, fmt=None, states=STATES):
    """Read a CSV/JSON log from a path or a file-like object (e.g. a Streamlit upload).

    Returns ``(df, issues)``: ``df`` has columns ``timestamp`` (datetime) and ``state`` (official name), sorted by time;
    ``issues`` lists, in plain English, rows that were fixed or skipped. ``fmt`` ("csv"/"json") overrides detection by
    file name. Raises ``ValueError`` if the ``timestamp`` / ``state`` columns are missing.
    """
    if _is_json(src, fmt):
        raw = src.read() if hasattr(src, "read") else Path(src).read_text(encoding="utf-8")
        df = pd.DataFrame(json.loads(raw), dtype=str)
    else:
        df = pd.read_csv(src, dtype=str, skipinitialspace=True)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"the log needs the columns 'timestamp' and 'state' (missing: {', '.join(missing)})")

    issues = []
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["timestamp"], errors="coerce", format="mixed"),
        "state": df["state"].map(lambda s: canonical_state(s, states)),
    })
    bad_time = out["timestamp"].isna()
    if bad_time.any():
        issues.append(f"{int(bad_time.sum())} row(s) with an unreadable time were skipped")
    unknown = out["state"].isna() & ~bad_time
    if unknown.any():
        names = ", ".join(sorted({str(v).strip() for v in df.loc[unknown, "state"]}))
        issues.append(f"{int(unknown.sum())} row(s) with an unknown activity were skipped ({names})")
    out = out[~bad_time & ~unknown]

    if not out["timestamp"].is_monotonic_increasing:
        issues.append("rows were not in time order; they were sorted")
        out = out.sort_values("timestamp", kind="stable")
    dup = out["timestamp"].duplicated(keep="last")
    if dup.any():
        issues.append(f"{int(dup.sum())} row(s) had the same time as a later row; the later one was kept")
    return out[~dup].reset_index(drop=True), issues


def to_slots(df, slot_minutes=SLOT_MINUTES, max_gap_hours=MAX_GAP_HOURS, states=STATES):
    """Turn a clean log (from :func:`read_log`) into a list of integer slot paths, one per session.

    Sessions are split wherever two consecutive rows are more than ``max_gap_hours`` apart. Inside a session the day
    is cut into ``slot_minutes`` slots (aligned to midnight); each slot takes the last state reported in it, and empty
    slots inherit the previous state (forward fill).
    """
    if df.empty:
        return []
    index = {s: k for k, s in enumerate(states)}
    ts = pd.to_datetime(df["timestamp"]).reset_index(drop=True)
    codes = df["state"].map(index).astype(np.int64).reset_index(drop=True)
    session = (ts.diff() > pd.Timedelta(hours=max_gap_hours)).cumsum()
    segments = []
    for _, rows in codes.groupby(session):
        series = pd.Series(rows.to_numpy(), index=ts[rows.index])
        slots = series.resample(f"{slot_minutes}min").last().ffill()
        segments.append(slots.to_numpy(dtype=np.int64))
    return segments


def load_paths(src, fmt=None, slot_minutes=SLOT_MINUTES, max_gap_hours=MAX_GAP_HOURS):
    """:func:`read_log` + :func:`to_slots`: returns ``(segments, issues)``."""
    df, issues = read_log(src, fmt)
    return to_slots(df, slot_minutes, max_gap_hours), issues


def append_checkin(path, state, when=None):
    """Quick check-in: append "from now on I am doing *state*" to a CSV log (created with a header if missing).

    Returns the official state name. Raises ``ValueError`` for an unknown state, without touching the file.
    """
    name = canonical_state(state)
    if name is None:
        raise ValueError(f"unknown activity {state!r}; choose one of: {', '.join(STATES)}")
    when = pd.Timestamp.now() if when is None else pd.Timestamp(when)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        if new:
            f.write("timestamp,state\n")
        f.write(f"{when.floor('s'):%Y-%m-%d %H:%M:%S},{name}\n")
    return name


def write_log(df, path):
    """Write a log DataFrame (``timestamp``, ``state``) as CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(path, index=False, date_format="%Y-%m-%d %H:%M")


def events_from_path(path, start, slot_minutes=SLOT_MINUTES, states=STATES):
    """Compress an integer slot path into check-in rows: one row at each change of state (plus an hourly repeat
    inside long stretches and one at the last slot, so :func:`to_slots` rebuilds exactly the same path)."""
    path = np.asarray(path)
    keep, last = [], None
    for k in range(len(path)):
        if last is None or path[k] != path[k - 1] or k - last >= _HEARTBEAT_SLOTS or k == len(path) - 1:
            keep.append(k)
            last = k
    start = pd.Timestamp(start)
    return pd.DataFrame({
        "timestamp": [start + pd.Timedelta(minutes=slot_minutes * k) for k in keep],
        "state": [states[int(path[k])] for k in keep],
    })


def make_preset(P, n_days=14, seed=0, start="2026-01-05 07:00", slots_per_day=SLOTS_PER_DAY,
                slot_minutes=SLOT_MINUTES):
    """A synthetic check-in log: one simulated waking day per date (starting in Rest), nights left empty."""
    rng = np.random.default_rng(seed)
    first = pd.Timestamp(start)
    rest = STATES.index("Rest")
    days = [events_from_path(simulate(P, slots_per_day, start=rest, rng=rng), first + pd.Timedelta(days=d),
                             slot_minutes)
            for d in range(n_days)]
    return pd.concat(days, ignore_index=True)
