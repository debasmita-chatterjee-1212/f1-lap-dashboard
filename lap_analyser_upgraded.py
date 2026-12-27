"""Lap analyser (upgraded): sector deltas, speed traces, throttle/brake/DRS and corners.

(Newer than lap_analyser.py and delta_indicator.py, which are kept separately.)

Compares one lap's sector times against a reference lap and shows, for each
sector, the time difference and a colour:

    PURPLE  - this sector is the fastest anyone set in the whole session
    GREEN   - faster than (or equal to) the reference lap
    RED     - slower than the reference lap

Usage:
    python lap_analyser_upgraded.py --demo
    python lap_analyser_upgraded.py --year 2024 --gp Bahrain --session R \
        --driver VER --lap 20 --ref-driver LEC --ref-lap fastest
    add --chart lines for the time-vs-distance line graph (OpenF1 only)
    add --chart trace for the speed trace, throttle/brake/DRS panels and corner
        analysis (OpenF1 only)
    --corners brake    find corners from the brake and throttle channels
                       (splits chicanes, finds lift-only corners)
    --min-gap M        closest two corners can be, in metres
    --list          show every driver's fastest clean lap, then stop
    --interactive   pick drivers and laps from prompts (type ? to list drivers)
    --fastest       compare both drivers' fastest clean laps

Data sources (--source):
    openf1  (default) free OpenF1 API, 2023 onwards, no account needed
    fastf1  FastF1 library; needs an F1TV login since F1 changed its data API
"""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SECTORS = ["Sector1Time", "Sector2Time", "Sector3Time"]
# Neon colours (same meanings as before: purple = best, green = faster, red = slower)
COLOURS = {"purple": "#b026ff", "green": "#39ff14", "red": "#ff2a4d"}
BG = "#000000"        # night-mode background
LINE = "#0fa83a"      # dark neon green for axes, grid and guide lines
TEXT = "#a8ffb8"      # pale green for readable text
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": LINE, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
    "grid.color": LINE, "legend.facecolor": BG, "legend.edgecolor": LINE,
    "legend.labelcolor": TEXT,
})
ANSI = {"purple": "\033[95m", "green": "\033[92m", "red": "\033[91m"}
RESET = "\033[0m"


def classify(delta, is_session_best):
    """Conditional logic: decide the colour for one sector."""
    if is_session_best:
        return "purple"
    if delta <= 0:
        return "green"
    return "red"


def compare_laps(test_lap, ref_lap, all_laps):
    """Return a table with one row per sector.

    test_lap, ref_lap: pandas Series with Sector1Time..Sector3Time in seconds.
    all_laps: DataFrame of every lap in the session, used for the purple check.
    """
    rows = []
    for i, col in enumerate(SECTORS, start=1):
        test_t, ref_t = test_lap[col], ref_lap[col]
        best = all_laps[col].min()
        delta = test_t - ref_t
        rows.append({
            "sector": f"S{i}",
            "test": test_t,
            "reference": ref_t,
            "delta": delta,
            "status": "faster" if delta <= 0 else "slower",
            "colour": classify(delta, np.isclose(test_t, best)),
        })
    table = pd.DataFrame(rows)
    return table


def print_table(table, test_name, ref_name):
    print(f"\n{test_name} vs reference {ref_name}\n")
    print(f"{'Sector':<8}{'Test':>9}{'Ref':>9}{'Delta':>9}  Result")
    for _, r in table.iterrows():
        tag = "SESSION BEST" if r.colour == "purple" else r.status.upper()
        line = (f"{r.sector:<8}{r.test:>9.3f}{r.reference:>9.3f}"
                f"{r.delta:>+9.3f}  {tag}")
        print(f"{ANSI[r.colour]}{line}{RESET}")
    total = table.delta.sum()
    verdict = "faster" if total <= 0 else "slower"
    print(f"\nTotal lap delta: {total:+.3f}s ({verdict} than reference)")


# ---------- lap traces (elapsed time vs distance) ----------

GRID_DT = 0.05  # seconds between samples after interpolation


def lap_time_of(lap):
    """Official lap time if available, otherwise the sum of the sectors."""
    d = lap.get("lap_duration")
    if d is not None and pd.notna(d):
        return float(d)
    return float(lap[SECTORS].sum())


def fmt_time(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:06.3f}"


Trace = namedtuple("Trace", "t d v ch")  # time (s), distance (m), speed (m/s), channels
LINEAR_CHANNELS = ("throttle", "brake")  # blended between samples (brake: 0 or 100)
CHANNELS = ("throttle", "brake", "drs", "n_gear")


def build_trace(t, speed_ms, lap_time, channels=None):
    """From (time, speed) samples make elapsed-time, distance, speed arrays.

    channels: optional {name: values at the same sample times}, e.g. throttle,
    brake and drs. They are resampled onto the same 0.05 s grid and come back in
    the trace's .ch dict. Throttle and brake are blended between samples; codes
    such as DRS hold their last value.
    """
    grid = np.append(np.arange(0, lap_time, GRID_DT), lap_time)
    v = np.interp(grid, t, speed_ms)
    dist = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(grid))])
    ch = {}
    for name, values in (channels or {}).items():
        values = np.asarray(values, dtype=float)
        if name in LINEAR_CHANNELS:
            ch[name] = np.interp(grid, t, values)
        else:
            idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
            ch[name] = values[idx]
    return Trace(grid, dist, v, ch)


def openf1_trace(lap):
    """Download this lap's car data (speed, throttle, brake, DRS) and build a trace."""
    if pd.isna(lap.get("date_start")):
        raise SystemExit("This lap has no start timestamp, so no trace can be "
                         "built. Pick a different lap.")
    lap_time = lap_time_of(lap)
    start = pd.to_datetime(lap["date_start"], utc=True, format="ISO8601")
    end = start + pd.Timedelta(seconds=lap_time)
    pad = pd.Timedelta(seconds=0.5)

    def stamp(ts):
        return ts.tz_convert("UTC").tz_localize(None).strftime("%Y-%m-%dT%H:%M:%S.%f")

    rows = _openf1_get(
        "car_data",
        {"session_key": int(lap["session_key"]),
         "driver_number": int(lap["driver_number"])},
        raw=[f"date>={stamp(start - pad)}", f"date<={stamp(end + pad)}"])
    if len(rows) < 5:
        raise SystemExit("OpenF1 returned too little speed data for this lap.")
    df = pd.DataFrame(rows)
    t = (pd.to_datetime(df["date"], utc=True, format="ISO8601") - start).dt.total_seconds().to_numpy()
    order = np.argsort(t)
    speed = df["speed"].to_numpy(dtype=float)[order] / 3.6  # km/h -> m/s
    channels = {}
    for name in CHANNELS:
        if name in df and df[name].notna().any():
            channels[name] = (pd.to_numeric(df[name], errors="coerce").fillna(0)
                              .to_numpy(dtype=float)[order])
    return build_trace(t[order], speed, lap_time, channels)


def demo_channels(tr, lap):
    """Made-up throttle, brake and DRS to go with the demo speed trace."""
    accel = np.gradient(tr.v, tr.t)
    brake = np.where(accel < -3.0, 100.0, 0.0)
    throttle = np.where(brake > 0, 0.0, np.clip(70 + 10 * accel, 20, 100))
    shift = (ord(str(lap.get("Driver", "A"))[0]) % 3) * 40.0
    drs = np.where((tr.d > 300 + shift) & (tr.d < 1100 + shift), 12.0, 0.0)
    return {"throttle": throttle, "brake": brake, "drs": drs}


def demo_trace(lap, length=5400.0):
    """Made-up speed trace that matches the lap's sector times (demo only)."""
    n = 600
    s = np.linspace(0, 1, n + 1)
    shape = 60 + 25 * np.sin(6 * np.pi * s) + 10 * np.cos(2 * np.pi * s)  # m/s
    dt = (length / n) / ((shape[1:] + shape[:-1]) / 2)
    sector_of = np.minimum((s[:-1] * 3).astype(int), 2)
    for k, col in enumerate(SECTORS):
        mask = sector_of == k
        dt[mask] *= lap[col] / dt[mask].sum()
    t = np.concatenate([[0], np.cumsum(dt)])
    v = (length / n) / np.append(dt, dt[-1])
    tr = build_trace(t, v, lap_time_of(lap))
    tr.ch.update(demo_channels(tr, lap))
    return tr


def glow_bar(ax, x, heights, width, colours, label=None):
    """Draw slim bars with a soft neon glow behind them."""
    cols = [colours] * len(x) if isinstance(colours, str) else list(colours)
    for lw, alpha in ((12, 0.05), (7, 0.10), (3, 0.22)):
        ax.bar(x, heights, width, facecolor="none", edgecolor=cols,
               linewidth=lw, alpha=alpha)
    return ax.bar(x, heights, width, color=cols, label=label)


def plot_bars(table, test_name, ref_name, test_lap, ref_lap, path=None,
              title=None):
    """Side-by-side bars for the two laps, plus a bar chart of the gaps.

    Top panel: each driver's time in S1, S2, S3 and the whole lap. The faster
    lap's colour is purple and the slower lap's is red.
    Bottom panel: the gap in each sector (test minus reference), coloured by
    the same rule as the terminal table.
    """
    from matplotlib.patches import Patch

    labels = list(table.sector) + ["Lap"]
    test_times = list(table.test) + [lap_time_of(test_lap)]
    ref_times = list(table.reference) + [lap_time_of(ref_lap)]
    deltas = list(table.delta) + [test_times[-1] - ref_times[-1]]
    colours = list(table.colour) + ["green" if deltas[-1] <= 0 else "red"]

    test_faster = test_times[-1] <= ref_times[-1]
    test_col = COLOURS["purple"] if test_faster else COLOURS["red"]
    ref_col = COLOURS["red"] if test_faster else COLOURS["purple"]

    x = np.arange(len(labels))
    w = 0.2
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [3, 2]})

    b1 = glow_bar(ax, x - w / 2 - 0.01, test_times, w, test_col,
                  label=f"{test_name}   {fmt_time(test_times[-1])}")
    b2 = glow_bar(ax, x + w / 2 + 0.01, ref_times, w, ref_col,
                  label=f"{ref_name}   {fmt_time(ref_times[-1])}")
    for bars_, vals in ((b1, test_times), (b2, ref_times)):
        for bar, v in zip(bars_, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Time (s)")
    ax.set_title(title or "Lap comparison")
    ax.margins(y=0.12)
    ax.legend(loc="upper left")

    bars2 = glow_bar(ax2, x, deltas, 0.28, [COLOURS[c] for c in colours])
    ax2.axhline(0, color=LINE, linewidth=0.8)
    ax2.margins(y=0.3)
    span = max(abs(v) for v in deltas) or 0.1
    for bar, v in zip(bars2, deltas):
        off = 0.04 * span if v >= 0 else -0.04 * span
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.3f}s",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Gap to reference (s)\n(negative = faster)")
    ax2.legend(handles=[Patch(color=COLOURS["purple"], label="Session-best sector"),
                        Patch(color=COLOURS["green"], label="Faster than reference"),
                        Patch(color=COLOURS["red"], label="Slower than reference")],
               loc="best", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_lap_traces(entries, path=None, title=None):
    """Line chart of elapsed time vs distance for two laps, plus a delta panel.

    entries: [(name, lap_row, (time_array, distance_array)), ...] with the
    test lap first and the reference lap second. The faster lap is purple,
    the slower one red.
    """
    length = np.mean([tr[1][-1] for _, _, tr in entries])
    laps = []
    for name, lap, tr in entries:
        t, d = tr[0], tr[1]
        laps.append({"name": name, "lap": lap, "t": t,
                     "d": d * length / d[-1],  # align the finish lines
                     "time": lap_time_of(lap)})
    fastest = min(laps, key=lambda x: x["time"])
    for x in laps:
        x["colour"] = COLOURS["purple"] if x is fastest else COLOURS["red"]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for x in laps:
        ax.plot(x["d"], x["t"], color=x["colour"], linewidth=2,
                label=f"{x['name']}   {fmt_time(x['time'])}")
    ax.set_ylabel("Elapsed lap time (s)")
    ax.set_title(title or "Lap comparison", pad=24)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # delta panel: test minus reference at the same distance
    grid = np.linspace(0, length, 800)
    delta = np.interp(grid, laps[0]["d"], laps[0]["t"]) - \
        np.interp(grid, laps[1]["d"], laps[1]["t"])
    ax2.axhline(0, color=LINE, linewidth=0.8)
    ax2.fill_between(grid, delta, 0, where=delta <= 0, interpolate=True,
                     color=COLOURS["green"], alpha=0.8)
    ax2.fill_between(grid, delta, 0, where=delta > 0, interpolate=True,
                     color=COLOURS["red"], alpha=0.8)
    ax2.set_ylabel("Gap (s)\n(+ = test slower)")
    ax2.set_xlabel("Distance along lap (m)")
    ax2.grid(alpha=0.3)

    # sector boundaries, taken from the faster lap
    edges = np.cumsum([0] + [fastest["lap"][c] for c in SECTORS])
    pos = np.interp(edges, fastest["t"], fastest["d"])
    for p in pos[1:-1]:
        ax.axvline(p, color=LINE, linestyle="--", linewidth=0.8)
        ax2.axvline(p, color=LINE, linestyle="--", linewidth=0.8)
    for i in range(3):
        ax.text((pos[i] + pos[i + 1]) / 2, 1.01, f"S{i + 1}", ha="center",
                transform=ax.get_xaxis_transform())
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- speed trace and corner analysis ----------

MIN_GAP_FLOOR = 40.0       # speed method: ~20 m speed samples cannot separate closer corners
BRAKE_MERGE_FLOOR = 20.0   # brake method: smallest merge distance
NOISE_M = {"speed": 15.0, "brake": 25.0}  # position gaps smaller than this mean little
FULL_THROTTLE = 95.0       # % throttle that counts as "back on the power"


def _runs(mask):
    """[(first, last), ...] index ranges where a boolean array is True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def _merge_runs(runs, gap_n):
    """Join runs that are separated by fewer than gap_n samples."""
    out = []
    for a, b in runs:
        if out and a - out[-1][1] - 1 < gap_n:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _common_grid(test_tr, ref_tr, step):
    """Put both laps on one distance grid: speed, time gap and car channels."""
    t1, d1, v1 = test_tr[0], test_tr[1], test_tr[2]
    t2, d2, v2 = ref_tr[0], ref_tr[1], ref_tr[2]
    length = (d1[-1] + d2[-1]) / 2
    d1, d2 = d1 * length / d1[-1], d2 * length / d2[-1]
    grid = np.arange(0, length, step)
    out = {"grid": grid, "length": length,
           "s_test": np.interp(grid, d1, v1 * 3.6),   # km/h
           "s_ref": np.interp(grid, d2, v2 * 3.6),
           "gap": np.interp(grid, d1, t1) - np.interp(grid, d2, t2)}  # + = test behind
    ch = {}
    for tag, tr, d in (("test", test_tr, d1), ("ref", ref_tr, d2)):
        chans = tr[3] if len(tr) > 3 else {}
        for name, key in (("throttle", "thr"), ("brake", "brk"), ("drs", "drs")):
            if name not in chans:
                continue
            if name in LINEAR_CHANNELS:
                ch[f"{key}_{tag}"] = np.interp(grid, d, chans[name])
            else:
                idx = np.clip(np.searchsorted(d, grid, side="right") - 1, 0, len(d) - 1)
                ch[f"{key}_{tag}"] = chans[name][idx]
    out["ch"] = ch
    return out


def _throttle_points(corners, grid, ch, step, reach_m=300.0):
    """Add where each lap is first back at full throttle after the apex."""
    if "thr_test" not in ch or "thr_ref" not in ch:
        return
    for k, c in enumerate(corners):
        ap = int(round(c["apex_m"] / step))
        nxt = int(round(corners[k + 1]["start_m"] / step)) if k + 1 < len(corners) else len(grid)
        hi = min(ap + int(reach_m / step), nxt - 1, len(grid) - 1)
        for key, arr in (("throttle_test_m", ch["thr_test"]),
                         ("throttle_ref_m", ch["thr_ref"])):
            idx = np.flatnonzero(arr[ap:hi + 1] >= FULL_THROTTLE)
            c[key] = float(grid[ap + idx[0]]) if idx.size else float("nan")


def analyse_corners(test_tr, ref_tr, min_drop=30.0, exit_m=150.0, step=5.0,
                    min_gap=150.0):
    """Find corners from dips in speed and compare how each lap takes them.

    test_tr, ref_tr: traces from build_trace (time, distance, speed in m/s, channels).
    A corner is a dip in speed at least min_drop km/h deep, and two corners must
    be at least min_gap metres apart (lower it to split chicanes and linked
    corners; below about 40 m the speed samples cannot tell them apart).
    For each corner:
      brake point - where the speed leaves its top-speed plateau before the dip
      apex speed  - the lowest speed near the dip
      exit speed  - speed exit_m metres after the apex
      time change - how much the gap between the laps grew (+) or shrank (-)
                    from the earlier brake point to the end of the exit zone
    Dips shallower than about 8-10 km/h cannot be seen; use analyse_corners_brake
    for those. Distances come from integrating speed, so they are estimates.
    """
    from scipy.signal import find_peaks

    base = _common_grid(test_tr, ref_tr, step)
    grid, s1, s2, gap = base["grid"], base["s_test"], base["s_ref"], base["gap"]

    min_gap = max(min_gap, MIN_GAP_FLOOR)
    gap_n = max(1, int(min_gap / step))
    smooth = np.convolve((s1 + s2) / 2, np.ones(7) / 7, mode="same")
    apexes, _ = find_peaks(-smooth, prominence=min_drop, distance=gap_n)
    half = max(2, min(8, gap_n // 2 - 1))  # apex search window, 8 samples = 40 m

    def brake_index(speed, lo, apex):
        window = speed[lo:apex + 1]
        plateau = np.nonzero(window >= window.max() - 2.0)[0]
        return lo + int(plateau[-1])  # last point still near top speed

    exit_n = int(exit_m / step)
    raw = []
    for k, ap in enumerate(apexes):
        lo = int(apexes[k - 1]) if k else 0
        b1, b2 = brake_index(s1, lo, ap), brake_index(s2, lo, ap)
        raw.append((ap, b1, b2, min(ap + exit_n, len(grid) - 1)))

    corners = []
    for k, (ap, b1, b2, ex) in enumerate(raw):
        start = min(b1, b2)
        if k + 1 < len(raw):  # do not run into the next corner's braking zone
            ex = max(min(ex, min(raw[k + 1][1], raw[k + 1][2]) - 1), ap)
        near = slice(max(ap - half, 0), ap + half + 1)  # about +/-40 m (less if linked)
        corners.append({
            "corner": f"C{k + 1}", "kind": "speed",
            "apex_m": float(grid[ap]),
            "start_m": float(grid[start]), "end_m": float(grid[ex]),
            "brake_test_m": float(grid[b1]), "brake_ref_m": float(grid[b2]),
            "apex_test": float(s1[near].min()), "apex_ref": float(s2[near].min()),
            "exit_test": float(s1[ex]), "exit_ref": float(s2[ex]),
            "time_change": float(gap[ex] - gap[start]),
        })
    _throttle_points(corners, grid, base["ch"], step)
    base.update(corners=corners, method="speed")
    return base


def analyse_corners_brake(test_tr, ref_tr, merge_m=40.0, lift_pct=90.0,
                          exit_m=150.0, step=5.0):
    """Find corners from the brake and throttle channels instead of speed dips.

    Every braking zone is a corner, so a chicane with two separate braking zones
    is two corners with no speed threshold to tune. Brake zones closer than
    merge_m metres are joined (a brief release inside one zone). Corners taken
    without braking show up as 'lift' corners: a stretch where either car's
    throttle falls below lift_pct that is not part of a braking zone's approach
    or exit (250 m either side).
    The braking point is the first moment each lap's brake channel reads on, and
    'full throttle' is the first sample after the apex at 95% throttle or more.
    Raises ValueError if the traces carry no brake data.
    """
    base = _common_grid(test_tr, ref_tr, step)
    ch = base["ch"]
    if "brk_test" not in ch or "brk_ref" not in ch:
        raise ValueError("no brake data")
    grid, s1, s2, gap = base["grid"], base["s_test"], base["s_ref"], base["gap"]
    n = len(grid)
    b1, b2 = ch["brk_test"] >= 50, ch["brk_ref"] >= 50
    merge_n = max(int(max(merge_m, BRAKE_MERGE_FLOOR) / step), 1)

    events = [(a, b, "brake") for a, b in _merge_runs(_runs(b1 | b2), merge_n)
              if b - a + 1 >= 2]
    if "thr_test" in ch and "thr_ref" in ch:
        lift = (ch["thr_test"] < lift_pct) | (ch["thr_ref"] < lift_pct)
        reach = int(250 / step)
        for a, b in _merge_runs(_runs(lift), merge_n):
            if b - a + 1 < int(25 / step):
                continue  # too short to be a real lift
            if any(a <= e1 + reach and b >= e0 - reach for e0, e1, _ in events):
                continue  # part of a braking zone's approach or exit
            events.append((a, b, "lift"))
    events.sort()

    smooth = np.convolve((s1 + s2) / 2, np.ones(7) / 7, mode="same")
    exit_n, half = int(exit_m / step), 8

    def first_on(mask, i0, i1):
        idx = np.flatnonzero(mask[i0:i1 + 1])
        return float(grid[i0 + idx[0]]) if idx.size else float("nan")

    corners = []
    for k, (i0, i1, kind) in enumerate(events):
        nxt = events[k + 1][0] if k + 1 < len(events) else n
        prev_end = events[k - 1][1] if k else -1
        hi = min(i1 + (12 if kind == "brake" else 0), nxt - 1, n - 1)
        ap = i0 + int(np.argmin(smooth[i0:hi + 1]))
        ex = max(min(ap + exit_n, nxt - 1, n - 1), ap)
        near = slice(max(ap - half, prev_end + 1, 0), min(ap + half, nxt - 1) + 1)
        corners.append({
            "corner": f"C{k + 1}", "kind": kind,
            "apex_m": float(grid[ap]),
            "start_m": float(grid[i0]), "end_m": float(grid[ex]),
            "brake_test_m": first_on(b1, i0, i1), "brake_ref_m": first_on(b2, i0, i1),
            "apex_test": float(s1[near].min()), "apex_ref": float(s2[near].min()),
            "exit_test": float(s1[ex]), "exit_ref": float(s2[ex]),
            "time_change": float(gap[ex] - gap[i0]),
        })
    _throttle_points(corners, grid, ch, step)
    base.update(corners=corners, method="brake")
    return base


def analyse_drs(analysis, step=5.0, merge_m=60.0, min_zone_m=50.0):
    """DRS zones (channel value 10, 12 or 14 = open) and what happened to the gap."""
    ch = analysis["ch"]
    if "drs_test" not in ch or "drs_ref" not in ch:
        return []
    grid, gap = analysis["grid"], analysis["gap"]
    on1, on2 = ch["drs_test"] >= 10, ch["drs_ref"] >= 10
    zones = []
    for a, b in _merge_runs(_runs(on1 | on2), max(int(merge_m / step), 1)):
        if (b - a + 1) * step < min_zone_m:
            continue
        end = min(b + 1, len(grid) - 1)
        zones.append({
            "zone": f"D{len(zones) + 1}",
            "start_m": float(grid[a]), "end_m": float(grid[end]),
            "test_open_m": float(on1[a:b + 1].sum() * step),
            "ref_open_m": float(on2[a:b + 1].sum() * step),
            "time_change": float(gap[end] - gap[a]),
        })
    return zones


def _compare_m(test_m, ref_m, noise, none_msg):
    """'25 m later' style text from two positions along the lap (NaN = never)."""
    if np.isnan(test_m) and np.isnan(ref_m):
        return none_msg
    if np.isnan(test_m):
        return "test: never"
    if np.isnan(ref_m):
        return "ref: never"
    diff = test_m - ref_m  # + = test is further along the lap = later
    if abs(diff) < noise:
        return "about the same"
    return f"{abs(diff):.0f} m {'later' if diff > 0 else 'earlier'}"


def print_corners(analysis):
    """Terminal table: where the test lap gains (green) or loses (red) time."""
    rows = analysis["corners"]
    method = analysis.get("method", "speed")
    if not rows:
        print("\nNo corners found; try a smaller --min-drop or --corners brake."
              if method == "speed" else "\nNo braking zones or lifts found.")
        return
    noise = NOISE_M[method]
    has_thr = any("throttle_test_m" in c for c in rows)
    has_lift = any(c.get("kind") == "lift" for c in rows)
    head = f"{'Corner':<7}" + (f"{'Type':<6}" if has_lift else "")
    head += f"{'At (m)':>7}  {'Braking point':<19}{'Apex km/h':>10}{'Exit km/h':>10}"
    head += (f"  {'Full throttle':<16}" if has_thr else "") + f"{'Time':>9}"
    print("\n" + head)
    for c in rows:
        line = f"{c['corner']:<7}" + (f"{c.get('kind', ''):<6}" if has_lift else "")
        brake = _compare_m(c["brake_test_m"], c["brake_ref_m"], noise,
                           "no braking")
        line += f"{c['apex_m']:>7.0f}  {brake:<19}"
        line += (f"{c['apex_test'] - c['apex_ref']:>+10.1f}"
                 f"{c['exit_test'] - c['exit_ref']:>+10.1f}")
        if has_thr:
            thr = _compare_m(c.get("throttle_test_m", float("nan")),
                             c.get("throttle_ref_m", float("nan")), noise, "-")
            line += f"  {thr:<16}"
        line += f"{c['time_change']:>+8.3f}s"
        print(f"{ANSI['green' if c['time_change'] <= 0 else 'red']}{line}{RESET}")
    in_corners = sum(c["time_change"] for c in rows)
    total = float(analysis["gap"][-1])
    print(f"\nIn the corner zones: {in_corners:+.3f}s | "
          f"everywhere else (mostly straights): {total - in_corners:+.3f}s | "
          f"whole lap: {total:+.3f}s")
    if method == "brake":
        print("(Corners from the brake and throttle channels. Braking point = when "
              "the brake channel first reads on; full throttle = first sample after "
              f"the apex at {FULL_THROTTLE:.0f}%+; apex, exit and time columns are "
              "test minus reference. Negative = test lap better.)")
        print(f"(The car data arrives about 3.7 times a second, roughly 20 m at speed, "
              f"so treat position gaps under about {noise:.0f} m and 2-3 km/h as noise.)")
    else:
        print("(Braking point = where speed leaves its top plateau; apex, exit and "
              "time columns are test minus reference. Negative = test lap better.)")
        print("(Distances come from integrated speed samples, so treat gaps under "
              f"about {noise:.0f} m and 2-3 km/h as noise. C1, C2... are not "
              "official turn numbers.)")
    if has_lift:
        print("(Type 'lift' = taken without braking, found from throttle lifts "
              "(experimental). Shown with * on the chart.)")
    linked = [(a["corner"], b["corner"]) for a, b in zip(rows, rows[1:])
              if b["apex_m"] - a["apex_m"] < 150]
    if linked:
        pairs = ", ".join(f"{a}/{b}" for a, b in linked)
        print(f"(Linked corners: {pairs}. The time is split at the point where the "
              "second one starts.)")


def print_drs(zones, names):
    """Terminal table of DRS zones and the gap change inside each."""
    if not zones:
        return
    print("\nDRS zones (open = DRS channel 10, 12 or 14)")
    print(f"{'Zone':<6}{'From-to (m)':<15}{'DRS open on':<18}{'Time change':>12}")
    only = {0: 0.0, 1: 0.0}
    for z in zones:
        a, b = z["test_open_m"] >= 25, z["ref_open_m"] >= 25
        who = (f"{names[0]} and {names[1]}" if a and b else
               f"{names[0]} only" if a else f"{names[1]} only" if b else "briefly")
        if a and not b:
            only[0] += z["time_change"]
        if b and not a:
            only[1] += z["time_change"]
        print(f"{z['zone']:<6}{z['start_m']:>5.0f}-{z['end_m']:<9.0f}{who:<18}"
              f"{z['time_change']:>+11.3f}s")
    for i, j in ((0, 1), (1, 0)):
        if abs(only[i]) >= 0.05:
            print(f"(In zones where only {names[i]} had DRS open the gap moved "
                  f"{only[i]:+.2f}s. That is a DRS effect, not driving. A slipstream "
                  "(tow) also helps and cannot be seen in this data.)")
            break


def _strip(ax, grid, mask, y, colour, step=5.0):
    """A thin bar for every stretch where a channel is on."""
    ax.broken_barh([(grid[a], (b - a + 1) * step) for a, b in _runs(mask)],
                   (y, 0.7), facecolors=colour)


def plot_speed_trace(analysis, names, lap_times, path=None, title=None):
    """Speed trace, throttle, brake/DRS strips, the running gap and time won/lost."""
    grid, s1, s2, gap = (analysis[k] for k in ("grid", "s_test", "s_ref", "gap"))
    ch = analysis.get("ch", {})
    pedals = all(k in ch for k in ("thr_test", "thr_ref", "brk_test", "brk_ref"))
    has_drs = "drs_test" in ch and "drs_ref" in ch
    test_faster = lap_times[0] <= lap_times[1]
    cols = (COLOURS["purple"] if test_faster else COLOURS["red"],
            COLOURS["red"] if test_faster else COLOURS["purple"])
    short = [n.split()[0] for n in names]
    corners = analysis["corners"]

    panels = ["speed"] + (["throttle", "strip"] if pedals else []) + ["gap", "corner"]
    ratios = {"speed": 3, "throttle": 1.1, "strip": 1.0 if has_drs else 0.7,
              "gap": 1.3, "corner": 1.3}
    fig, axs = plt.subplots(
        len(panels), 1, figsize=(10, 11.5 if pedals else 8.5), sharex=True,
        gridspec_kw={"height_ratios": [ratios[p] for p in panels]})
    A = dict(zip(panels, axs))
    ax = A["speed"]

    ax.plot(grid, s1, color=cols[0], linewidth=1.8,
            label=f"{names[0]}   {fmt_time(lap_times[0])}")
    ax.plot(grid, s2, color=cols[1], linewidth=1.8,
            label=f"{names[1]}   {fmt_time(lap_times[1])}")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(title or "Speed trace", pad=34)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    prev_x, high = -1e9, False
    for c in corners:
        for a_ in axs:
            a_.axvline(c["apex_m"], color=LINE, linestyle=":", linewidth=0.8)
        high = (not high) if c["apex_m"] - prev_x < 250 else False  # stagger neighbours
        prev_x = c["apex_m"]
        ax.text(c["apex_m"], 1.05 if high else 1.01,
                c["corner"] + ("*" if c.get("kind") == "lift" else ""),
                ha="center", fontsize=8, transform=ax.get_xaxis_transform())

    if pedals:
        t = A["throttle"]
        t.plot(grid, ch["thr_test"], color=cols[0], linewidth=1.3)
        t.plot(grid, ch["thr_ref"], color=cols[1], linewidth=1.3)
        t.set_ylim(-5, 105)
        t.set_ylabel("Throttle (%)")
        t.grid(alpha=0.3)

        s = A["strip"]
        rows = [(f"{short[0]} brake", ch["brk_test"] >= 50, cols[0]),
                (f"{short[1]} brake", ch["brk_ref"] >= 50, cols[1])]
        if has_drs:
            rows += [(f"{short[0]} DRS", ch["drs_test"] >= 10, cols[0]),
                     (f"{short[1]} DRS", ch["drs_ref"] >= 10, cols[1])]
        n_rows, ticks, labels = len(rows), [], []
        for r, (label, mask, colour) in enumerate(rows):
            y = (n_rows - 1 - r) + (0.4 if has_drs and r < 2 else 0.0)
            _strip(s, grid, mask, y, colour)
            ticks.append(y + 0.35)
            labels.append(label)
        s.set_yticks(ticks)
        s.set_yticklabels(labels, fontsize=7)
        s.set_ylim(-0.3, max(ticks) + 0.8)
        s.set_ylabel("Brake / DRS" if has_drs else "Brake")
        s.grid(alpha=0.3, axis="x")

    ax2 = A["gap"]
    ax2.axhline(0, color=LINE, linewidth=0.8)
    ax2.fill_between(grid, gap, 0, where=gap <= 0, interpolate=True,
                     color=COLOURS["green"], alpha=0.8)
    ax2.fill_between(grid, gap, 0, where=gap > 0, interpolate=True,
                     color=COLOURS["red"], alpha=0.8)
    ax2.set_ylabel("Gap (s)\n(+ = test behind)")
    ax2.grid(alpha=0.3)

    ax3 = A["corner"]
    if corners:
        x = [c["apex_m"] for c in corners]
        h = [c["time_change"] for c in corners]
        w = [max((c["end_m"] - c["start_m"]) * 0.7, 20) for c in corners]
        glow_bar(ax3, x, h, w, [COLOURS["green" if v <= 0 else "red"] for v in h])
        span = max(abs(v) for v in h) or 0.05
        prev_x, high = -1e9, False
        for xi, v in zip(x, h):
            high = (not high) if xi - prev_x < 250 else False  # stagger neighbours
            prev_x = xi
            off = (0.06 + (0.22 if high else 0.0)) * span
            ax3.text(xi, v + (off if v >= 0 else -off),
                     f"{v:+.2f}", ha="center", fontsize=8,
                     va="bottom" if v >= 0 else "top")
        ax3.margins(y=0.5)
    ax3.axhline(0, color=LINE, linewidth=0.8)
    ax3.set_ylabel("Time won/lost\nper corner (s)")
    ax3.set_xlabel("Distance along lap (m)")
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- data sources ----------

def demo_data(seed=1):
    """Fake session so you can test without internet or FastF1."""
    rng = np.random.default_rng(seed)
    base = np.array([28.0, 38.5, 22.0])
    drivers = ["AAA", "BBB", "CCC", "DDD"]
    rows = []
    for d_idx, drv in enumerate(drivers):
        pace = base + d_idx * 0.05
        for lap in range(1, 21):
            s = pace + rng.normal(0, 0.12, 3) + lap * 0.004
            rows.append({"Driver": drv, "LapNumber": lap,
                         "Sector1Time": s[0], "Sector2Time": s[1],
                         "Sector3Time": s[2],
                         "IsPitOut": lap in (1, 13),  # lap 12 becomes an in-lap
                         "Compound": "MEDIUM" if lap <= 12 else "HARD",
                         "TyreAge": lap if lap <= 12 else lap - 12})
    df = pd.DataFrame(rows)
    # Give BBB lap 10 a standout sector 3 so the demo shows a purple sector.
    df.loc[(df.Driver == "BBB") & (df.LapNumber == 10), "Sector3Time"] = \
        df.Sector3Time.min() - 0.05
    return mark_in_laps(df)


def load_fastf1(year, gp, session_name):
    """Load a session and return laps with sector times in seconds."""
    import fastf1
    fastf1.Cache.enable_cache("cache")  # create a folder called 'cache' first
    session = fastf1.get_session(year, gp, session_name)
    session.load(telemetry=False, weather=False, messages=False)
    laps = session.laps.copy()
    laps = laps.dropna(subset=SECTORS)  # laps missing a sector time
    for col in SECTORS:
        laps[col] = laps[col].dt.total_seconds()
    return laps


OPENF1_URL = "https://api.openf1.org/v1"
SESSION_NAMES = {"R": "Race", "Q": "Qualifying", "S": "Sprint"}


DEFAULT_MAX_AGE = None   # None = keep cached answers forever; 0 = fetch everything fresh (used by "refresh")


def _openf1_get(endpoint, params, cache_dir="cache", raw=(), max_age=None):
    """GET one OpenF1 endpoint, with a small on-disk cache and retry on 429.

    raw: extra filters written as plain strings, e.g. "date>=2024-03-02T15:00:00",
    because OpenF1 expects operators like >= to be left unencoded.
    max_age: seconds; a cached answer older than this is fetched again (default: keep forever,
    which is right for finished sessions).
    """
    if max_age is None:
        max_age = DEFAULT_MAX_AGE
    query = "&".join([urllib.parse.urlencode(params), *raw]).strip("&")
    key = hashlib.md5(f"{endpoint}?{query}".encode()).hexdigest()
    path = os.path.join(cache_dir, f"openf1_{endpoint}_{key}.json")
    if os.path.exists(path) and (max_age is None or time.time() - os.path.getmtime(path) < max_age):
        with open(path) as f:
            return json.load(f)
    url = f"{OPENF1_URL}/{endpoint}?{query}"
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": "f1-lap-dashboard (personal portfolio project)"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt < 3:  # rate limited: wait and retry
                time.sleep(2 * (attempt + 1))
                continue
            raise
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    time.sleep(0.5)  # stay well inside the free-tier rate limit
    return data


def load_openf1(year=None, gp=None, session_code=None, session_key=None):
    """Load a session from OpenF1; return laps with sector times in seconds.

    Either name the session (year, gp, session_code) or give its OpenF1 session_key,
    which is exact when two circuits could match the same name (for example Monza and Imola).
    """
    if session_key is not None:
        found = _openf1_get("sessions", {"session_key": int(session_key)})
        if not found:
            raise SystemExit(f"OpenF1 has no session with key {session_key}.")
        match = [found[0]]
        name, year = match[0].get("session_name", "?"), match[0].get("year", year)
    else:
        name = SESSION_NAMES.get(session_code.upper(), session_code)
        sessions = _openf1_get("sessions", {"year": year, "session_name": name})
        fields = ("country_name", "location", "circuit_short_name")
        match = [s for s in sessions
                 if gp.lower() in " ".join(str(s.get(k, "")) for k in fields).lower()]
        if not match:
            places = sorted({s.get("country_name", "?") for s in sessions})
            raise SystemExit(f"No {name} session found for '{gp}' in {year}. "
                             f"Try one of: {', '.join(places)}")
    key = match[0]["session_key"]
    print(f"Using OpenF1 session {key}: {match[0].get('country_name')} "
          f"{match[0].get('session_name')} {year}")
    acronym = {d["driver_number"]: d.get("name_acronym") or str(d["driver_number"])
               for d in _openf1_get("drivers", {"session_key": key})}
    laps = pd.DataFrame(_openf1_get("laps", {"session_key": key}))
    if laps.empty or "driver_number" not in laps:
        raise SystemExit("OpenF1 has no lap data for this session (it may not have run yet).")
    laps = laps.rename(columns={"duration_sector_1": "Sector1Time",
                                "duration_sector_2": "Sector2Time",
                                "duration_sector_3": "Sector3Time",
                                "lap_number": "LapNumber"})
    laps["Driver"] = laps["driver_number"].map(acronym)
    if "is_pit_out_lap" not in laps:
        laps["is_pit_out_lap"] = False
    laps["IsPitOut"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    laps = mark_in_laps(laps)  # before dropping laps, so the flags stay correct
    laps = add_tyre_info(laps, key)
    return laps.dropna(subset=SECTORS + ["Driver"]).reset_index(drop=True)


def mark_in_laps(laps):
    """A lap is an in-lap if the same driver's next lap is a pit out-lap."""
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    laps["IsInLap"] = (laps.groupby("Driver")["IsPitOut"]
                       .shift(-1, fill_value=False).astype(bool))
    return laps.reset_index(drop=True)


def add_tyre_info(laps, session_key):
    """Attach tyre compound and tyre age (in laps) to every lap."""
    laps["Compound"] = None
    laps["TyreAge"] = np.nan
    try:
        stints = pd.DataFrame(_openf1_get("stints", {"session_key": session_key}))
        st = stints[["driver_number", "compound", "lap_start", "lap_end",
                     "tyre_age_at_start"]].copy()
    except (KeyError, urllib.error.URLError, ValueError) as err:
        print(f"Note: tyre data unavailable ({err}); continuing without it.")
        return laps
    st["lap_end"] = st["lap_end"].fillna(10 ** 6)  # last stint has no end lap
    base = laps[["driver_number", "LapNumber"]].assign(_i=laps.index)
    m = base.merge(st, on="driver_number")
    m = m[(m.LapNumber >= m.lap_start) & (m.LapNumber <= m.lap_end)]
    m = m.drop_duplicates("_i").set_index("_i")
    laps["Compound"] = m["compound"]
    laps["TyreAge"] = m["tyre_age_at_start"] + (m["LapNumber"] - m["lap_start"])
    return laps


# ---------- lap filtering, tyre labels, listing, CSV ----------

def prepare(laps):
    """Add a LapTotal column: official lap time, else the sum of the sectors."""
    laps = laps.copy()
    total = laps[SECTORS].sum(axis=1)
    laps["LapTotal"] = laps["lap_duration"].fillna(total) \
        if "lap_duration" in laps else total
    return laps


def clean_laps(laps):
    """Keep laps that are fair to treat as 'session best' or 'fastest lap'.

    Removes pit out-laps and in-laps, and any lap with a sector under 85% of
    that sector's median, which is a timing glitch rather than real pace.
    (Slow laps can't win a best-sector test anyway; this mostly guards against
    bad data, and keeps non-representative laps out of 'fastest'.)
    """
    valid = laps
    pit = 0
    for col in ("IsPitOut", "IsInLap"):
        if col in valid:
            pit_rows = valid[col].astype(bool)
            pit += int(pit_rows.sum())
            valid = valid[~pit_rows]
    med = valid[SECTORS].median()
    ok = (valid[SECTORS] >= 0.85 * med).all(axis=1)
    glitches = int((~ok).sum())
    valid = valid[ok]
    print(f"Lap filter: kept {len(valid)} of {len(laps)} laps "
          f"(removed {pit} pit-lane laps, {glitches} implausibly fast).")
    return valid


def tyre_label(lap):
    """' (Hard, 12 laps old)' if tyre info exists, otherwise an empty string."""
    compound = lap.get("Compound")
    if compound is None or pd.isna(compound):
        return ""
    text = str(compound).title()
    age = lap.get("TyreAge")
    if age is not None and pd.notna(age):
        n = int(age)
        text += f", {n} lap{'' if n == 1 else 's'} old"
    return f" ({text})"


def lap_warnings(lap, name, valid):
    """Tell the user when a chosen lap is unlikely to be a fair comparison."""
    notes = []
    if lap.get("IsPitOut", False):
        notes.append("it is a pit out-lap")
    if lap.get("IsInLap", False):
        notes.append("it is a pit in-lap")
    best = valid[valid.Driver == lap["Driver"]]["LapTotal"].min()
    if pd.notna(best) and lap["LapTotal"] > 1.07 * best:
        notes.append("it is over 7% slower than this driver's best clean lap "
                     "(traffic, safety car or a problem?)")
    for note in notes:
        print(f"Warning: {name} may not be a fair comparison: {note}.")


def list_drivers(laps, valid):
    """Print each driver's fastest clean lap, quickest first."""
    rows = []
    for drv, g in valid.groupby("Driver"):
        best = g.loc[g.LapTotal.idxmin()]
        rows.append((drv, int((laps.Driver == drv).sum()), int(best.LapNumber),
                     float(best.LapTotal), tyre_label(best)))
    rows.sort(key=lambda r: r[3])
    print(f"\n{'Driver':<8}{'Laps':>5}  {'Fastest':>8}  {'Lap':>4}  Tyre")
    for drv, n, lap_no, t, tyre in rows:
        print(f"{drv:<8}{n:>5}  {fmt_time(t):>8}  {lap_no:>4} {tyre}")
    print()


def ask_driver(prompt, laps, valid):
    """Ask for a driver code. Type ? to see the driver list."""
    codes = set(laps.Driver)
    while True:
        answer = input(f"{prompt} (? for list): ").strip().upper()
        if answer == "?":
            list_drivers(laps, valid)
        elif answer in codes:
            return answer
        else:
            print(f"  '{answer}' not found. Choose from: {', '.join(sorted(codes))}")


def ask_lap(prompt, laps, driver):
    """Ask for a lap number (or 'fastest') that exists for this driver."""
    mine = set(laps[laps.Driver == driver].LapNumber.astype(int))
    while True:
        answer = input(f"{prompt}: ").strip().lower()
        if answer == "fastest":
            return answer
        if answer.isdigit() and int(answer) in mine:
            return answer
        print(f"  Enter 'fastest' or a lap number from {min(mine)} to {max(mine)} "
              f"that {driver} completed with all three sector times.")


def results_table(table, test_name, ref_name, test, ref):
    """Sector rows plus a whole-lap row, ready to save as CSV."""
    out = table.rename(columns={"sector": "segment", "test": "test_time",
                                "reference": "ref_time"})
    t, r = lap_time_of(test), lap_time_of(ref)
    lap_row = {"segment": "Lap", "test_time": t, "ref_time": r, "delta": t - r,
               "status": "faster" if t <= r else "slower",
               "colour": "green" if t <= r else "red"}
    out = pd.concat([out, pd.DataFrame([lap_row])], ignore_index=True)
    out.insert(0, "test_lap", test_name)
    out.insert(1, "reference_lap", ref_name)
    return out.round(3)


def pick_lap(laps, driver, lap, valid):
    mine = laps[laps.Driver == driver]
    if mine.empty:
        raise SystemExit(f"No laps found for driver '{driver}'. Available: "
                         f"{', '.join(sorted(laps.Driver.unique()))}")
    if lap == "fastest":
        pool = valid[valid.Driver == driver]
        if pool.empty:
            pool = mine
        return pool.loc[pool.LapTotal.idxmin()]
    row = mine[mine.LapNumber == int(lap)]
    if row.empty:
        raise SystemExit(f"{driver} has no usable lap {lap} (laps with missing "
                         f"sector times are skipped). Try --list to see laps.")
    return row.iloc[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--source", choices=["openf1", "fastf1"], default="openf1")
    p.add_argument("--chart", choices=["bars", "lines", "trace"], default="bars",
                   help="bars: sector bars; lines: time vs distance; "
                        "trace: speed trace with corner analysis")
    p.add_argument("--min-drop", type=float, default=30.0,
                   help="smallest speed dip (km/h) counted as a corner")
    p.add_argument("--min-gap", type=float, default=None,
                   help="closest two corners can be (m). Speed method: default "
                        "150, lower it (e.g. 60) to split chicanes. Brake "
                        "method: brake zones closer than this are joined "
                        "(default 40)")
    p.add_argument("--corners", choices=["speed", "brake"], default="speed",
                   help="speed: corners are dips in speed; brake: every braking "
                        "zone is a corner, plus lift-only corners from throttle")
    p.add_argument("--lift-pct", type=float, default=90.0,
                   help="brake method: throttle %% below which a stretch counts "
                        "as a lift")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--gp", default="Bahrain")
    p.add_argument("--session", default="R")
    p.add_argument("--driver", default="VER")
    p.add_argument("--lap", default="10")
    p.add_argument("--ref-driver", default="LEC")
    p.add_argument("--ref-lap", default="fastest")
    p.add_argument("--fastest", action="store_true",
                   help="compare both drivers' fastest clean laps")
    p.add_argument("--list", action="store_true",
                   help="list drivers and their fastest laps, then stop")
    p.add_argument("--interactive", action="store_true",
                   help="choose drivers and laps from prompts (? lists drivers)")
    p.add_argument("--out", default="lap_analysis_upgraded.png")
    a = p.parse_args()

    if a.demo:
        laps = demo_data()
        a.driver, a.lap, a.ref_driver, a.ref_lap = "BBB", "10", "AAA", "fastest"
        title = "Demo session"
    elif a.source == "openf1":
        laps = load_openf1(a.year, a.gp, a.session)
        title = f"{a.gp} {a.year} ({SESSION_NAMES.get(a.session.upper(), a.session)})"
    else:
        laps = load_fastf1(a.year, a.gp, a.session)
        title = f"{a.gp} {a.year} ({a.session})"

    laps = prepare(laps)
    valid = clean_laps(laps)

    if a.list:
        list_drivers(laps, valid)
        return
    if a.interactive:
        a.driver = ask_driver("Driver", laps, valid)
        a.lap = ask_lap(f"{a.driver} lap number, or 'fastest'", laps, a.driver)
        a.ref_driver = ask_driver("Reference driver", laps, valid)
        a.ref_lap = ask_lap(f"{a.ref_driver} reference lap number, or 'fastest'",
                            laps, a.ref_driver)
    if a.fastest:
        a.lap = a.ref_lap = "fastest"

    test = pick_lap(laps, a.driver, a.lap, valid)
    ref = pick_lap(laps, a.ref_driver, a.ref_lap, valid)
    table = compare_laps(test, ref, valid)

    test_name = f"{a.driver} lap {int(test.LapNumber)}{tyre_label(test)}"
    ref_name = f"{a.ref_driver} lap {int(ref.LapNumber)}{tyre_label(ref)}"
    print_table(table, test_name, ref_name)
    print()
    lap_warnings(test, test_name, valid)
    lap_warnings(ref, ref_name, valid)

    csv_path = os.path.splitext(a.out)[0] + ".csv"
    results_table(table, test_name, ref_name, test, ref).to_csv(csv_path, index=False)

    if a.chart == "bars":
        fig = plot_bars(table, test_name, ref_name, test, ref, a.out, title)
    else:
        if a.demo:
            trace = demo_trace
        elif a.source == "openf1":
            trace = openf1_trace
        else:
            print("\nThis chart needs speed data from OpenF1 (--source openf1).")
            return
        tr_test, tr_ref = trace(test), trace(ref)
        if a.chart == "lines":
            fig = plot_lap_traces([(test_name, test, tr_test),
                                   (ref_name, ref, tr_ref)], a.out, title)
        else:
            analysis = None
            if a.corners == "brake":
                try:
                    analysis = analyse_corners_brake(
                        tr_test, tr_ref, merge_m=a.min_gap or 40.0,
                        lift_pct=a.lift_pct)
                except ValueError:
                    print("\nNo brake data for these laps, so using speed dips "
                          "to find the corners instead.")
            if analysis is None:
                analysis = analyse_corners(tr_test, tr_ref, a.min_drop,
                                           min_gap=a.min_gap or 150.0)
            print_corners(analysis)
            short = (a.driver, a.ref_driver)
            drs_zones = analyse_drs(analysis)
            print_drs(drs_zones, short)
            base = os.path.splitext(a.out)[0]
            pd.DataFrame(analysis["corners"]).round(3).to_csv(
                base + "_corners.csv", index=False)
            print(f"Saved corner table: {base}_corners.csv")
            if drs_zones:
                pd.DataFrame(drs_zones).round(3).to_csv(base + "_drs.csv", index=False)
                print(f"Saved DRS table: {base}_drs.csv")
            fig = plot_speed_trace(analysis, (test_name, ref_name),
                                   (lap_time_of(test), lap_time_of(ref)),
                                   a.out, title)
    plt.close(fig)
    print(f"\nSaved chart: {a.out}\nSaved table: {csv_path}")


if __name__ == "__main__":
    main()
