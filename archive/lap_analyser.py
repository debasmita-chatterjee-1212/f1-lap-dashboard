"""Lap analyser: sector deltas, speed traces and corner analysis.

(The newer version of delta_indicator.py; the older script is kept separately.)

Compares one lap's sector times against a reference lap and shows, for each
sector, the time difference and a colour:

    PURPLE  - this sector is the fastest anyone set in the whole session
    GREEN   - faster than (or equal to) the reference lap
    RED     - slower than the reference lap

Usage:
    python lap_analyser.py --demo
    python lap_analyser.py --year 2024 --gp Bahrain --session R \
        --driver VER --lap 20 --ref-driver LEC --ref-lap fastest
    add --chart lines for the time-vs-distance line graph (OpenF1 only)
    add --chart trace for the speed trace + corner analysis (OpenF1 only)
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


def build_trace(t, speed_ms, lap_time):
    """From (time, speed) samples make elapsed-time, distance, speed arrays."""
    grid = np.append(np.arange(0, lap_time, GRID_DT), lap_time)
    v = np.interp(grid, t, speed_ms)
    dist = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(grid))])
    return grid, dist, v


def openf1_trace(lap):
    """Download this lap's speed samples and integrate them into distance."""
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
    return build_trace(t[order], speed, lap_time)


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
    return build_trace(t, v, lap_time_of(lap))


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

def analyse_corners(test_tr, ref_tr, min_drop=30.0, exit_m=150.0, step=5.0,
                    min_gap=150.0):
    """Find corners and compare how each lap takes them.

    test_tr, ref_tr: (time, distance, speed in m/s) arrays from a trace function.
    A corner is a dip in speed at least min_drop km/h deep, and two corners must
    be at least min_gap metres apart (lower it to split chicanes and linked
    corners; below about 40 m the speed samples cannot tell them apart).
    For each corner:
      brake point - where the speed leaves its top-speed plateau before the dip
      apex speed  - the lowest speed near the dip
      exit speed  - speed exit_m metres after the apex
      time change - how much the gap between the laps grew (+) or shrank (-)
                    from the earlier brake point to the end of the exit zone
    Distances come from integrating speed, so they are estimates (see README).
    """
    from scipy.signal import find_peaks

    (t1, d1, v1), (t2, d2, v2) = test_tr, ref_tr
    length = (d1[-1] + d2[-1]) / 2
    d1, d2 = d1 * length / d1[-1], d2 * length / d2[-1]
    grid = np.arange(0, length, step)
    s1 = np.interp(grid, d1, v1 * 3.6)   # km/h
    s2 = np.interp(grid, d2, v2 * 3.6)
    gap = np.interp(grid, d1, t1) - np.interp(grid, d2, t2)  # + = test behind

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
            "corner": f"C{k + 1}",
            "apex_m": float(grid[ap]),
            "start_m": float(grid[start]), "end_m": float(grid[ex]),
            "brake_test_m": float(grid[b1]), "brake_ref_m": float(grid[b2]),
            "apex_test": float(s1[near].min()), "apex_ref": float(s2[near].min()),
            "exit_test": float(s1[ex]), "exit_ref": float(s2[ex]),
            "time_change": float(gap[ex] - gap[start]),
        })
    return {"grid": grid, "s_test": s1, "s_ref": s2, "gap": gap,
            "length": length, "corners": corners}


MIN_GAP_FLOOR = 40.0  # closer than this and the ~20 m speed samples cannot separate corners
BRAKE_NOISE_M = 15.0  # speed samples are ~20 m apart, so smaller gaps mean little


def print_corners(analysis):
    """Terminal table: where the test lap gains (green) or loses (red) time."""
    rows = analysis["corners"]
    if not rows:
        print("\nNo corners found; try a smaller --min-drop.")
        return
    print(f"\n{'Corner':<7}{'At (m)':>7}  {'Braking point':<19}"
          f"{'Apex km/h':>10}{'Exit km/h':>10}{'Time':>9}")
    for c in rows:
        diff = c["brake_test_m"] - c["brake_ref_m"]  # + = test brakes later (further on)
        if abs(diff) < BRAKE_NOISE_M:
            brake = "about the same"
        else:
            brake = f"{abs(diff):.0f} m {'later' if diff > 0 else 'earlier'}"
        line = (f"{c['corner']:<7}{c['apex_m']:>7.0f}  {brake:<19}"
                f"{c['apex_test'] - c['apex_ref']:>+10.1f}"
                f"{c['exit_test'] - c['exit_ref']:>+10.1f}"
                f"{c['time_change']:>+8.3f}s")
        print(f"{ANSI['green' if c['time_change'] <= 0 else 'red']}{line}{RESET}")
    in_corners = sum(c["time_change"] for c in rows)
    total = float(analysis["gap"][-1])
    print(f"\nIn the corner zones: {in_corners:+.3f}s | "
          f"everywhere else (mostly straights): {total - in_corners:+.3f}s | "
          f"whole lap: {total:+.3f}s")
    print("(Braking point = where speed leaves its top plateau; apex, exit and "
          "time columns are test minus reference. Negative = test lap better.)")
    print("(Distances come from integrated speed samples, so treat gaps under "
          f"about {BRAKE_NOISE_M:.0f} m and 2-3 km/h as noise. C1, C2... are not "
          "official turn numbers.)")
    linked = [(a["corner"], b["corner"]) for a, b in zip(rows, rows[1:])
              if b["apex_m"] - a["apex_m"] < 150]
    if linked:
        pairs = ", ".join(f"{a}/{b}" for a, b in linked)
        print(f"(Linked corners: {pairs}. The braking point of the second one is "
              "the crest between the two, and the time is split at that crest.)")


def plot_speed_trace(analysis, names, lap_times, path=None, title=None):
    """Speed against distance, the running gap, and time won/lost per corner."""
    grid, s1, s2, gap = (analysis[k] for k in ("grid", "s_test", "s_ref", "gap"))
    test_faster = lap_times[0] <= lap_times[1]
    cols = (COLOURS["purple"] if test_faster else COLOURS["red"],
            COLOURS["red"] if test_faster else COLOURS["purple"])
    corners = analysis["corners"]

    fig, (ax, ax2, ax3) = plt.subplots(
        3, 1, figsize=(10, 8.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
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
        for a_ in (ax, ax2, ax3):
            a_.axvline(c["apex_m"], color=LINE, linestyle=":", linewidth=0.8)
        high = (not high) if c["apex_m"] - prev_x < 250 else False  # stagger neighbours
        prev_x = c["apex_m"]
        ax.text(c["apex_m"], 1.05 if high else 1.01, c["corner"], ha="center",
                fontsize=8, transform=ax.get_xaxis_transform())

    ax2.axhline(0, color=LINE, linewidth=0.8)
    ax2.fill_between(grid, gap, 0, where=gap <= 0, interpolate=True,
                     color=COLOURS["green"], alpha=0.8)
    ax2.fill_between(grid, gap, 0, where=gap > 0, interpolate=True,
                     color=COLOURS["red"], alpha=0.8)
    ax2.set_ylabel("Gap (s)\n(+ = test behind)")
    ax2.grid(alpha=0.3)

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


def _openf1_get(endpoint, params, cache_dir="cache", raw=()):
    """GET one OpenF1 endpoint, with a small on-disk cache and retry on 429.

    raw: extra filters written as plain strings, e.g. "date>=2024-03-02T15:00:00",
    because OpenF1 expects operators like >= to be left unencoded.
    """
    query = "&".join([urllib.parse.urlencode(params), *raw]).strip("&")
    key = hashlib.md5(f"{endpoint}?{query}".encode()).hexdigest()
    path = os.path.join(cache_dir, f"openf1_{endpoint}_{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    url = f"{OPENF1_URL}/{endpoint}?{query}"
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": "delta-indicator"})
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


def load_openf1(year, gp, session_code):
    """Load a session from OpenF1; return laps with sector times in seconds."""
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
    p.add_argument("--min-gap", type=float, default=150.0,
                   help="closest two corners can be (m); lower it, e.g. 60, "
                        "to split chicanes and linked corners")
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
    p.add_argument("--out", default="lap_analysis.png")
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
            analysis = analyse_corners(tr_test, tr_ref, a.min_drop, min_gap=a.min_gap)
            print_corners(analysis)
            corners_path = os.path.splitext(a.out)[0] + "_corners.csv"
            pd.DataFrame(analysis["corners"]).round(3).to_csv(corners_path,
                                                               index=False)
            print(f"Saved corner table: {corners_path}")
            fig = plot_speed_trace(analysis, (test_name, ref_name),
                                   (lap_time_of(test), lap_time_of(ref)),
                                   a.out, title)
    plt.close(fig)
    print(f"\nSaved chart: {a.out}\nSaved table: {csv_path}")


if __name__ == "__main__":
    main()
