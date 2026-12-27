"""Track map: where on the lap one driver was quicker, with your corners marked.

Needs lap_analyser_upgraded.py in the same folder (loader, corner detection, theme).

Usage:
    python track_map.py --demo
    python track_map.py --year 2024 --gp Bahrain --session Q --driver VER --lap 16 \
        --ref-driver LEC --ref-lap 12
    python track_map.py --year 2024 --gp Bahrain --session R --fastest

    --corners brake|speed   how corners are found (default brake, falls back to speed
                            if the laps carry no brake data); --min-gap, --min-drop and
                            --lift-pct work as in lap_analyser_upgraded.py
    --sections 30           how many equal-length stretches the lap is cut into
    --turns official        label corners with the official turn numbers (T1, T2 ...)
                            where they can be matched; falls back to C1, C2 ... otherwise
    --circuit-json file     a saved MultiViewer circuit JSON to use for --turns official
                            (if the download does not work for you)
    --out name.png          chart; tables are saved next to it

The chart:
    left   the track, each stretch coloured by who was quicker through it
           (green = the first driver gained time, red = lost it)
    right  the same track coloured by the first driver's speed
    bottom time gained or lost in every stretch, with the corners marked

Data: OpenF1 (free, 2023 onwards, no account): car data and car location.

For other programs (a web server, a notebook) use compare(), which returns a Comparison, and
to_dict(), which turns it into plain JSON-ready data. main() below is just the command line.
"""
import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Any
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

import lap_analyser_upgraded as la
import lap_picker as lp

MAP_BASE = "#1a1a1a"
GAIN_CMAP = LinearSegmentedColormap.from_list(
    "gain", [la.COLOURS["red"], "#2b2b2b", la.COLOURS["green"]])
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed", [la.COLOURS["red"], "#fff01f", la.COLOURS["green"]])
MULTIVIEWER_URL = "https://api.multiviewer.app/api/v1/circuits/{key}/{year}"  # not verified


# ---------- car location -> a path along the lap ----------

def openf1_location(lap):
    """Download one lap's car positions. Returns a DataFrame t (s from lap start), x, y; or None."""
    if pd.isna(lap.get("date_start")):
        return None
    lap_time = la.lap_time_of(lap)
    start = pd.to_datetime(lap["date_start"], utc=True, format="ISO8601")
    end = start + pd.Timedelta(seconds=lap_time)
    pad = pd.Timedelta(seconds=0.5)

    def stamp(ts):
        return ts.tz_convert("UTC").tz_localize(None).strftime("%Y-%m-%dT%H:%M:%S.%f")

    try:
        rows = la._openf1_get(
            "location",
            {"session_key": int(lap["session_key"]), "driver_number": int(lap["driver_number"])},
            raw=[f"date>={stamp(start - pad)}", f"date<={stamp(end + pad)}"])
    except (urllib.error.URLError, ValueError) as err:
        print(f"Note: car location data unavailable ({err}).")
        return None
    if not isinstance(rows, list) or len(rows) < 10:
        return None
    df = pd.DataFrame(rows)
    if not {"date", "x", "y"} <= set(df.columns):
        return None
    out = pd.DataFrame({
        "t": (pd.to_datetime(df["date"], utc=True, format="ISO8601", errors="coerce")
              - start).dt.total_seconds(),
        "x": pd.to_numeric(df["x"], errors="coerce"),
        "y": pd.to_numeric(df["y"], errors="coerce")}).dropna()
    out = out[~((out["x"] == 0) & (out["y"] == 0))]      # (0, 0) = no real fix
    out = out.sort_values("t").drop_duplicates("t")
    return out.reset_index(drop=True) if len(out) >= 10 else None


def _smooth(a, n=3):
    pad = n // 2
    return np.convolve(np.pad(a, pad, mode="edge"), np.ones(n) / n, mode="valid")


def lap_path(tr, loc, grid, length):
    """(x, y) of the car at every metre-grid point of the lap (same grid as the corner analysis)."""
    d = tr.d * length / tr.d[-1]
    t_at = np.clip(np.interp(grid, d, tr.t), loc["t"].iloc[0], loc["t"].iloc[-1])
    fx = PchipInterpolator(loc["t"].to_numpy(), loc["x"].to_numpy())
    fy = PchipInterpolator(loc["t"].to_numpy(), loc["y"].to_numpy())
    return _smooth(fx(t_at)), _smooth(fy(t_at))


# ---------- who was quicker where ----------

def section_gains(analysis, lap_gap, n):
    """Cut the lap into n equal stretches; time gained by the first driver in each.

    gain > 0 means the first (test) driver was quicker through the stretch. The gains
    add up to the whole-lap difference: sum(gain) = -lap_gap.
    """
    grid, length, gap = analysis["grid"], analysis["length"], analysis["gap"]
    edges = np.linspace(0, length, n + 1)
    g = np.interp(edges, np.append(grid, length), np.append(gap, lap_gap))
    gain = -np.diff(g)
    rows = []
    corners = analysis["corners"]
    for k in range(n):
        mid = (edges[k] + edges[k + 1]) / 2
        inside = [c["corner"] for c in corners if c["start_m"] <= mid <= c["end_m"]]
        rows.append({"Section": k + 1, "Start_m": edges[k], "End_m": edges[k + 1],
                     "Gain_s": gain[k], "Corner": "/".join(inside)})
    return pd.DataFrame(rows)


# ---------- official turn numbers ----------

def parse_multiviewer(data):
    """Corner table (X, Y, Number, Letter) from a MultiViewer circuit JSON, or None."""
    rows = []
    for c in (data or {}).get("corners", []) or []:
        pos = c.get("trackPosition") or {}
        if "x" not in pos or "y" not in pos:
            continue
        rows.append({"X": float(pos["x"]), "Y": float(pos["y"]),
                     "Number": int(c.get("number", 0)), "Letter": str(c.get("letter", "") or "")})
    return pd.DataFrame(rows).sort_values(["Number", "Letter"]).reset_index(drop=True) if rows else None


def fetch_official_corners(year, circuit_key, json_path=None):
    """Official corner positions. Returns (DataFrame or None, text about where they came from)."""
    if json_path:
        try:
            with open(json_path) as f:
                df = parse_multiviewer(json.load(f))
            return df, f"file {json_path}" if df is not None else f"file {json_path} has no corners"
        except (OSError, ValueError) as err:
            return None, f"could not read {json_path} ({err})"
    notes = []
    try:                                           # route 1: FastF1's own loader
        from fastf1 import mvapi
        info = mvapi.get_circuit_info(year=year, circuit_key=int(circuit_key))
        if info is not None and len(info.corners):
            return info.corners[["X", "Y", "Number", "Letter"]].reset_index(drop=True), "fastf1.mvapi"
        notes.append("fastf1 returned no circuit info")
    except ImportError:
        notes.append("fastf1 is not installed")
    except Exception as err:                       # noqa: BLE001 - any failure means "try the next route"
        notes.append(f"fastf1 failed ({type(err).__name__})")
    try:                                           # route 2: direct request (address unverified)
        req = urllib.request.Request(MULTIVIEWER_URL.format(key=int(circuit_key), year=year),
                                     headers={"User-Agent": "track-map"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            df = parse_multiviewer(json.load(resp))
        if df is not None:
            return df, "MultiViewer web request"
        notes.append("web request had no corners")
    except Exception as err:                       # noqa: BLE001
        notes.append(f"web request failed ({type(err).__name__})")
    return None, "; ".join(notes)


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _similarity(src, dst, with_scale):
    """Least-squares rotation (+ scale) and shift taking src points onto dst points."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    flip = np.diag([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ flip @ Vt
    scale = float((sig * np.diag(flip)).sum() / ((S ** 2).sum() / len(src))) if with_scale else 1.0
    return R, scale, mu_d - scale * R @ mu_s


def _apply(T, pts):
    return T["scale"] * (pts * [T["sx"], 1.0]) @ T["R"].T + T["t"]


def _order_ok(turn_m, numbers):
    """Turn numbers should rise along the lap (one wrap round the start line is allowed)."""
    d = np.asarray(turn_m)[np.argsort(numbers, kind="stable")]
    return int((np.diff(d) < 0).sum()) <= 1


def align_corners(corner_xy, numbers, path_xy, path_m):
    """Fit the official corner positions onto the lap path.

    Tries the positions as they are first. If they do not already sit on the path
    (a different scale, rotation or mirror), searches over mirror, rotation and a
    scale taken from the track's size, refines with a few nearest-point steps, and
    accepts the best fit whose turn numbers also rise in order along the lap.
    Returns (transform dict, turn distances along the lap, description) or (None, None, why).
    """
    tree = cKDTree(path_xy)
    diag = float(np.hypot(*np.ptp(path_xy, axis=0)))
    limit = 0.025 * diag

    def evaluate(T):
        pts = _apply(T, corner_xy)
        dist, idx = tree.query(pts)
        return float(np.median(dist)), path_m[idx]

    ident = {"R": np.eye(2), "scale": 1.0, "t": np.zeros(2), "sx": 1.0}
    res, turn_m = evaluate(ident)
    if res <= limit and _order_ok(turn_m, numbers):
        return ident, turn_m, f"positions already match the lap path (median offset {res:.1f} units)"

    # The corners cover slightly less of the track than the whole path does, so the size
    # ratio is an over-estimate: try a few smaller scales too.
    s_ext = diag / max(float(np.hypot(*np.ptp(corner_xy, axis=0))), 1e-9)
    found = []
    for sx in (1.0, -1.0):
        base = corner_xy * [sx, 1.0]
        for frac in (1.0, 0.92, 0.85, 0.78):
            s0 = s_ext * frac
            for ang in range(0, 360, 10):
                R = _rot(ang)
                T = {"R": R, "scale": s0, "sx": sx,
                     "t": path_xy.mean(0) - s0 * R @ base.mean(0)}
                for _ in range(25):                # nearest-point refinement, rigid
                    near = path_xy[tree.query(_apply(T, corner_xy))[1]]
                    Rn, _, tn = _similarity(base * T["scale"], near, with_scale=False)
                    T = {"R": Rn, "scale": T["scale"], "sx": sx, "t": tn}
                for _ in range(15):                # polish with the scale free
                    near = path_xy[tree.query(_apply(T, corner_xy))[1]]
                    Rn, sc, tn = _similarity(base, near, with_scale=True)
                    if not 0.6 * s_ext < sc < 1.25 * s_ext:
                        break
                    T = {"R": Rn, "scale": sc, "sx": sx, "t": tn}
                r, tm = evaluate(T)
                found.append((r, T, tm))
    found.sort(key=lambda f: f[0])
    best = found[0][0]
    for r, T, tm in found:
        # the turn numbers must run the right way round the lap, and the fit must be nearly
        # as good as the best pose found at all (otherwise the data and the numbering disagree)
        if r <= limit and _order_ok(tm, numbers) and r <= max(2.0 * best, 0.008 * diag):
            how = (f"fitted: scale x{T['scale']:.3g}, {'mirrored, ' if T['sx'] < 0 else ''}"
                   f"median offset {r:.1f} units")
            return T, tm, how
    return None, None, (f"no good fit (best median offset {best:.0f} units against a track "
                        f"{diag:.0f} units across, or the turn numbers do not run in order)")


def match_turns(turn_m, turn_labels, corners, tol_m=200.0):
    """Give each detected corner the official turn(s) nearest to its apex.

    Returns ({corner name: 'T6/T7'}, [unmatched turn labels]).
    """
    apex = np.array([c["apex_m"] for c in corners])
    names = [c["corner"] for c in corners]
    got = {n: [] for n in names}
    left = []
    for m, lab in zip(turn_m, turn_labels):
        if len(apex) == 0:
            left.append(lab)
            continue
        k = int(np.argmin(np.abs(apex - m)))
        if abs(apex[k] - m) <= tol_m:
            got[names[k]].append((m, lab))
        else:
            left.append(lab)
    return {n: "/".join(l for _, l in sorted(v)) for n, v in got.items() if v}, left


CAR_DATA_HZ = 3.7      # OpenF1 car data: about this many samples per second


def corner_details(analysis, tr_test, tr_ref):
    """Add entry speed at each braking point and a check on how well the braking points are known.

    The car data arrives about 3.7 times a second (CAR_DATA_HZ, OpenF1's nominal rate; the real
    rate varies a little), so at 300 km/h two samples are about 22 m apart. A braking point can
    only be placed to the nearest sample, so a difference between two drivers that is smaller
    than that spacing is not a real difference. For every corner this
    adds: entry_test / entry_ref (km/h for both drivers at the same distance, entry_at_m, two
    samples before the earlier braking point, so before either car has started to slow),
    brake_delta_m
    (test minus ref, negative = test brakes earlier), brake_res_m (sample spacing there) and
    brake_resolved (True when the difference is larger than the spacing).
    """
    grid = np.asarray(analysis["grid"])
    step = grid[1] - grid[0]
    for c in analysis["corners"]:
        bt, br = c.get("brake_test_m", float("nan")), c.get("brake_ref_m", float("nan"))
        ok = np.isfinite(bt) and np.isfinite(br)
        # distance covered between two car-data samples at each driver's own braking point
        own = [float(np.interp(m, grid, v)) for m, v in ((bt, analysis["s_test"]), (br, analysis["s_ref"]))
               if np.isfinite(m)]
        c["brake_res_m"] = max(own) / 3.6 / CAR_DATA_HZ if own else float("nan")
        c["brake_delta_m"] = float(bt - br) if ok else float("nan")
        c["brake_resolved"] = bool(ok and abs(bt - br) > max(c["brake_res_m"], step))
        # Entry speed: both drivers' speed at the same distance, two samples before the earlier
        # braking point. (Just after braking starts, speed falls about 2 km/h per metre, so the
        # speed "at the braking point" would depend on exactly which sample caught the brake.)
        starts = [m for m in (bt, br) if np.isfinite(m)]
        if starts:
            at = max(min(starts) - max(2 * c["brake_res_m"], 40.0), 0.0)
            c["entry_at_m"] = float(at)
            c["entry_test"] = float(np.interp(at, grid, analysis["s_test"]))
            c["entry_ref"] = float(np.interp(at, grid, analysis["s_ref"]))
        else:
            c["entry_at_m"] = c["entry_test"] = c["entry_ref"] = float("nan")
    return analysis["corners"]


def sector_check(analysis, tr_test, tr_ref, test, ref):
    """Compare the map's gap at the sector lines with the official sector times.

    The official times are measured at fixed timing lines, so they do not suffer from the
    approximate lap start time that the speed trace does. If the two disagree, the early
    part of the lap in the map is not to be trusted to that extent.
    Returns [(name, official gap, map gap low, map gap high)], gap = test - ref (+ = test behind).
    """
    try:
        a1, a2, b1, b2 = (float(test["Sector1Time"]), float(test["Sector2Time"]),
                          float(ref["Sector1Time"]), float(ref["Sector2Time"]))
    except (KeyError, TypeError, ValueError):
        return []
    if np.isnan([a1, a2, b1, b2]).any():
        return []
    grid, gap, length = analysis["grid"], analysis["gap"], analysis["length"]
    rows = []
    for name, ta, tb in (("end of sector 1", a1, b1), ("end of sector 2", a1 + a2, b1 + b2)):
        at = []
        for tr, t in ((tr_test, ta), (tr_ref, tb)):    # where each lap crossed the line
            d = float(np.interp(t, tr.t, tr.d)) * length / tr.d[-1]
            at.append(float(np.interp(d, grid, gap)))
        rows.append((name, ta - tb, min(at), max(at)))
    return rows


# ---------- chart ----------

def _normal_offset(x, y, i, size):
    """A point 'size' away from the track at index i, on the outside of the bend."""
    a, b = max(i - 6, 0), min(i + 6, len(x) - 1)
    t1 = np.array([x[i] - x[a], y[i] - y[a]])
    t2 = np.array([x[b] - x[i], y[b] - y[i]])
    t = np.array([x[b] - x[a], y[b] - y[a]])
    n = np.array([-t[1], t[0]])
    n = n / (np.hypot(*n) or 1.0)
    turn = t1[0] * t2[1] - t1[1] * t2[0]
    if turn > 0:                                   # left bend: outside is to the right
        n = -n
    return x[i] + n[0] * size, y[i] + n[1] * size


def _draw_map(ax, x, y, values, norm, cmap, corners, labels, extra, size):
    pts = np.column_stack([x, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax.plot(x, y, color=MAP_BASE, linewidth=11, solid_capstyle="round", zorder=1)
    lc_glow = LineCollection(segs, array=values, cmap=cmap, norm=norm, linewidths=11, alpha=0.18, zorder=2)
    lc = LineCollection(segs, array=values, cmap=cmap, norm=norm, linewidths=5, zorder=3)
    ax.add_collection(lc_glow)
    ax.add_collection(lc)
    ax.annotate("", xy=(x[12], y[12]), xytext=(x[0], y[0]), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))
    ax.text(*_normal_offset(x, y, 0, -size * 1.3), "S/F", color="white", fontsize=8,
            ha="center", va="center", zorder=6)
    grid_m = np.arange(len(x))
    for c, lab in zip(corners, labels):
        i = int(np.clip(np.argmin(np.abs(c["_idx"] - grid_m)), 0, len(x) - 1))
        ax.plot(x[i], y[i], "o", color="white", markersize=3.2, zorder=5)
        ax.text(*_normal_offset(x, y, i, size), lab, color="white", fontsize=9,
                fontweight="bold", ha="center", va="center", zorder=6)
    for i, lab in extra:                           # official turns with no detected corner
        ax.text(*_normal_offset(x, y, i, size), lab, color="#7a8f7e", fontsize=7,
                ha="center", va="center", zorder=5)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.07)
    ax.axis("off")
    return lc


def plot_track_map(path_xy, analysis, sections, labels, extra, names, lap_times, speed_kmh,
                   out=None, title=None):
    """path_xy: (x, y) arrays on analysis['grid'], or None to draw the bar panel only."""
    grid, length = analysis["grid"], analysis["length"]
    corners = analysis["corners"]
    n = len(sections)
    # the colour scale stops at the 90th percentile so one big stretch does not wash out the rest
    lim = max(float(np.percentile(np.abs(sections["Gain_s"]), 90)), 0.01)
    gain_norm = Normalize(-lim, lim)
    have_map = path_xy is not None
    fig = plt.figure(figsize=(14, 11.4 if have_map else 7.2))
    if have_map:
        gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 2.3], hspace=0.3, wspace=0.04)
        low = gs[1, :].subgridspec(2, 1, hspace=0.12, height_ratios=[1.15, 1.0])
    else:
        low = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.12)[:, 0].subgridspec(
            2, 1, hspace=0.12, height_ratios=[1.15, 1.0])
    if have_map:
        x, y = path_xy
        size = 0.045 * float(np.hypot(np.ptp(x), np.ptp(y)))
        for c in corners:
            c["_idx"] = c["apex_m"] / (grid[1] - grid[0])
        seg_sec = np.minimum((grid[:-1] / length * n).astype(int), n - 1)
        ax1 = fig.add_subplot(gs[0, 0])
        lc1 = _draw_map(ax1, x, y, sections["Gain_s"].to_numpy()[seg_sec], gain_norm, GAIN_CMAP,
                        corners, labels, [(int(m / (grid[1] - grid[0])), t) for m, t in extra], size)
        ax1.set_title(f"Who was quicker where: {names[0]} vs {names[1]}", loc="left", fontsize=11)
        cax = ax1.inset_axes([0.2, -0.045, 0.6, 0.025])
        cb = fig.colorbar(lc1, cax=cax, orientation="horizontal", extend="both")
        cb.set_label(f"seconds per stretch: green = {names[0]} gained, red = lost", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax2 = fig.add_subplot(gs[0, 1])
        spd = np.asarray(speed_kmh)[:-1]
        snorm = Normalize(float(np.min(speed_kmh)), float(np.max(speed_kmh)))
        lc2 = _draw_map(ax2, x, y, spd, snorm, SPEED_CMAP, corners, labels,
                        [(int(m / (grid[1] - grid[0])), t) for m, t in extra], size)
        ax2.set_title(f"Speed: {names[0]}", loc="left", fontsize=11)
        cax2 = ax2.inset_axes([0.2, -0.045, 0.6, 0.025])
        cb2 = fig.colorbar(lc2, cax=cax2, orientation="horizontal")
        cb2.set_label("km/h", fontsize=8)
        cb2.ax.tick_params(labelsize=7)
    axb = fig.add_subplot(low[0])
    axs = fig.add_subplot(low[1], sharex=axb)
    mid = (sections["Start_m"] + sections["End_m"]) / 2
    colours = [GAIN_CMAP(gain_norm(g)) for g in sections["Gain_s"]]
    axb.bar(mid, sections["Gain_s"], width=length / n * 0.82, color=colours, zorder=3)
    axb.axhline(0, color=la.LINE, linewidth=0.8)
    for c, lab in zip(corners, labels):
        axb.axvline(c["apex_m"], color=la.TEXT, linestyle=":", linewidth=0.7, alpha=0.5, zorder=1)
        axb.text(c["apex_m"], 1.02, lab, transform=axb.get_xaxis_transform(), ha="center",
                 fontsize=7.5, color=la.TEXT)
    axb.set_xlim(0, length)
    axb.set_ylabel(f"Time gained by {names[0]} (s)")
    axb.grid(alpha=0.3)
    plt.setp(axb.get_xticklabels(), visible=False)
    # speed difference: above zero the first driver is faster at that point
    dv = np.asarray(analysis["s_test"]) - np.asarray(analysis["s_ref"])
    axs.fill_between(grid, 0, dv, where=dv >= 0, color=la.COLOURS["green"], alpha=0.75, linewidth=0, zorder=3)
    axs.fill_between(grid, 0, dv, where=dv < 0, color=la.COLOURS["red"], alpha=0.75, linewidth=0, zorder=3)
    axs.axhline(0, color=la.LINE, linewidth=0.8)
    for c in corners:
        axs.axvline(c["apex_m"], color=la.TEXT, linestyle=":", linewidth=0.7, alpha=0.5, zorder=1)
    # where each driver started braking: first driver below the line, second above it
    for c in corners:
        for key, mark, ypos, col in (("brake_test_m", "v", 0.9, "white"), ("brake_ref_m", "^", 0.78, la.COLOURS["purple"])):
            m = c.get(key, float("nan"))
            if np.isfinite(m):
                axs.plot([m], [ypos], marker=mark, markersize=5, color=col, markeredgewidth=0,
                         transform=axs.get_xaxis_transform(), clip_on=False, zorder=5)
    axs.plot([], [], "v", color="white", markersize=5, label=f"{names[0]} starts braking")
    axs.plot([], [], "^", color=la.COLOURS["purple"], markersize=5, label=f"{names[1]} starts braking")
    leg = axs.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    for t in leg.get_texts():
        t.set_color(la.TEXT)
    axs.set_xlabel("Distance along the lap (m, estimated from speed)")
    axs.set_ylabel(f"Speed difference (km/h)\n+ = {names[0]} faster")
    axs.grid(alpha=0.3)
    total = float(sections["Gain_s"].sum())
    fig.suptitle(title or "Track map", x=0.01, ha="left", fontsize=13, color=la.TEXT)
    fig.text(0.01, 0.945 if have_map else 0.9,
             f"{names[0]}  {la.fmt_time(lap_times[0])}   vs   {names[1]}  {la.fmt_time(lap_times[1])}"
             f"   |   {names[0]} {'quicker' if total > 0 else 'slower'} by {abs(total):.3f} s over the lap",
             fontsize=9, color=la.TEXT, alpha=0.85)
    fig.subplots_adjust(top=0.9 if have_map else 0.8, bottom=0.07 if have_map else 0.12, left=0.06, right=0.98)
    if out:
        fig.savefig(out, dpi=150, facecolor=la.BG)
    return fig


# ---------- demo: a made-up circuit, two laps, positions and official turns ----------

def synthetic_circuit():
    """A closed made-up circuit, 2 m spacing. Returns dict s, x, y, kappa."""
    from scipy.interpolate import splev, splprep
    P = np.array([(0, 0), (700, 0), (1400, 0), (1650, 60), (1750, 250), (1600, 420), (1300, 450),
                  (1150, 600), (1250, 800), (1000, 950), (600, 900), (450, 700), (250, 780),
                  (-50, 700), (-250, 450), (-200, 150)], float)
    tck, _ = splprep([np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]]], s=0, per=True)
    u = np.linspace(0, 1, 40000, endpoint=False)
    x, y = splev(u, tck)
    dx, dy = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)
    kappa = (dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    s_dense = np.r_[0, np.cumsum(seg)]
    length = s_dense[-1]
    s = np.arange(0, length, 2.0)
    return {"s": s, "length": length, "x": np.interp(s, s_dense[:-1], x),
            "y": np.interp(s, s_dense[:-1], y), "kappa": np.interp(s, s_dense[:-1], kappa)}


def speed_profile(c, alat, a_acc=12.0, a_brk=35.0, vmax=88.0, dip=None):
    """Speed (m/s) round the synthetic circuit from grip limits; dip = (centre_m, width_m, fraction)."""
    ds = c["s"][1] - c["s"][0]
    v = np.minimum(vmax, np.sqrt(alat / np.maximum(np.abs(c["kappa"]), 1e-6)))
    for _ in range(2):                             # forward and backward passes, twice round
        for i in list(range(len(v))) * 1:
            j = (i + 1) % len(v)
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * a_acc * ds))
        for i in range(len(v) - 1, -1, -1):
            j = (i - 1) % len(v)
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * a_brk * ds))
    if dip:
        centre, width, frac = dip
        v = v * (1 - frac * np.exp(-0.5 * ((c["s"] - centre) / width) ** 2))
    return v


def demo_laps(seed=3):
    """Two laps of the made-up circuit. Returns (test_tr, ref_tr, loc_test, circuit, official)."""
    rng = np.random.default_rng(seed)
    c = synthetic_circuit()
    out = []
    for alat, a_brk, dip in ((31.0, 38.0, (3300.0, 110.0, 0.07)), (30.0, 34.0, None)):
        v = speed_profile(c, alat, a_brk=a_brk, dip=dip)
        t_s = np.r_[0, np.cumsum(2.0 / ((v[1:] + v[:-1]) / 2))]
        lap_time = float(t_s[-1])
        t = np.arange(0, lap_time, 1 / 3.7) + rng.uniform(-0.02, 0.02, int(lap_time * 3.7) + 1)[:len(np.arange(0, lap_time, 1 / 3.7))]
        t = np.clip(np.sort(t), 0, lap_time)
        speed = np.interp(t, t_s, v)
        tr = la.build_trace(t, speed, lap_time)
        tr.ch.update(la.demo_channels(tr, {"Driver": "A"}))
        sd = np.interp(t, t_s, c["s"])
        loc = pd.DataFrame({"t": t, "x": np.interp(sd, c["s"], c["x"]) + rng.normal(0, 0.6, len(t)),
                            "y": np.interp(sd, c["s"], c["y"]) + rng.normal(0, 0.6, len(t))})
        out.append((tr, loc))
    # official turns: where the speed limit by curvature has its dips, plus one flat-out kink
    from scipy.signal import find_peaks
    vlim = np.sqrt(30.0 / np.maximum(np.abs(c["kappa"]), 1e-6))
    idx, _ = find_peaks(-np.minimum(vlim, 88.0), prominence=6, distance=40)
    kink = int(np.argmax(np.abs(c["kappa"][2000:2400])) + 2000)
    if np.min(np.abs(idx - kink)) > 60:           # skip if a found turn is already there
        idx = np.r_[idx, kink]
    idx = np.sort(idx)
    off = rng.normal(0, 6.0, (len(idx), 2))
    official = pd.DataFrame({"X": c["x"][idx] + off[:, 0], "Y": c["y"][idx] + off[:, 1],
                             "Number": np.arange(1, len(idx) + 1), "Letter": ""})
    return out[0][0], out[1][0], out[0][1], c, official


# ---------- main ----------

class CompareError(Exception):
    """A comparison could not be made (unknown driver, bad lap, no data). The text is for the user."""


@dataclass
class Comparison:
    """Everything one comparison of two laps produces, before anything is drawn or printed."""
    names: tuple
    title: str
    full: tuple                 # "VER lap 16 (Soft, 1 lap old)" for each driver
    lap_times: tuple            # seconds
    lap_gap: float              # test minus ref (negative = test quicker)
    tr_test: Any
    tr_ref: Any
    analysis: dict              # grid, length, gap, s_test, s_ref, corners, method
    corners: list               # the analysis corners, with entry/brake details added
    sections: Any               # DataFrame: Section, Start_m, End_m, Gain_s, Corner
    path: Any                   # (x, y) along the lap grid, or None without car location
    labels: list                # chart label for each corner
    turn_col: list              # official turn for each corner ("" when none)
    extra: list                 # official turns with no detected corner: [(metres, label)]
    checks: list                # sector cross-check rows
    laps_info: list = field(default_factory=list)   # [{driver, lap, time, tyre...}] test, ref
    test: Any = None            # the lap rows (None for the demo)
    ref: Any = None


def compare(*, year=2024, gp="Bahrain", session="Q", driver="VER", lap="fastest",
            ref_driver="LEC", ref_lap="fastest", corners="brake", min_drop=30.0, min_gap=None,
            lift_pct=90.0, sections=30, turns="own", circuit_json=None, demo=False,
            laps=None, valid=None):
    """Compare two laps and return a Comparison. Progress and warnings are printed.

    laps / valid: the session's laps (after lap_picker.add_run_and_minutes and la.prepare) and its
    clean laps. Pass them in to avoid loading the session again. Raises CompareError for anything
    the user can fix (unknown driver, a lap that does not exist, no data for a lap).
    """
    try:
        return _compare(year, gp, session, driver, lap, ref_driver, ref_lap, corners, min_drop,
                        min_gap, lift_pct, sections, turns, circuit_json, demo, laps, valid)
    except SystemExit as err:            # the loaders and lap picker report problems this way
        raise CompareError(str(err)) from None


def _compare(year, gp, session, driver, lap, ref_driver, ref_lap, corners_how, min_drop, min_gap,
             lift_pct, n_sections, turns, circuit_json, demo, laps, valid):
    if n_sections < 4:
        raise CompareError("--sections must be at least 4.")
    official = None
    session_info = {}
    test = ref = None
    laps_info = []
    if demo:
        tr_test, tr_ref, loc, circuit, official = demo_laps()
        names, title = ("AAA", "BBB"), "Demo circuit (made up)"
        full = names
        lap_times = (float(tr_test.t[-1]), float(tr_ref.t[-1]))
        loc_test = loc
    else:
        if laps is None:
            laps = lp.add_run_and_minutes(la.prepare(la.load_openf1(year, gp, session)))
            valid = la.clean_laps(laps)
        elif valid is None:
            valid = la.clean_laps(laps)
        lap = lp.resolve_lap(laps, valid, driver.upper(), lap)
        ref_lap = lp.resolve_lap(laps, valid, ref_driver.upper(), ref_lap)
        test = la.pick_lap(laps, driver.upper(), lap, valid)
        ref = la.pick_lap(laps, ref_driver.upper(), ref_lap, valid)
        names = (driver.upper(), ref_driver.upper())
        full = (f"{names[0]} lap {int(test.LapNumber)}{la.tyre_label(test)}",
                f"{names[1]} lap {int(ref.LapNumber)}{la.tyre_label(ref)}")
        print(f"Comparing {full[0]} with {full[1]}")
        la.lap_warnings(test, full[0], valid)
        la.lap_warnings(ref, full[1], valid)
        tr_test, tr_ref = la.openf1_trace(test), la.openf1_trace(ref)
        lap_times = (la.lap_time_of(test), la.lap_time_of(ref))
        loc_test = openf1_location(test)
        title = f"{gp} {year} ({la.SESSION_NAMES.get(session.upper(), session)}): " \
                f"{full[0]} vs {full[1]}"
        for row, nm in ((test, names[0]), (ref, names[1])):
            laps_info.append({"driver": nm, "lap": int(row.LapNumber),
                              "time": float(la.lap_time_of(row)),
                              "tyre": la.tyre_label(row).strip(" ()") or None})
        if turns == "official":
            try:
                rec = la._openf1_get("sessions", {"session_key": int(test["session_key"])})
                session_info = rec[0] if rec else {}
            except (urllib.error.URLError, ValueError, KeyError, IndexError) as err:
                print(f"Note: could not read the circuit key ({err}).")

    # corners
    analysis = None
    if corners_how == "brake":
        try:
            analysis = la.analyse_corners_brake(tr_test, tr_ref, merge_m=min_gap or 40.0,
                                                lift_pct=lift_pct)
        except ValueError:
            print("No brake data for these laps, so using speed dips to find the corners.")
    if analysis is None:
        analysis = la.analyse_corners(tr_test, tr_ref, min_drop, min_gap=min_gap or 150.0)
    corners, grid, length = analysis["corners"], analysis["grid"], analysis["length"]
    lap_gap = float(tr_test.t[-1] - tr_ref.t[-1])
    sections = section_gains(analysis, lap_gap, n_sections)

    # path along the lap
    path = None
    if loc_test is not None:
        cover = (loc_test["t"].iloc[-1] - loc_test["t"].iloc[0]) / tr_test.t[-1]
        if cover < 0.95:
            print(f"Note: car location covers only {cover:.0%} of the lap; the map has a gap there.")
        path = lap_path(tr_test, loc_test, grid, length)
    else:
        print("Note: no car location data for this lap, so only the time-gain bars are drawn.")

    # labels (own, or official where they can be matched)
    labels = [c["corner"] + ("*" if c["kind"] == "lift" else "") for c in corners]
    extra = []
    turn_col = [""] * len(corners)
    if turns == "official":
        if demo:
            how = "demo data"
        else:
            off, how = fetch_official_corners(
                year, session_info.get("circuit_key"), circuit_json) if (
                session_info.get("circuit_key") is not None or circuit_json) else \
                (None, "no circuit key from OpenF1")
            official = off
        if official is None or path is None:
            print(f"Official turn numbers not used ({how if official is None else 'no car path'}); "
                  "keeping C-labels.")
        else:
            xy = official[["X", "Y"]].to_numpy(float)
            nums = official["Number"].to_numpy()
            T, turn_m, desc = align_corners(xy, nums, np.column_stack(path), grid)
            if T is None:
                print(f"Official turn numbers not used: {desc}. Keeping C-labels.")
            else:
                print(f"Official turns ({how}): {desc}.")
                tl = [f"T{int(n)}{l}" for n, l in zip(nums, official["Letter"])]
                got, left = match_turns(turn_m, tl, corners)
                labels = [got.get(c["corner"], c["corner"]) + ("*" if c["kind"] == "lift" else "")
                          for c in corners]
                turn_col = [got.get(c["corner"], "") for c in corners]
                extra = [(m, t) for m, t in zip(turn_m, tl) if t in left]
                print("Matched: " + ", ".join(f"{c['corner']}={got[c['corner']]}"
                                              for c in corners if c["corner"] in got))
                if left:
                    print("Official turns with no detected corner (flat out or too subtle): "
                          + ", ".join(left))
                un = [c["corner"] for c in corners if c["corner"] not in got]
                if un:
                    print("Detected corners with no official turn nearby: " + ", ".join(un))

    corner_details(analysis, tr_test, tr_ref)
    checks = [] if demo else sector_check(analysis, tr_test, tr_ref, test, ref)
    return Comparison(names=names, title=title, full=full, lap_times=lap_times, lap_gap=lap_gap,
                      tr_test=tr_test, tr_ref=tr_ref, analysis=analysis, corners=corners,
                      sections=sections, path=path, labels=labels, turn_col=turn_col, extra=extra,
                      checks=checks, laps_info=laps_info, test=test, ref=ref)


def print_report(c):
    """The tables of a comparison, as the command line prints them."""
    names, corners, sections, analysis = c.names, c.corners, c.sections, c.analysis
    print(f"\nLap difference: {names[0]} {c.lap_gap:+.3f} s against {names[1]} "
          f"({'slower' if c.lap_gap > 0 else 'quicker'}); stretches add up to {-sections['Gain_s'].sum():+.3f} s")
    print(f"\n{'Corner':<8}{'Turn':<10}{'Type':<7}{'Apex m':>7}  {'Gain s':>8}  {'Brake m':>9}  "
          f"{'Entry':>7}  {'Min':>6}  {'Exit':>6}")
    unresolved = False
    for cn, tcol in zip(corners, c.turn_col):
        bd = cn["brake_delta_m"]
        if np.isfinite(bd):
            btxt = f"{bd:+.0f}" + ("" if cn["brake_resolved"] else " ~")
            unresolved |= not cn["brake_resolved"]
        else:
            btxt = "-"
        ent = cn["entry_test"] - cn["entry_ref"]
        print(f"{cn['corner']:<8}{tcol:<10}{cn['kind']:<7}{cn['apex_m']:>7.0f}  {-cn['time_change']:>+8.3f}  "
              f"{btxt:>9}  {'-' if not np.isfinite(ent) else format(ent, '+.1f'):>7}  "
              f"{cn['apex_test'] - cn['apex_ref']:>+6.1f}  {cn['exit_test'] - cn['exit_ref']:>+6.1f}")
    res = [cn["brake_res_m"] for cn in corners if np.isfinite(cn["brake_res_m"])]
    print(f"Gain: + = {names[0]} quicker. Brake m, Entry, Min and Exit are {names[0]} minus {names[1]}: "
          f"where braking starts (negative = {names[0]} brakes earlier), then km/h just before braking, "
          f"at the slowest point and at the corner exit. Min and Exit are the most reliable columns.")
    if res:
        print(f"The car data has one sample about every {np.median(res):.0f} m at these braking points"
              + (", so differences marked ~ are smaller than that and are not real." if unresolved
                 else "; every braking-point difference above is larger than that."))
    best = sections.nlargest(3, "Gain_s")
    worst = sections.nsmallest(3, "Gain_s")

    def line(r):
        return f"  m {r.Start_m:.0f}-{r.End_m:.0f}: {r.Gain_s:+.3f} s" + (f"  ({r.Corner})" if r.Corner else "")
    print(f"\nBiggest gains for {names[0]}:")
    for r in best.itertuples():
        print(line(r))
    print(f"Biggest losses for {names[0]}:")
    for r in worst.itertuples():
        print(line(r))
    if c.checks:
        print(f"\nCross-check with the official sector times (gap in s, + = {names[0]} behind):")
        for name, off, lo, hi in c.checks:
            mapped = f"{lo:+.3f}" if abs(hi - lo) < 0.0005 else f"{lo:+.3f} to {hi:+.3f}"
            print(f"  {name}: official {off:+.3f}   map {mapped}   difference {min(abs(lo - off), abs(hi - off)):.3f}")
        worst_diff = max(min(abs(lo - off), abs(hi - off)) for _, off, lo, hi in c.checks)
        if worst_diff > 0.08:
            print(f"  The map and the official times differ by up to {worst_diff:.2f} s, so stretches "
                  "before that line may be shifted by about that much (the lap start time is "
                  "approximate).")


def _clean(v, nd=4):
    """Make any value JSON-safe: numpy to Python, NaN/inf to None, arrays to lists, rounded."""
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), nd) if np.isfinite(v) else None
    if isinstance(v, np.ndarray):
        return [_clean(x, nd) for x in v.tolist()]
    if isinstance(v, pd.DataFrame):
        return [_clean(r, nd) for r in v.to_dict("records")]
    if isinstance(v, dict):
        return {str(k): _clean(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x, nd) for x in v]
    return str(v)


def to_dict(c):
    """A Comparison as plain JSON-ready data (what the web page receives)."""
    an = c.analysis
    corner_rows = []
    for cn, turn, lab in zip(c.corners, c.turn_col, c.labels):
        corner_rows.append({
            "id": cn["corner"], "label": lab, "turn": turn or None, "kind": cn["kind"],
            "apex_m": cn["apex_m"], "start_m": cn["start_m"], "end_m": cn["end_m"],
            "gain_s": -cn["time_change"],
            "brake_test_m": cn.get("brake_test_m"), "brake_ref_m": cn.get("brake_ref_m"),
            "brake_delta_m": cn["brake_delta_m"], "brake_res_m": cn["brake_res_m"],
            "brake_resolved": cn["brake_resolved"],
            "entry_test": cn["entry_test"], "entry_ref": cn["entry_ref"], "entry_at_m": cn["entry_at_m"],
            "min_test": cn["apex_test"], "min_ref": cn["apex_ref"],
            "exit_test": cn["exit_test"], "exit_ref": cn["exit_ref"],
            "throttle_test_m": cn.get("throttle_test_m"), "throttle_ref_m": cn.get("throttle_ref_m")})
    path = None
    if c.path is not None:
        path = {"x": c.path[0], "y": c.path[1]}
    out = {
        "title": c.title, "names": list(c.names), "full": list(c.full), "laps": c.laps_info,
        "lap_times": list(c.lap_times), "lap_gap": c.lap_gap, "length": an["length"],
        "method": an.get("method"),
        "grid": an["grid"], "gap": an["gap"], "speed_test": an["s_test"], "speed_ref": an["s_ref"],
        "sections": c.sections, "corners": corner_rows,
        "extra_turns": [{"m": m, "label": t} for m, t in c.extra],
        "path": path,
        "checks": [{"name": n, "official": o, "map_low": lo, "map_high": hi}
                   for n, o, lo, hi in c.checks]}
    return _clean(out, 4)


def main():
    p = argparse.ArgumentParser(description="Track map: who was quicker where, with corners.")
    p.add_argument("--demo", action="store_true", help="use a made-up circuit (no internet)")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--gp", default="Bahrain")
    p.add_argument("--session", default="Q")
    p.add_argument("--driver", default="VER")
    p.add_argument("--lap", default="fastest")
    p.add_argument("--ref-driver", default="LEC")
    p.add_argument("--ref-lap", default="fastest")
    p.add_argument("--fastest", action="store_true", help="both drivers' fastest clean laps")
    p.add_argument("--list-laps", metavar="DRIVER", default=None,
                   help="print this driver's laps (tyre, run, start minute, flags) and stop")
    p.add_argument("--pick", action="store_true",
                   help="choose both drivers and laps from prompts, with the lap lists shown")
    p.add_argument("--corners", choices=["speed", "brake"], default="brake")
    p.add_argument("--min-drop", type=float, default=30.0)
    p.add_argument("--min-gap", type=float, default=None)
    p.add_argument("--lift-pct", type=float, default=90.0)
    p.add_argument("--sections", type=int, default=30, help="equal stretches the lap is cut into")
    p.add_argument("--turns", choices=["own", "official"], default="own")
    p.add_argument("--circuit-json", default=None, help="saved MultiViewer circuit JSON")
    p.add_argument("--out", default="track_map.png")
    a = p.parse_args()
    if a.sections < 4:
        raise SystemExit("--sections must be at least 4.")

    laps = valid = None
    if not a.demo:
        laps = lp.add_run_and_minutes(la.prepare(la.load_openf1(a.year, a.gp, a.session)))
        valid = la.clean_laps(laps)
        if a.list_laps:
            drv = a.list_laps.upper()
            lp.print_lap_table(lp.lap_table(laps, valid, drv), drv)
            return
        if a.pick:
            a.driver, a.lap, a.ref_driver, a.ref_lap = lp.interactive_pick(laps, valid)
        if a.fastest:
            a.lap = a.ref_lap = "fastest"
    try:
        c = compare(year=a.year, gp=a.gp, session=a.session, driver=a.driver, lap=a.lap,
                    ref_driver=a.ref_driver, ref_lap=a.ref_lap, corners=a.corners,
                    min_drop=a.min_drop, min_gap=a.min_gap, lift_pct=a.lift_pct,
                    sections=a.sections, turns=a.turns, circuit_json=a.circuit_json,
                    demo=a.demo, laps=laps, valid=valid)
    except CompareError as err:
        raise SystemExit(str(err)) from None
    print_report(c)

    fig = plot_track_map(c.path, c.analysis, c.sections, c.labels, c.extra, c.names, c.lap_times,
                         np.asarray(c.analysis["s_test"]), a.out, c.title)
    plt.close(fig)
    base = os.path.splitext(a.out)[0]
    cdf = pd.DataFrame(c.corners).drop(columns=["_idx"], errors="ignore")
    cdf.insert(1, "turn", c.turn_col)
    cdf.round(3).to_csv(base + "_corners.csv", index=False)
    c.sections.round(4).to_csv(base + "_sections.csv", index=False)
    print(f"\nSaved chart: {a.out}\nSaved tables: {base}_corners.csv, {base}_sections.csv")


if __name__ == "__main__":
    main()
