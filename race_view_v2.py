"""Race view (version 2): version 1 plus positions, tyre degradation and traffic.

Needs race_view.py and lap_analyser_upgraded.py in the same folder. Version 1
(race_view.py) is left exactly as it was.

Usage:
    python race_view_v2.py --demo
    python race_view_v2.py --year 2024 --gp Bahrain --session R --driver VER --ref-driver LEC

New in this version:
    --fuel 0.05      fuel burn-off assumed to make a car this many seconds a lap
                     faster as the race goes on (0 = no fuel correction)
    --traffic 1.5    a lap counts as "in traffic" when the median gap to the car
                     ahead during the lap is under this many seconds (0 = off)
    --keep-traffic   keep in-traffic laps in the degradation fits (default: drop)
    --min-stint-laps 5   fewest usable laps a stint needs for a degradation fit
    --out name.png   main chart; the degradation chart is saved as name_deg.png

Everything from version 1 still applies (--quick, --year, --gp, --session ...).

What is new on the charts:
    * Pace chart: orange rings around laps flown within --traffic seconds of the
      car ahead.
    * Bottom panel of the main chart: race position after every lap (lap 0 =
      grid) for every driver, yours highlighted.
    * Second chart: fuel-corrected lap time against tyre age for each stint, with
      a straight-line fit through it (slope = seconds lost per lap of tyre age).

Terminal tables: tyre degradation per stint, pit-stop time loss, position summary.
Data: OpenF1 (free, 2023 onwards, no account). Intervals exist for races only.
"""
import argparse
import os
import urllib.error

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import theilslopes

import lap_analyser_upgraded as la
import race_view as rv

TRAFFIC_COLOUR = "#ff9f1c"      # neon orange ring = in traffic
OTHER_COLOUR = "#2f5a3a"        # the rest of the field on the position panel
MARKERS, LINESTYLES = rv.MARKERS, rv.LINESTYLES


# ---------- time helpers ----------

def _ns(series):
    """Timestamps (strings or datetimes) as a numpy datetime64[ns] array, UTC."""
    s = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")


def lap_end_times(d):
    """When each lap of one driver ended: the next lap's start, else start + lap time."""
    d = d.sort_values("LapNumber")
    start = d["date_start"]
    own = start + pd.to_timedelta(d["LapTime"], unit="s")
    consecutive = d["LapNumber"].shift(-1) == d["LapNumber"] + 1
    return start.shift(-1).where(consecutive, own).fillna(own)


# ---------- loading the extra data ----------

def load_extras(key, numbers):
    """Positions for everyone, and the gap-to-car-ahead feed for the chosen drivers."""
    positions = rv._optional("position", key, "position data")
    intervals = {}
    for n in numbers:
        try:
            raw = la._openf1_get("intervals", {"session_key": key, "driver_number": n})
            intervals[n] = pd.DataFrame(raw) if isinstance(raw, list) else pd.DataFrame()
        except (urllib.error.URLError, ValueError) as err:
            print(f"Note: gap-to-car-ahead data for driver {n} unavailable ({err}); "
                  "traffic flag skipped for that driver.")
            intervals[n] = pd.DataFrame()
    return positions, intervals


# ---------- positions ----------

def lap_positions(laps, pos):
    """Race position after each lap (row 0 = grid), one column per driver.

    The position feed only records changes, so the position after a lap is the last
    record at or before the moment that driver finished the lap.
    """
    need = {"date", "driver_number", "position"}
    if pos is None or pos.empty or not need <= set(pos.columns):
        return None
    last_lap = int(laps["LapNumber"].max())
    p = pos[["date", "driver_number", "position"]].copy()
    p["t"] = _ns(p["date"])
    p["position"] = pd.to_numeric(p["position"], errors="coerce")
    p = p.dropna(subset=["position"])
    p = p[~np.isnat(p["t"].to_numpy())].sort_values("t")
    who = laps.drop_duplicates("driver_number").set_index("driver_number")["Driver"]
    cols = {}
    for num, drv in who.items():
        rec = p[p["driver_number"] == num]
        d = laps[laps["Driver"] == drv].sort_values("LapNumber")
        if rec.empty or d.empty:
            continue
        rt, rp = rec["t"].to_numpy(), rec["position"].to_numpy(float)
        grid_t = _ns(d["date_start"])[0]
        stamps = np.concatenate([[grid_t], _ns(lap_end_times(d))])
        vals = []
        for i, T in enumerate(stamps):
            if np.isnat(T):
                vals.append(rp[0] if i == 0 else np.nan)   # unknown stamp: grid = first record
                continue
            j = max(int(np.searchsorted(rt, T, side="right")) - 1, 0)
            vals.append(rp[j])
        s = pd.Series(vals, index=[0] + list(d["LapNumber"]))
        cols[drv] = s[~s.index.duplicated()].reindex(range(0, last_lap + 1))
    return pd.DataFrame(cols) if cols else None


def print_positions(pos_table, names, last_lap):
    if pos_table is None:
        return
    print("\nPositions (grid -> after the last lap)")
    for n in names:
        if n not in pos_table:
            continue
        s = pos_table[n].dropna()
        if s.empty:
            continue
        moves = int((s.diff().fillna(0) != 0).sum())
        print(f"{n}: P{int(s.iloc[0])} -> P{int(s.iloc[-1])}; best P{int(s.min())}, "
              f"worst P{int(s.max())}; position changed on {moves} laps "
              "(pit stops included)")
    done = [c for c in pos_table if pos_table[c].last_valid_index() == last_lap
            and pd.notna(pos_table[c].iloc[0])]
    if len(done) >= 4:
        move = {c: int(pos_table[c].iloc[0] - pos_table[c].loc[last_lap]) for c in done}
        order = sorted(move, key=move.get)
        up = [f"{c} {move[c]:+d}" for c in order[::-1][:3] if move[c] > 0]
        down = [f"{c} {move[c]:+d}" for c in order[:3] if move[c] < 0]
        if up:
            print("Most places gained (drivers who finished the distance): " + ", ".join(up))
        if down:
            print("Most places lost: " + ", ".join(down))


# ---------- traffic ----------

def lap_gap_ahead(d, iv):
    """Median gap to the car ahead (s) during each lap of one driver; NaN if unknown.

    The feed updates about every 4 s, so a lap needs at least 2 readings. The race
    leader has no gap, which also shows up as NaN (counted as free air).
    """
    d = d.sort_values("LapNumber")
    out = pd.Series(np.nan, index=d["LapNumber"].to_numpy())
    if iv is None or iv.empty or not {"date", "interval"} <= set(iv.columns):
        return out
    t = _ns(iv["date"])
    v = pd.to_numeric(iv["interval"], errors="coerce").to_numpy(float)   # "+1 LAP" -> NaN
    ok = ~np.isnat(t)
    t, v = t[ok], v[ok]
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    starts, ends = _ns(d["date_start"]), _ns(lap_end_times(d))
    for lap, a, b in zip(d["LapNumber"], starts, ends):
        if np.isnat(a) or np.isnat(b):
            continue
        lo, hi = np.searchsorted(t, a, "left"), np.searchsorted(t, b, "left")
        vals = v[lo:hi]
        vals = vals[~np.isnan(vals)]
        if len(vals) >= 2:
            out[lap] = float(np.median(vals))
    return out


def add_traffic(d, iv, threshold):
    d = d.copy()
    d["GapAhead"] = d["LapNumber"].map(lap_gap_ahead(d, iv)) if threshold else np.nan
    d["InTraffic"] = (d["GapAhead"] < threshold) if threshold else False
    d["InTraffic"] = d["InTraffic"].fillna(False).astype(bool)
    return d


# ---------- tyre degradation ----------

def degradation(sel, names, stint_list, fuel, min_laps, drop_traffic):
    """One row per stint: slope of lap time against tyre age (s per lap of age).

    Uses Theil-Sen (the median of all lap-pair slopes), so a single odd lap does not
    drag the fit. 'Raw' is the lap times as flown. 'Fuel-corrected' first adds back
    `fuel` seconds for every lap the car has burned fuel since lap 1, so a lighter
    car late in the race is not mistaken for tyres that are not wearing.
    Returns (rows, points) where points feed the degradation chart.
    """
    rows, pts = [], []
    for drv, d in zip(names, sel):
        for r in (x for x in stint_list if x["Driver"] == drv):
            seg = d[d["LapNumber"].between(r["FirstLap"], r["LastLap"]) & d["Clean"]
                    & d["TyreAge"].notna()].copy()
            seg["Corrected"] = seg["LapTime"] + fuel * (seg["LapNumber"] - 1)
            seg["Used"] = ~seg["InTraffic"] if drop_traffic else True
            used = seg[seg["Used"]]
            row = {"Driver": drv, "Stint": r["Stint"], "Compound": r["Compound"],
                   "AgeFirst": float(used["TyreAge"].min()) if len(used) else np.nan,
                   "AgeLast": float(used["TyreAge"].max()) if len(used) else np.nan,
                   "N": len(used), "TrafficDropped": int((~seg["Used"]).sum()),
                   "RawSlope": np.nan, "Slope": np.nan, "SlopeLow": np.nan,
                   "SlopeHigh": np.nan, "Intercept": np.nan, "Note": ""}
            if len(used) < min_laps or used["TyreAge"].nunique() < 3:
                row["Note"] = f"only {len(used)} usable laps"
            else:
                x = used["TyreAge"].to_numpy(float)
                row["RawSlope"] = float(theilslopes(used["LapTime"].to_numpy(float), x)[0])
                s, b, lo, hi = theilslopes(used["Corrected"].to_numpy(float), x, 0.95)
                row.update(Slope=float(s), Intercept=float(b),
                           SlopeLow=float(lo), SlopeHigh=float(hi))
                if lo <= 0 <= hi:
                    row["Note"] = "range includes 0"
            if row["TrafficDropped"]:
                row["Note"] = (row["Note"] + "; " if row["Note"] else "") + \
                    f"{row['TrafficDropped']} traffic laps left out"
            rows.append(row)
            pts.append((row, seg))
    return rows, pts


def print_degradation(rows, fuel, drop_traffic):
    if not rows:
        return
    print("\nTyre degradation (seconds gained or lost per lap of tyre age)")
    print(f"Fuel correction: {fuel:.3f} s per lap burned (an assumption, change it with --fuel). "
          f"Traffic laps are {'left out' if drop_traffic else 'kept'}.")
    print(f"{'Driver':<7}{'Stint':>5}  {'Compound':<13}{'Tyre age':<10}{'N':>3}  "
          f"{'Raw':>8}  {'Fuel-corrected (95% range)':<30}Note")
    for r in rows:
        age = (f"{int(r['AgeFirst'])}->{int(r['AgeLast'])}" if pd.notna(r["AgeFirst"]) else "-")
        if pd.notna(r["Slope"]):
            fc = f"{r['Slope']:+.3f}  ({r['SlopeLow']:+.3f} to {r['SlopeHigh']:+.3f})"
            raw = f"{r['RawSlope']:+.3f}"
        else:
            fc, raw = "-", "-"
        print(f"{r['Driver']:<7}{r['Stint']:>5}  {r['Compound']:<13}{age:<10}{r['N']:>3}  "
              f"{raw:>8}  {fc:<30}{r['Note']}")
    print("(Positive = the tyre is getting slower with age. Raw slopes are flattered by "
          "fuel burn-off; compare stints on the same compound and keep the range in "
          "mind: a short stint gives a wide one.)")


# ---------- pit stop loss ----------

def pit_loss(sel, names, ref_n=3):
    """Time lost per stop: in-lap + out-lap minus two typical laps around the stop.

    'Typical' = median of up to `ref_n` clean laps just before the in-lap and just
    after the out-lap. Under a safety car the stop costs less, so those are marked.
    """
    rows = []
    for drv, d in zip(names, sel):
        by = d.set_index("LapNumber")
        for out_lap in d.loc[d["IsPitOut"] & (d["LapNumber"] > 1), "LapNumber"]:
            in_lap = out_lap - 1
            row = {"Driver": drv, "InLap": int(in_lap), "OutLap": int(out_lap),
                   "Loss_s": np.nan, "Note": ""}
            rows.append(row)
            if in_lap not in by.index:
                row["Note"] = "no in-lap data"
                continue
            t_in, t_out = by.at[in_lap, "LapTime"], by.at[out_lap, "LapTime"]
            around = pd.concat([by.loc[in_lap - ref_n:in_lap - 1],
                                by.loc[out_lap + 1:out_lap + ref_n]])
            ref = around.loc[around["Clean"], "LapTime"]
            if pd.isna(t_in) or pd.isna(t_out):
                row["Note"] = "missing lap time"
            elif ref.empty:
                row["Note"] = "no clean laps around the stop"
            else:
                row["Loss_s"] = float(t_in + t_out - 2 * ref.median())
            if by.at[in_lap, "Neutralised"] or by.at[out_lap, "Neutralised"]:
                row["Note"] = (row["Note"] + "; " if row["Note"] else "") + "under SC/VSC (cheaper stop)"
    return rows


def print_pit_loss(rows):
    if not rows:
        return
    print("\nPit stop time loss (estimate)")
    print(f"{'Driver':<7}{'In-lap':>7}{'Out-lap':>8}  {'Loss':>7}  Note")
    for r in rows:
        loss = "-" if pd.isna(r["Loss_s"]) else f"{r['Loss_s']:.1f}s"
        print(f"{r['Driver']:<7}{r['InLap']:>7}{r['OutLap']:>8}  {loss:>7}  {r['Note']}")
    print("(In-lap + out-lap minus two typical laps. Includes everything the stop "
          "costs: pit lane, the stand-still, slow tyres on the out-lap. Compare it "
          "with the pit-lane and stationary times above.)")


# ---------- charts ----------

def plot_race2(sel, names, periods, stint_list, pit_list, gap, fastest, quick,
               positions, threshold, path=None, title=None):
    has_stints = bool(stint_list)
    has_pos = positions is not None
    panels = (["pace"] + (["stints"] if has_stints else [])
              + (["gap"] if gap is not None else []) + (["pos"] if has_pos else []))
    ratios = {"pace": 3.4, "stints": 0.9, "gap": 1.5, "pos": 2.4}
    fig, axs = plt.subplots(len(panels), 1, figsize=(11, 4 + 2.2 * len(panels)),
                            sharex=True, squeeze=False,
                            gridspec_kw={"height_ratios": [ratios[p] for p in panels]})
    A = dict(zip(panels, axs[:, 0]))
    ax = A["pace"]
    names_i = {n: i for i, n in enumerate(names)}

    # --- lap times, with a ring on laps flown in traffic
    allsel = pd.concat(sel)
    clean_all = allsel[allsel["Clean"]]
    lo = (clean_all["LapTime"].min() if len(clean_all) else fastest) - 0.6
    ceiling = allsel["LapTime"].max() + 0.5
    if quick:
        ceiling = min(ceiling, quick * fastest + 0.4)
    hi = min(ceiling, (clean_all["LapTime"].max() if len(clean_all) else fastest) + 3.5)
    any_traffic = False
    for i, d in enumerate(sel):
        d = d.assign(_c=[rv.compound_colour(c) for c in d["Compound"]])
        dc, do = d[d["Clean"]], d[~d["Clean"] & d["LapTime"].notna()]
        x, y = rv._breaks(dc["LapNumber"], dc["LapTime"])
        ax.plot(x, y, color=la.LINE, linestyle=LINESTYLES[i], linewidth=0.9, zorder=1)
        ax.scatter(dc["LapNumber"], dc["LapTime"], c=dc["_c"].tolist(), marker=MARKERS[i],
                   s=36, edgecolors="none", zorder=3)
        ax.scatter(do["LapNumber"], do["LapTime"], facecolors="none",
                   edgecolors=do["_c"].tolist(), marker=MARKERS[i], s=24,
                   linewidths=0.8, alpha=0.45, zorder=2)
        tr = dc[dc["InTraffic"]]
        if len(tr):
            any_traffic = True
            ax.scatter(tr["LapNumber"], tr["LapTime"], facecolors="none", marker="o", s=110,
                       edgecolors=TRAFFIC_COLOUR, linewidths=1.1, zorder=4)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Lap time (s)")
    ax.grid(alpha=0.3)

    # --- safety car bands and pit lines on every panel
    for kind, a, b in periods:
        for a_ in axs[:, 0]:
            a_.axvspan(a - 0.5, b + 0.5, color=rv.SC_COLOUR,
                       alpha=0.13 if kind == "SC" else 0.07, linewidth=0, zorder=0)
        ax.text((a + b) / 2, 1.012, kind, ha="center", fontsize=8, color=rv.SC_COLOUR,
                transform=ax.get_xaxis_transform())
    for r in pit_list:
        i = names_i[r["Driver"]]
        for a_ in axs[:, 0]:
            a_.axvline(r["Lap"], color=la.TEXT, linestyle=(0, (1, 3)) if i == 0 else (0, (3, 3)),
                       linewidth=0.8, alpha=0.55, zorder=1)
        ax.text(r["Lap"] - 0.35, 0.985, f"{r['Driver']} pit", rotation=90, va="top",
                ha="right", fontsize=7, color=la.TEXT, alpha=0.8,
                transform=ax.get_xaxis_transform())

    # --- tyre stints
    if has_stints:
        s = A["stints"]
        for r in stint_list:
            y = 1 - names_i[r["Driver"]]
            s.barh(y, r["Laps"], left=r["FirstLap"] - 0.5, height=0.72,
                   color=rv.compound_colour(r["Compound"]), edgecolor=la.BG, linewidth=1.6)
            if r["Laps"] >= 4:
                s.text(r["FirstLap"] - 0.5 + r["Laps"] / 2, y,
                       f"{r['Compound'][:1]} {r['Laps']}", ha="center", va="center",
                       fontsize=8, color=la.BG, fontweight="bold")
        s.set_yticks([1, 0])
        s.set_yticklabels(names)
        s.set_ylim(-0.6, 1.6)
        s.set_ylabel("Tyres")
        s.grid(alpha=0.3, axis="x")

    # --- running gap
    if gap is not None:
        g = A["gap"]
        g.axhline(0, color=la.LINE, linewidth=0.8)
        x = np.concatenate([[0], gap.index.to_numpy(float)])
        v = np.concatenate([[0], gap.to_numpy(float)])
        g.fill_between(x, v, 0, where=v <= 0, interpolate=True, color=la.COLOURS["green"], alpha=0.8)
        g.fill_between(x, v, 0, where=v > 0, interpolate=True, color=la.COLOURS["red"], alpha=0.8)
        g.set_ylabel(f"Gap after each lap (s)\n(+ = {names[0]} behind)")
        g.grid(alpha=0.3)

    # --- positions: whole field in the background, the two chosen drivers on top
    last_lap = int(allsel["LapNumber"].max())
    if has_pos:
        pa = A["pos"]
        for c in positions.columns:
            if c not in names:
                pa.plot(positions.index, positions[c], color=OTHER_COLOUR, linewidth=0.8, zorder=1)
        for i, n in enumerate(names):
            if n in positions:
                pa.plot(positions.index, positions[n], color=la.TEXT, linestyle=LINESTYLES[i],
                        linewidth=1.5, marker=MARKERS[i], markersize=3.2, zorder=3)
        for c in positions.columns:
            sv = positions[c].dropna()
            if sv.empty:
                continue
            chosen = c in names
            pa.text(sv.index[-1] + 0.7, sv.iloc[-1], c, fontsize=8 if chosen else 6.5,
                    va="center", clip_on=False, color=la.TEXT if chosen else "#6f9f7a",
                    fontweight="bold" if chosen else "normal")
        worst = int(np.nanmax(positions.to_numpy(float)))
        pa.set_ylim(worst + 0.6, 0.4)
        pa.set_yticks(list(range(1, worst + 1, 1 if worst <= 10 else 2)))
        pa.set_ylabel("Position")
        pa.text(0, 1.02, "grid", ha="center", fontsize=7, color=la.TEXT, alpha=0.8,
                transform=pa.get_xaxis_transform())
        pa.grid(alpha=0.3)
    list(A.values())[-1].set_xlabel("Lap")
    list(A.values())[-1].set_xlim(-0.5 if has_pos else 0.5, last_lap + 0.5)

    # --- legend
    present = sorted({str(c).upper() for d in sel for c in d["Compound"].dropna()},
                     key=lambda c: list(rv.COMPOUND_COLOURS).index(c) if c in rv.COMPOUND_COLOURS else 9)
    handles = [Line2D([], [], color=la.TEXT, marker=MARKERS[i], linestyle=LINESTYLES[i],
                      markersize=6, label=n) for i, n in enumerate(names)]
    handles += [Patch(color=rv.compound_colour(c), label=c.title()) for c in present]
    handles.append(Line2D([], [], color=la.TEXT, marker="o", markerfacecolor="none",
                          linestyle="", alpha=0.5, markersize=6, label="not representative"))
    if any_traffic:
        handles.append(Line2D([], [], color=TRAFFIC_COLOUR, marker="o", markerfacecolor="none",
                              linestyle="", markersize=9, label=f"within {threshold:g}s of car ahead"))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.06),
              ncol=len(handles), fontsize=7.5, frameon=False, columnspacing=0.9,
              handletextpad=0.4)
    ax.set_title(title or "Race view", loc="left", pad=40)
    fig.tight_layout(rect=[0, 0, 0.955 if has_pos else 1, 1])
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_degradation(deg_pts, names, fuel, path=None, title=None):
    """One small panel per stint (a row per driver), same axes in every panel.

    Filled dots are the laps used for the fit, hollow dots are laps left out (traffic),
    the line is the fit. The slope is written inside each panel.
    """
    per = {n: [(r, seg) for r, seg in deg_pts if r["Driver"] == n] for n in names}
    ncols = max(1, max(len(v) for v in per.values()))
    fig, axs = plt.subplots(len(names), ncols, figsize=(3.9 * ncols + 1, 3.3 * len(names) + 1.2),
                            sharex=True, sharey=True, squeeze=False)
    all_y = [y for _, seg in deg_pts for y in seg["Corrected"]]
    ys = all_y          # every clean lap, so hollow (traffic) dots are never cut off
    xmax = max([seg["TyreAge"].max() for _, seg in deg_pts if len(seg)] or [10])
    for i, n in enumerate(names):
        for j in range(ncols):
            ax = axs[i, j]
            if j >= len(per[n]):
                ax.set_visible(False)
                continue
            row, seg = per[n][j]
            col = rv.compound_colour(row["Compound"])
            used, left = seg[seg["Used"]], seg[~seg["Used"]]
            if len(left):
                ax.scatter(left["TyreAge"], left["Corrected"], facecolors="none", edgecolors=col,
                           marker=MARKERS[i], s=26, linewidths=0.9, alpha=0.5, zorder=2)
            ax.scatter(used["TyreAge"], used["Corrected"], color=col, marker=MARKERS[i], s=34,
                       edgecolors="none", zorder=3)
            if pd.notna(row["Slope"]):
                x0, x1 = row["AgeFirst"], row["AgeLast"]
                ax.plot([x0, x1], [row["Intercept"] + row["Slope"] * x0,
                                   row["Intercept"] + row["Slope"] * x1],
                        color=la.TEXT, linestyle="-", linewidth=1.4, zorder=4)
                msg = (f"{row['Slope']:+.3f} s/lap\n({row['SlopeLow']:+.3f} to "
                       f"{row['SlopeHigh']:+.3f})\n{row['N']} laps fitted")
            else:
                msg = ("no fit:\n" + (row["Note"].split(";")[0] or "too few laps")
                       + (f"\n{row['TrafficDropped']} in traffic" if row["TrafficDropped"] else ""))
            ax.text(0.97, 0.05, msg, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=8, color=la.TEXT, linespacing=1.3,
                    bbox=dict(boxstyle="round,pad=0.3", fc=la.BG, ec=la.LINE, alpha=0.85))
            ax.set_title(f"{n}  {row['Compound'].title()}  (stint {row['Stint']})",
                         loc="left", fontsize=10, color=col, pad=5)
            ax.grid(alpha=0.3)
            if ys:
                ax.set_ylim(min(ys) - 0.4, max(ys) + 0.4)
            ax.set_xlim(-0.5, xmax + 1)
            if j == 0:
                ax.set_ylabel("Fuel-corrected lap time (s)" if fuel else "Lap time (s)", fontsize=9)
            if i == len(names) - 1:
                ax.set_xlabel("Tyre age (laps)", fontsize=9)
    fig.suptitle(title or "Tyre degradation", x=0.01, ha="left", fontsize=12, color=la.TEXT)
    fig.text(0.01, 0.925, f"filled = laps used in the fit, hollow = left out (in traffic)  |  "
             f"line = fit  |  fuel correction {fuel:g} s/lap", fontsize=8, color=la.TEXT, alpha=0.8)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- demo race: version 1's, plus positions and intervals ----------

def demo_api2(endpoint, params, cache_dir="cache", raw=()):
    if endpoint not in ("position", "intervals"):
        return rv.demo_api(endpoint, params, cache_dir, raw)
    laps = rv.demo_api("laps", {})
    t0 = pd.Timestamp("2024-03-02T15:03:00+00:00")
    bounds, elapsed = {}, {}
    for num in sorted({r["driver_number"] for r in laps}):
        rows = sorted((r for r in laps if r["driver_number"] == num), key=lambda r: r["lap_number"])
        st = [pd.Timestamp(r["date_start"]) for r in rows]
        en = [st[i + 1] if i + 1 < len(rows) else st[i] + pd.Timedelta(seconds=rows[i]["lap_duration"])
              for i in range(len(rows))]
        bounds[num] = [(t - t0).total_seconds() for t in [st[0]] + en]
        elapsed[num] = np.array(bounds[num][1:]) - bounds[num][0]
    if endpoint == "position":
        grid = {1: 1, 16: 2, 4: 3}
        out = [{"driver_number": n, "position": grid[n],
                "date": (t0 + pd.Timedelta(seconds=bounds[n][0] - 10)).isoformat()} for n in bounds]
        for lap in range(1, 58):
            order = sorted(bounds, key=lambda n: elapsed[n][lap - 1])
            for rank, n in enumerate(order, start=1):
                out.append({"driver_number": n, "position": rank,
                            "date": (t0 + pd.Timedelta(seconds=bounds[n][lap] - 0.5)).isoformat()})
        return out
    num = int(params["driver_number"])
    steps = np.arange(min(b[0] for b in bounds.values()), max(b[-1] for b in bounds.values()), 4.0)
    prog = {n: np.interp(steps, bounds[n], np.arange(len(bounds[n]))) for n in bounds}
    out = []
    for k, T in enumerate(steps):
        if not bounds[num][0] <= T <= bounds[num][-1]:
            continue
        ahead = [n for n in bounds if prog[n][k] > prog[num][k]]
        if not ahead:
            gap = None
        else:
            nxt = min(ahead, key=lambda n: prog[n][k])
            gap = float(T - np.interp(prog[num][k], np.arange(len(bounds[nxt])), bounds[nxt]))
        out.append({"driver_number": num, "interval": gap, "gap_to_leader": None,
                    "date": (t0 + pd.Timedelta(seconds=float(T))).isoformat()})
    return out


# ---------- main ----------

def main():
    p = argparse.ArgumentParser(description="Whole-race view v2: v1 plus positions, "
                                "tyre degradation, traffic and pit loss.")
    p.add_argument("--demo", action="store_true", help="use a made-up race (no internet)")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--gp", default="Bahrain")
    p.add_argument("--session", default="R", help="R race (default) or S sprint")
    p.add_argument("--driver", default="VER")
    p.add_argument("--ref-driver", default="LEC")
    p.add_argument("--quick", type=float, default=1.07,
                   help="drop laps slower than this multiple of the session's fastest lap "
                        "(default 1.07; 0 keeps every lap)")
    p.add_argument("--fuel", type=float, default=0.05,
                   help="assumed lap-time gain per lap of fuel burned, in seconds (default "
                        "0.05; 0 = no correction)")
    p.add_argument("--traffic", type=float, default=1.5,
                   help="gap to the car ahead (s) under which a lap counts as in traffic "
                        "(default 1.5; 0 = off)")
    p.add_argument("--keep-traffic", action="store_true",
                   help="keep in-traffic laps in the degradation fits")
    p.add_argument("--min-stint-laps", type=int, default=5,
                   help="fewest usable laps for a degradation fit (default 5)")
    p.add_argument("--out", default="race_view_v2.png")
    a = p.parse_args()

    if a.demo:
        la._openf1_get = demo_api2
        a.year, a.gp = 2024, "Demo"
    data = rv.load_race(a.year, a.gp, a.session)
    laps = data["laps"]
    drivers = [a.driver.upper(), a.ref_driver.upper()]
    available = sorted(laps["Driver"].unique())
    for d in drivers:
        if d not in available:
            raise SystemExit(f"Driver '{d}' is not in this session. Available: {', '.join(available)}")
    if drivers[0] == drivers[1]:
        raise SystemExit("Pick two different drivers.")

    last_lap = int(laps["LapNumber"].max())
    periods = rv.neutralisation_periods(data["control"], last_lap)
    laps, fastest = rv.flag_laps(laps, periods, a.quick)
    sel = [laps[laps["Driver"] == d].sort_values("LapNumber") for d in drivers]

    print(f"\n{drivers[0]} vs {drivers[1]}, {last_lap} laps. "
          f"Session fastest representative lap: {rv._t(fastest)}"
          + (f"; quick-lap limit {a.quick:.2f}x = {rv._t(a.quick * fastest)}" if a.quick else ""))
    if periods:
        print("Safety car / VSC: " + "; ".join(f"{k} laps {x}-{y}" for k, x, y in periods))

    # extra data: positions (everyone) and gap to the car ahead (the two drivers)
    numbers = [int(laps.loc[laps["Driver"] == d, "driver_number"].iloc[0]) for d in drivers]
    positions_raw, intervals = load_extras(data["info"]["session_key"], numbers)
    pos_table = lap_positions(laps, positions_raw)
    sel = [add_traffic(d, intervals[n] if a.traffic else None, a.traffic)
           for d, n in zip(sel, numbers)]

    for d, df in zip(drivers, sel):
        neutral = df["Neutralised"]
        pit = (df["IsPitOut"] | df["IsInLap"]) & ~neutral
        first = (df["LapNumber"] == 1) & ~neutral & ~pit
        slow = df["Slow"] & ~neutral & ~pit & ~first
        line = (f"{d}: {int(df['Clean'].sum())} of {len(df)} laps are representative "
                f"(left out: {int(neutral.sum())} under SC/VSC, {int(pit.sum())} in/out laps, "
                f"{int(first.sum())} lap 1, {int(slow.sum())} slow)")
        if a.traffic:
            known = int((df["Clean"] & df["GapAhead"].notna()).sum())
            heavy = int((df["Clean"] & df["InTraffic"]).sum())
            line += (f"; {heavy} of those within {a.traffic:g}s of the car ahead "
                     f"({known} had gap data)")
        print(line)
    if a.traffic and not any(df["GapAhead"].notna().any() for df in sel):
        print("Note: no gap-to-car-ahead data, so nothing is flagged as traffic.")
    if pos_table is None:
        print("Note: no position data, so the position panel is skipped.")

    stint_list = rv.stint_rows(data["stints"], laps, drivers)
    pit_list = rv.pit_rows(data["pits"], laps, drivers)
    rv.print_stints(stint_list)
    rv.print_pits(pit_list)
    losses = pit_loss(sel, drivers)
    print_pit_loss(losses)
    print_positions(pos_table, drivers, last_lap)

    deg_rows, deg_pts = degradation(sel, drivers, stint_list, a.fuel, a.min_stint_laps,
                                    drop_traffic=not a.keep_traffic and bool(a.traffic))
    print_degradation(deg_rows, a.fuel, not a.keep_traffic and bool(a.traffic))

    gap = None
    (c1, m1), (c2, m2) = rv.race_clock(sel[0]), rv.race_clock(sel[1])
    if m1 or m2:
        print(f"\nNote: {m1 + m2} missing lap time(s) were estimated from timestamps "
              "or the driver's typical lap, so the gap chart is approximate there.")
    common = min(len(c1), len(c2))
    if common >= 2:
        gap = (c1.iloc[:common] - c2.iloc[:common])
        print(f"Gap after lap {common}: {gap.iloc[-1]:+.1f}s "
              f"({drivers[0]} {'behind' if gap.iloc[-1] > 0 else 'ahead of'} {drivers[1]})")

    title = f"{a.gp} {a.year} race: {drivers[0]} vs {drivers[1]}" if not a.demo else "Demo race"
    fig = plot_race2(sel, drivers, periods, stint_list, pit_list, gap, fastest, a.quick,
                     pos_table, a.traffic, a.out, title)
    plt.close(fig)
    base = os.path.splitext(a.out)[0]
    saved = [a.out]
    if any(pd.notna(r["Slope"]) for r in deg_rows):
        fig = plot_degradation(deg_pts, drivers, a.fuel, base + "_deg.png",
                               f"{title}: tyre degradation")
        plt.close(fig)
        saved.append(base + "_deg.png")

    cols = ["Driver", "LapNumber", "LapTime", "Compound", "TyreAge", "IsPitOut", "IsInLap",
            "Neutralised", "Slow", "Clean", "GapAhead", "InTraffic"]
    pd.concat(sel)[[c for c in cols if c in sel[0]]].to_csv(base + "_laps.csv", index=False)
    pd.DataFrame(stint_list).round(3).to_csv(base + "_stints.csv", index=False)
    pd.DataFrame(pit_list).round(3).to_csv(base + "_pits.csv", index=False)
    pd.DataFrame(losses).round(3).to_csv(base + "_pitloss.csv", index=False)
    pd.DataFrame(deg_rows).drop(columns=["Intercept"], errors="ignore").round(4).to_csv(
        base + "_deg.csv", index=False)
    tables = ["_laps", "_stints", "_pits", "_pitloss", "_deg"]
    if pos_table is not None:
        pos_table.to_csv(base + "_positions.csv", index_label="Lap")
        tables.append("_positions")
    print("\nSaved charts: " + ", ".join(saved))
    print("Saved tables: " + ", ".join(base + t + ".csv" for t in tables))


if __name__ == "__main__":
    main()
