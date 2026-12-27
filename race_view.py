"""Race view (version 1): pace, tyre stints, pit stops, safety cars and the running gap.

Compares two drivers over a whole race. Needs lap_analyser_upgraded.py in the
same folder (it supplies the OpenF1 loader and the night-mode theme).

Usage:
    python race_view.py --demo
    python race_view.py --year 2024 --gp Bahrain --session R --driver VER --ref-driver LEC

    --quick 1.07   laps slower than 107% of the session's fastest lap are left
                   off the pace chart and out of the averages (0 keeps every lap)
    --out name.png chart file; tables are saved next to it as name_laps.csv,
                   name_stints.csv and name_pits.csv

What the chart shows (top to bottom):
    1. Lap time against lap number. Colour = tyre compound (neon red soft,
       yellow medium, white hard, green intermediate, blue wet). Circle = first
       driver, diamond = second. Faded hollow markers are laps that say little
       about pace: lap 1, in- and out-laps, safety car / VSC laps, slow laps.
       Dotted lines mark pit stops; yellow bands are safety car / VSC periods.
    2. Tyre stints for both drivers.
    3. Running gap after each lap (+ = first driver behind).

Data: OpenF1 (free, 2023 onwards, no account).
"""
import argparse
import os
import urllib.error

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import lap_analyser_upgraded as la

COMPOUND_COLOURS = {          # neon versions of the usual tyre colours
    "SOFT": "#ff2a4d", "MEDIUM": "#fff01f", "HARD": "#f2f2f2",
    "INTERMEDIATE": "#39ff14", "WET": "#1f8bff",
}
UNKNOWN_COLOUR = "#8a8a8a"
SC_COLOUR = "#fff01f"
MARKERS = ("o", "D")          # first driver, second driver
LINESTYLES = ("-", "--")


def compound_colour(compound):
    return COMPOUND_COLOURS.get(str(compound).upper(), UNKNOWN_COLOUR)


# ---------- loading ----------

def find_session(year, gp, code):
    name = la.SESSION_NAMES.get(code.upper(), code)
    sessions = la._openf1_get("sessions", {"year": year, "session_name": name})
    fields = ("country_name", "location", "circuit_short_name")
    match = [s for s in sessions
             if gp.lower() in " ".join(str(s.get(k, "")) for k in fields).lower()]
    if not match:
        places = sorted({s.get("country_name", "?") for s in sessions})
        raise SystemExit(f"No {name} session found for '{gp}' in {year}. "
                         f"Try one of: {', '.join(places)}")
    return match[0]


def _optional(endpoint, key, what):
    """An endpoint we can live without: return an empty table if it fails."""
    try:
        return pd.DataFrame(la._openf1_get(endpoint, {"session_key": key}))
    except (urllib.error.URLError, ValueError) as err:
        print(f"Note: {what} unavailable ({err}); continuing without it.")
        return pd.DataFrame()


def load_race(year, gp, code):
    """Return dict: laps (every lap, with tyre info), stints, pits, control, info."""
    sess = find_session(year, gp, code)
    key = sess["session_key"]
    print(f"Using OpenF1 session {key}: {sess.get('country_name')} "
          f"{sess.get('session_name')} {year}")
    acronym = {d["driver_number"]: d.get("name_acronym") or str(d["driver_number"])
               for d in la._openf1_get("drivers", {"session_key": key})}
    laps = pd.DataFrame(la._openf1_get("laps", {"session_key": key}))
    if laps.empty:
        raise SystemExit("OpenF1 has no lap data for this session.")
    laps = laps.rename(columns={"lap_number": "LapNumber"})
    laps["Driver"] = laps["driver_number"].map(acronym)
    if "is_pit_out_lap" not in laps:
        laps["is_pit_out_lap"] = False
    laps["IsPitOut"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    laps = la.mark_in_laps(laps)          # sets IsInLap, resets the index
    laps = la.add_tyre_info(laps, key)    # Compound, TyreAge
    laps["LapTime"] = (pd.to_numeric(laps["lap_duration"], errors="coerce")
                       if "lap_duration" in laps else np.nan)
    laps["date_start"] = (pd.to_datetime(laps["date_start"], utc=True,
                                         format="ISO8601", errors="coerce")
                          if "date_start" in laps else pd.NaT)
    return {"laps": laps.dropna(subset=["Driver"]).reset_index(drop=True),
            "stints": _optional("stints", key, "stint data"),
            "pits": _optional("pit", key, "pit stop data"),
            "control": _optional("race_control", key, "race control messages"),
            "info": sess}


# ---------- safety car periods, lap flags ----------

def neutralisation_periods(control, last_lap):
    """[(kind, first_lap, last_lap)] for SC and VSC, from race-control messages.

    Looks for the standard messages: 'SAFETY CAR DEPLOYED', 'SAFETY CAR IN THIS
    LAP', 'VIRTUAL SAFETY CAR DEPLOYED' and 'VIRTUAL SAFETY CAR ENDING'.
    """
    if control.empty or "message" not in control:
        return []
    df = control.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601", errors="coerce")
    periods, kind, start = [], None, None
    for _, r in df.sort_values("date").iterrows():
        msg, lap = str(r.get("message", "")).upper(), r.get("lap_number")
        if pd.isna(lap):
            continue
        lap = int(lap)
        if "VIRTUAL SAFETY CAR" in msg:
            if "DEPLOYED" in msg and kind is None:
                kind, start = "VSC", lap
            elif "ENDING" in msg and kind == "VSC":
                periods.append(("VSC", start, lap))
                kind = None
        elif "SAFETY CAR" in msg:
            if "DEPLOYED" in msg:
                if kind == "VSC":                 # VSC turned into a full safety car
                    periods.append(("VSC", start, lap))
                if kind != "SC":
                    kind, start = "SC", lap
            elif "IN THIS LAP" in msg and kind == "SC":
                periods.append(("SC", start, lap))
                kind = None
    if kind:
        periods.append((kind, start, last_lap))
    return periods


def flag_laps(laps, periods, quick):
    """Add Neutralised, Slow and Clean columns. Returns (laps, fastest_lap_time)."""
    laps = laps.copy()
    laps["Neutralised"] = False
    for _, a, b in periods:
        laps.loc[laps["LapNumber"].between(a, b), "Neutralised"] = True
    ok = (~laps["IsPitOut"] & ~laps["IsInLap"] & (laps["LapNumber"] > 1)
          & ~laps["Neutralised"] & laps["LapTime"].notna())
    fastest = float(laps.loc[ok, "LapTime"].min()) if ok.any() else float("nan")
    laps["Slow"] = (laps["LapTime"] > quick * fastest) if quick else False
    laps["Clean"] = ok & ~laps["Slow"]
    return laps, fastest


def race_clock(d):
    """Elapsed race time after each lap (s). Returns (series by lap, laps estimated)."""
    d = d.sort_values("LapNumber").set_index("LapNumber")
    last = int(d.index.max())
    t = d["LapTime"].reindex(range(1, last + 1))
    missing = int(t.isna().sum())
    if missing:
        start = d["date_start"].reindex(range(1, last + 2))
        approx = (start.shift(-1) - start).dt.total_seconds().reindex(t.index)
        t = t.fillna(approx)
        median = d.loc[d["Clean"], "LapTime"].median()
        t = t.fillna(median if pd.notna(median) else d["LapTime"].median())
    return t.cumsum(), missing


# ---------- tables ----------

def stint_rows(stints, laps, drivers):
    rows = []
    if stints.empty:
        return rows
    for drv in drivers:
        d = laps[laps["Driver"] == drv]
        if d.empty:
            continue
        num, last = d["driver_number"].iloc[0], int(d["LapNumber"].max())
        s = stints[stints["driver_number"] == num].sort_values("lap_start")
        for i, (_, r) in enumerate(s.iterrows(), start=1):
            a = int(r["lap_start"])
            b = int(r["lap_end"]) if pd.notna(r.get("lap_end")) else last
            seg = d[d["LapNumber"].between(a, b)]
            clean = seg[seg["Clean"]]
            age0 = r.get("tyre_age_at_start")
            age0 = 0 if pd.isna(age0) else int(age0)
            rows.append({
                "Driver": drv,
                "Stint": int(r["stint_number"]) if pd.notna(r.get("stint_number")) else i,
                "Compound": str(r.get("compound", "?")).upper(),
                "FirstLap": a, "LastLap": b, "Laps": b - a + 1,
                "AgeStart": age0, "AgeEnd": age0 + (b - a),
                "CleanLaps": len(clean),
                "AvgClean": float(clean["LapTime"].mean()) if len(clean) else np.nan,
                "BestClean": float(clean["LapTime"].min()) if len(clean) else np.nan,
            })
    return rows


def pit_rows(pits, laps, drivers):
    if pits.empty:
        return []
    num_of = laps.drop_duplicates("Driver").set_index("Driver")["driver_number"]
    rows = []
    for drv in drivers:
        if drv not in num_of:
            continue
        p = pits[pits["driver_number"] == num_of[drv]].sort_values("lap_number")
        for _, r in p.iterrows():
            lane = r.get("lane_duration")
            if pd.isna(lane):
                lane = r.get("pit_duration")
            rows.append({"Driver": drv, "Lap": int(r["lap_number"]),
                         "PitLane_s": float(lane) if pd.notna(lane) else np.nan,
                         "Stationary_s": float(r["stop_duration"])
                         if pd.notna(r.get("stop_duration")) else np.nan})
    return rows


def _t(x):
    return "-" if pd.isna(x) else la.fmt_time(x)


def _s(x):
    return "-" if pd.isna(x) else f"{x:.1f}s"


def print_stints(rows):
    if not rows:
        return
    print("\nStints")
    print(f"{'Driver':<7}{'Stint':>5}  {'Compound':<13}{'Laps':<9}{'N':>3}  "
          f"{'Tyre age':<9}{'Clean':>6}  {'Avg clean':<10}{'Best clean':<10}")
    for r in rows:
        print(f"{r['Driver']:<7}{r['Stint']:>5}  {r['Compound']:<13}"
              f"{str(r['FirstLap']) + '-' + str(r['LastLap']):<9}{r['Laps']:>3}  "
              f"{str(r['AgeStart']) + '->' + str(r['AgeEnd']):<9}{r['CleanLaps']:>6}  "
              f"{_t(r['AvgClean']):<10}{_t(r['BestClean']):<10}")
    print("(Clean = not lap 1, an in- or out-lap, under safety car / VSC, or slower "
          "than the quick-lap limit. Different compounds and fuel loads are not a "
          "fair pace comparison on their own.)")


def print_pits(rows):
    if not rows:
        return
    print("\nPit stops")
    print(f"{'Driver':<7}{'Lap':>4}  {'Pit lane':>9}  {'Stationary':>10}")
    for r in rows:
        print(f"{r['Driver']:<7}{r['Lap']:>4}  {_s(r['PitLane_s']):>9}  "
              f"{_s(r['Stationary_s']):>10}")


# ---------- chart ----------

def _breaks(x, y):
    """Insert NaN where laps are missing so a line does not join across a pit stop."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cut = np.flatnonzero(np.diff(x) > 1) + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def plot_race(sel, names, periods, stint_list, pit_list, gap, fastest, quick,
              path=None, title=None):
    """sel: [laps of driver 1, laps of driver 2]; gap: Series by lap (or None)."""
    has_stints = bool(stint_list)
    panels = ["pace"] + (["stints"] if has_stints else []) + (["gap"] if gap is not None else [])
    ratios = {"pace": 3.4, "stints": 0.9, "gap": 1.5}
    fig, axs = plt.subplots(len(panels), 1, figsize=(11, 4 + 2.2 * len(panels)),
                            sharex=True, squeeze=False,
                            gridspec_kw={"height_ratios": [ratios[p] for p in panels]})
    A = dict(zip(panels, axs[:, 0]))
    ax = A["pace"]

    # --- lap times
    clean_all = pd.concat(sel)
    clean_all = clean_all[clean_all["Clean"]]
    lo = (clean_all["LapTime"].min() if len(clean_all) else fastest) - 0.6
    ceiling = pd.concat(sel)["LapTime"].max() + 0.5
    if quick:
        ceiling = min(ceiling, quick * fastest + 0.4)
    hi = min(ceiling, (clean_all["LapTime"].max() if len(clean_all) else fastest) + 3.5)
    for i, d in enumerate(sel):
        cols = [compound_colour(c) for c in d["Compound"]]
        d = d.assign(_c=cols)
        dc, do = d[d["Clean"]], d[~d["Clean"] & d["LapTime"].notna()]
        x, y = _breaks(dc["LapNumber"], dc["LapTime"])
        ax.plot(x, y, color=la.LINE, linestyle=LINESTYLES[i], linewidth=0.9, zorder=1)
        ax.scatter(dc["LapNumber"], dc["LapTime"], c=dc["_c"].tolist(), marker=MARKERS[i],
                   s=36, edgecolors="none", zorder=3)
        ax.scatter(do["LapNumber"], do["LapTime"], facecolors="none",
                   edgecolors=do["_c"].tolist(), marker=MARKERS[i], s=24,
                   linewidths=0.8, alpha=0.45, zorder=2)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Lap time (s)")
    ax.grid(alpha=0.3)

    # --- safety car / VSC bands and pit stop lines, on every panel
    for kind, a, b in periods:
        for a_ in axs[:, 0]:
            a_.axvspan(a - 0.5, b + 0.5, color=SC_COLOUR,
                       alpha=0.13 if kind == "SC" else 0.07, linewidth=0, zorder=0)
        ax.text((a + b) / 2, 1.012, kind, ha="center", fontsize=8, color=SC_COLOUR,
                transform=ax.get_xaxis_transform())
    names_i = {n: i for i, n in enumerate(names)}
    for r in pit_list:
        i = names_i[r["Driver"]]
        for a_ in axs[:, 0]:
            a_.axvline(r["Lap"], color=la.TEXT, linestyle=(0, (1, 3)) if i == 0 else (0, (3, 3)),
                       linewidth=0.8, alpha=0.55, zorder=1)
        ax.text(r["Lap"] - 0.35, 0.985 - 0.0 * i, f"{r['Driver']} pit", rotation=90,
                va="top", ha="right", fontsize=7, color=la.TEXT, alpha=0.8,
                transform=ax.get_xaxis_transform())

    # --- tyre stints
    if has_stints:
        s = A["stints"]
        for r in stint_list:
            y = 1 - names_i[r["Driver"]]
            s.barh(y, r["Laps"], left=r["FirstLap"] - 0.5, height=0.72,
                   color=compound_colour(r["Compound"]), edgecolor=la.BG, linewidth=1.6)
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
    list(A.values())[-1].set_xlabel("Lap")
    list(A.values())[-1].set_xlim(0.5, max(d["LapNumber"].max() for d in sel) + 0.5)

    # --- legend
    present = sorted({str(c).upper() for d in sel for c in d["Compound"].dropna()},
                     key=lambda c: list(COMPOUND_COLOURS).index(c) if c in COMPOUND_COLOURS else 9)
    handles = [Line2D([], [], color=la.TEXT, marker=MARKERS[i], linestyle=LINESTYLES[i],
                      markersize=6, label=n) for i, n in enumerate(names)]
    handles += [Patch(color=compound_colour(c), label=c.title()) for c in present]
    handles.append(Line2D([], [], color=la.TEXT, marker="o", markerfacecolor="none",
                          linestyle="", alpha=0.5, markersize=6, label="not representative"))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.06),
              ncol=len(handles), fontsize=8, frameon=False, columnspacing=1.0,
              handletextpad=0.4)
    ax.set_title(title or "Race view", loc="left", pad=40)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- demo race (synthetic, shaped like the OpenF1 responses) ----------

def demo_api(endpoint, params, cache_dir="cache", raw=()):
    """Stands in for the OpenF1 API in --demo mode, with a made-up 57-lap race."""
    n_laps, key = 57, 9999
    drivers = {1: "VER", 16: "LEC", 4: "NOR"}
    plan = {   # (compound, first lap, last lap)
        1: [("SOFT", 1, 14), ("HARD", 15, 36), ("MEDIUM", 37, 57)],
        16: [("MEDIUM", 1, 19), ("HARD", 20, 57)],
        4: [("SOFT", 1, 12), ("HARD", 13, 57)],
    }
    base = {"SOFT": 93.2, "MEDIUM": 93.7, "HARD": 94.3}
    deg = {"SOFT": 0.09, "MEDIUM": 0.05, "HARD": 0.03}
    offset = {1: -0.15, 16: 0.0, 4: 0.10}
    sc, vsc = range(24, 28), range(41, 43)
    rng = np.random.default_rng(7)
    t0 = pd.Timestamp("2024-03-02T15:03:00+00:00")

    laps, stints, pits = [], [], []
    for num, stl in plan.items():
        clock = t0 + pd.Timedelta(seconds=float(num) * 0.3)
        for s_idx, (comp, a, b) in enumerate(stl, start=1):
            stints.append({"driver_number": num, "stint_number": s_idx, "compound": comp,
                           "lap_start": a, "lap_end": None if b == n_laps else b,
                           "tyre_age_at_start": 0, "session_key": key})
            if b < n_laps:
                pits.append({"driver_number": num, "lap_number": b, "lane_duration": 21.5 + rng.normal(0, .4),
                             "stop_duration": 2.4 + abs(rng.normal(0, .2)), "session_key": key,
                             "date": (t0 + pd.Timedelta(minutes=b * 1.6)).isoformat()})
        for lap in range(1, n_laps + 1):
            comp, a, b = next(s for s in stl if s[1] <= lap <= s[2])
            t = (base[comp] + deg[comp] * (lap - a) + 0.035 * (n_laps - lap)
                 + offset[num] + rng.normal(0, 0.12))
            out_lap = any(s[1] == lap for s in stl[1:])
            in_lap = any(s[2] == lap for s in stl[:-1])
            if lap == 1:
                t += 6.0
            if in_lap:
                t += 2.5
            if out_lap:
                t += 19.0
            if lap in sc:
                t = 135.0 + rng.normal(0, 0.5)
            elif lap in vsc:
                t = 118.0 + rng.normal(0, 0.5)
            laps.append({"driver_number": num, "lap_number": lap, "lap_duration": float(t),
                         "duration_sector_1": None if lap == 1 else float(t * 0.31),
                         "duration_sector_2": float(t * 0.41), "duration_sector_3": float(t * 0.28),
                         "is_pit_out_lap": bool(out_lap), "session_key": key,
                         "date_start": clock.isoformat()})
            clock += pd.Timedelta(seconds=float(t))
    for r in laps:   # a missing lap time, to exercise the estimate from timestamps
        if r["driver_number"] == 1 and r["lap_number"] == 1:
            r["lap_duration"] = None
    control = [
        {"category": "Flag", "flag": "GREEN", "message": "GREEN LIGHT - PIT EXIT OPEN", "lap_number": 1},
        {"category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "lap_number": 24},
        {"category": "SafetyCar", "message": "SAFETY CAR IN THIS LAP", "lap_number": 27},
        {"category": "SafetyCar", "message": "VIRTUAL SAFETY CAR DEPLOYED", "lap_number": 41},
        {"category": "SafetyCar", "message": "VIRTUAL SAFETY CAR ENDING", "lap_number": 42},
    ]
    for i, r in enumerate(control):
        r["date"] = (t0 + pd.Timedelta(minutes=i * 10 + 1)).isoformat()
        r["session_key"] = key
    if endpoint == "sessions":
        return [{"session_key": key, "session_name": "Race", "country_name": "Demoland",
                 "location": "Demo", "circuit_short_name": "Demo Circuit"}]
    return {"drivers": [{"driver_number": n, "name_acronym": a} for n, a in drivers.items()],
            "laps": laps, "stints": stints, "pit": pits, "race_control": control}[endpoint]


# ---------- main ----------

def main():
    p = argparse.ArgumentParser(description="Whole-race view: pace, stints, pits, safety cars, gap.")
    p.add_argument("--demo", action="store_true", help="use a made-up race (no internet)")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--gp", default="Bahrain")
    p.add_argument("--session", default="R", help="R race (default) or S sprint")
    p.add_argument("--driver", default="VER")
    p.add_argument("--ref-driver", default="LEC")
    p.add_argument("--quick", type=float, default=1.07,
                   help="drop laps slower than this multiple of the session's fastest "
                        "lap (default 1.07; 0 keeps every lap)")
    p.add_argument("--out", default="race_view.png")
    a = p.parse_args()

    if a.demo:
        la._openf1_get = demo_api
        a.year, a.gp = 2024, "Demo"
    data = load_race(a.year, a.gp, a.session)
    laps = data["laps"]
    drivers = [a.driver.upper(), a.ref_driver.upper()]
    available = sorted(laps["Driver"].unique())
    for d in drivers:
        if d not in available:
            raise SystemExit(f"Driver '{d}' is not in this session. Available: {', '.join(available)}")
    if drivers[0] == drivers[1]:
        raise SystemExit("Pick two different drivers.")

    last_lap = int(laps["LapNumber"].max())
    periods = neutralisation_periods(data["control"], last_lap)
    laps, fastest = flag_laps(laps, periods, a.quick)
    sel = [laps[laps["Driver"] == d].sort_values("LapNumber") for d in drivers]

    print(f"\n{drivers[0]} vs {drivers[1]}, {last_lap} laps. "
          f"Session fastest representative lap: {_t(fastest)}"
          + (f"; quick-lap limit {a.quick:.2f}x = {_t(a.quick * fastest)}" if a.quick else ""))
    if periods:
        print("Safety car / VSC: " + "; ".join(f"{k} laps {x}-{y}" for k, x, y in periods))
    for d, df in zip(drivers, sel):
        neutral = df["Neutralised"]
        pit = (df["IsPitOut"] | df["IsInLap"]) & ~neutral
        first = (df["LapNumber"] == 1) & ~neutral & ~pit
        slow = df["Slow"] & ~neutral & ~pit & ~first
        print(f"{d}: {int(df['Clean'].sum())} of {len(df)} laps are representative "
              f"(left out: {int(neutral.sum())} under SC/VSC, {int(pit.sum())} in/out laps, "
              f"{int(first.sum())} lap 1, {int(slow.sum())} slow)")

    stint_list = stint_rows(data["stints"], laps, drivers)
    pit_list = pit_rows(data["pits"], laps, drivers)
    print_stints(stint_list)
    print_pits(pit_list)

    gap = None
    (c1, m1), (c2, m2) = race_clock(sel[0]), race_clock(sel[1])
    if m1 or m2:
        print(f"\nNote: {m1 + m2} missing lap time(s) were estimated from timestamps "
              "or the driver's typical lap, so the gap chart is approximate there.")
    common = min(len(c1), len(c2))
    if common >= 2:
        gap = (c1.iloc[:common] - c2.iloc[:common])
        print(f"Gap after lap {common}: {gap.iloc[-1]:+.1f}s "
              f"({drivers[0]} {'behind' if gap.iloc[-1] > 0 else 'ahead of'} {drivers[1]})")

    title = f"{a.gp} {a.year} race: {drivers[0]} vs {drivers[1]}" if not a.demo else "Demo race"
    fig = plot_race(sel, drivers, periods, stint_list, pit_list, gap, fastest, a.quick,
                    a.out, title)
    plt.close(fig)

    base = os.path.splitext(a.out)[0]
    cols = ["Driver", "LapNumber", "LapTime", "Compound", "TyreAge", "IsPitOut", "IsInLap",
            "Neutralised", "Slow", "Clean"]
    pd.concat(sel)[[c for c in cols if c in sel[0]]].to_csv(base + "_laps.csv", index=False)
    pd.DataFrame(stint_list).round(3).to_csv(base + "_stints.csv", index=False)
    pd.DataFrame(pit_list).round(3).to_csv(base + "_pits.csv", index=False)
    print(f"\nSaved chart: {a.out}\nSaved tables: {base}_laps.csv, {base}_stints.csv, {base}_pits.csv")


if __name__ == "__main__":
    main()
