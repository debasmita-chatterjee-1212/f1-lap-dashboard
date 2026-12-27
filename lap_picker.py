"""Lap picker: list a driver's laps and choose one by number, rule or prompt.

Used by track_map.py (--list-laps, --pick, and the lap rules below), and it also
runs on its own:

    python lap_picker.py --year 2024 --gp Bahrain --session Q --driver LEC

Lap rules (anywhere a lap number is accepted):
    39            lap number 39
    fastest       fastest clean lap of the session
    fastest:SOFT  fastest clean lap on that compound (SOFT, MEDIUM, HARD, ...)
    run:3         fastest clean lap in the driver's 3rd run (a run starts at each
                  pit exit; the first run starts with the driver's first lap)
    after:40      fastest clean lap that started 40 or more minutes after the first
                  lap of the session (qualifying: after:40 is roughly "Q3")
    before:20     fastest clean lap that started less than 20 minutes in
"Clean" means: not an in-lap or out-lap and no sector under 85% of the median
(the same filter as the lap analyser).
"""
import argparse

import numpy as np
import pandas as pd

import lap_analyser_upgraded as la

RULES_HELP = ("a lap number, or a rule: fastest | fastest:SOFT | run:N | after:MINUTES | "
              "before:MINUTES")


def _minutes_since_start(laps):
    """Minutes from the session's first lap start to each lap's start (NaN if unknown)."""
    if "date_start" not in laps:
        return pd.Series(np.nan, index=laps.index)
    t = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601", errors="coerce")
    first = t.min()
    return (t - first).dt.total_seconds() / 60.0 if pd.notna(first) else pd.Series(np.nan, index=laps.index)


def add_run_and_minutes(laps):
    """Add Run (1, 2, ... per driver) and Minute (since the first lap of the session)."""
    laps = laps.copy()
    laps["Minute"] = _minutes_since_start(laps)
    laps = laps.sort_values(["Driver", "LapNumber"])
    out = pd.Series(1, index=laps.index, dtype=int)
    for drv, g in laps.groupby("Driver", sort=False):
        pit_out = g["IsPitOut"].astype(bool) if "IsPitOut" in g else pd.Series(False, index=g.index)
        prev_in = (g["IsInLap"].astype(bool).shift(1, fill_value=False)
                   if "IsInLap" in g else pd.Series(False, index=g.index))
        start = (pit_out | prev_in).astype(int)
        out.loc[g.index] = 1 + start.cumsum() - (start.iloc[0] if len(start) else 0)
    laps["Run"] = out
    return laps.sort_index()


def lap_table(laps, valid, driver):
    """One row per lap for one driver, with flags. Returns a DataFrame."""
    g = laps[laps.Driver == driver].sort_values("LapNumber")
    if g.empty:
        raise SystemExit(f"No laps found for driver '{driver}'. Available: "
                         f"{', '.join(sorted(laps.Driver.dropna().unique()))}")
    v = valid[valid.Driver == driver]
    best = float(v.LapTotal.min()) if len(v) else float("nan")
    rows = []
    for _, r in g.iterrows():
        flags = []
        if bool(r.get("IsPitOut", False)):
            flags.append("OUT")
        if bool(r.get("IsInLap", False)):
            flags.append("IN")
        if int(r.LapNumber) == 1:
            flags.append("L1")
        if pd.notna(best) and r.LapTotal > 1.07 * best:
            flags.append("SLOW")
        if pd.notna(best) and abs(r.LapTotal - best) < 1e-9 and len(v):
            flags.append("BEST")
        age = r.get("TyreAge")
        rows.append({
            "Lap": int(r.LapNumber), "Time": float(r.LapTotal),
            "Behind best": float(r.LapTotal - best) if pd.notna(best) else float("nan"),
            "Tyre": "" if pd.isna(r.get("Compound")) else str(r.get("Compound")).title(),
            "Age": "" if pd.isna(age) else int(age),
            "Run": int(r.get("Run", 1)), "Minute": r.get("Minute", np.nan),
            "Flags": " ".join(flags)})
    return pd.DataFrame(rows)


def print_lap_table(tbl, driver):
    print(f"\nLaps for {driver} (BEST = fastest clean lap; OUT/IN = pit laps; "
          f"SLOW = over 7% off best; Minute = start time since the session's first lap)")
    print(f"{'Lap':>4}  {'Time':>8}  {'Behind':>7}  {'Tyre':<12}{'Age':>4}  {'Run':>3}  {'Minute':>6}  Flags")
    for r in tbl.itertuples(index=False):
        behind = "" if pd.isna(r[2]) else f"+{r[2]:.3f}" if r[2] > 0 else "0.000"
        minute = "" if pd.isna(r.Minute) else f"{r.Minute:.1f}"
        print(f"{r.Lap:>4}  {la.fmt_time(r.Time):>8}  {behind:>7}  {r.Tyre:<12}{r.Age!s:>4}  "
              f"{r.Run:>3}  {minute:>6}  {r.Flags}")
    print()


def resolve_lap(laps, valid, driver, spec):
    """Turn a lap rule into a lap number (as text). Exits with a clear message if it fails."""
    spec = str(spec).strip()
    low = spec.lower()
    mine = laps[laps.Driver == driver]
    if mine.empty:
        raise SystemExit(f"No laps found for driver '{driver}'. Available: "
                         f"{', '.join(sorted(laps.Driver.dropna().unique()))}")
    if low.isdigit():
        if int(low) not in set(mine.LapNumber.astype(int)):
            raise SystemExit(f"{driver} has no lap {int(low)} with all three sector times. "
                             f"Use --list-laps {driver} to see the laps.")
        return str(int(low))
    pool = valid[valid.Driver == driver]
    if low == "fastest":
        return low                                 # pick_lap already handles it
    if ":" not in low:
        raise SystemExit(f"Lap '{spec}' not understood. Use {RULES_HELP}.")
    kind, _, arg = low.partition(":")
    arg = arg.strip()
    if kind == "fastest":
        sub = pool[pool.Compound.astype(str).str.lower() == arg] if "Compound" in pool else pool.iloc[0:0]
        what = f"on the {arg.upper()} compound"
    elif kind == "run":
        if not arg.isdigit():
            raise SystemExit("run:N needs a number, for example run:3.")
        sub = pool[pool.Run == int(arg)]
        what = f"in run {arg}"
    elif kind in ("after", "before"):
        try:
            minute = float(arg)
        except ValueError:
            raise SystemExit(f"{kind}:MINUTES needs a number, for example {kind}:40.")
        sub = pool[pool.Minute >= minute] if kind == "after" else pool[pool.Minute < minute]
        what = f"that started {kind} minute {arg}"
    else:
        raise SystemExit(f"Lap rule '{spec}' not understood. Use {RULES_HELP}.")
    if sub.empty:
        raise SystemExit(f"{driver} has no clean lap {what}. Use --list-laps {driver} to see "
                         "the laps and which rules can match.")
    best = sub.loc[sub.LapTotal.idxmin()]
    print(f"Rule '{spec}' for {driver}: lap {int(best.LapNumber)}, "
          f"{la.fmt_time(float(best.LapTotal))}{la.tyre_label(best)}.")
    return str(int(best.LapNumber))


def ask_lap_rule(prompt, laps, valid, driver, tbl):
    """Prompt until the answer resolves to a lap. '?' reprints the table."""
    have = set(tbl.Lap)
    while True:
        answer = input(f"{prompt} (? for the list; {RULES_HELP}): ").strip()
        if answer == "?":
            print_lap_table(tbl, driver)
            continue
        if answer.isdigit() and int(answer) not in have:
            print(f"  {driver} has no lap {answer} with all three sector times. "
                  f"Laps run from {min(have)} to {max(have)}; type ? to see them.")
            continue
        try:
            return resolve_lap(laps, valid, driver, answer)
        except SystemExit as err:
            print(f"  {err}")


def interactive_pick(laps, valid, default_driver=None, default_ref=None):
    """Ask for both drivers and laps. Returns (driver, lap, ref_driver, ref_lap)."""
    out = []
    for label in ("Driver", "Reference driver"):
        drv = la.ask_driver(label, laps, valid)
        tbl = lap_table(laps, valid, drv)
        print_lap_table(tbl, drv)
        lap = ask_lap_rule(f"{drv} lap", laps, valid, drv, tbl)
        out += [drv, lap]
    return out[0], out[1], out[2], out[3]


def main():
    p = argparse.ArgumentParser(description="List a driver's laps with tyre, run and flags.")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--gp", default="Bahrain")
    p.add_argument("--session", default="R")
    p.add_argument("--driver", default=None, help="driver code; omit to list each driver's best")
    p.add_argument("--csv", default=None, help="also save the table to this CSV file")
    a = p.parse_args()
    laps = add_run_and_minutes(la.prepare(la.load_openf1(a.year, a.gp, a.session)))
    valid = la.clean_laps(laps)
    if a.driver is None:
        la.list_drivers(laps, valid)
        return
    tbl = lap_table(laps, valid, a.driver.upper())
    print_lap_table(tbl, a.driver.upper())
    if a.csv:
        tbl.round(3).to_csv(a.csv, index=False)
        print(f"Saved {a.csv}")


if __name__ == "__main__":
    main()
