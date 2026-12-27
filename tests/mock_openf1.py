"""A fake OpenF1 (sessions, drivers, laps, stints) built from the demo laps, for tests."""
import urllib.error
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np, pandas as pd
import lap_analyser_upgraded as la, track_map as tm

NUM = {"AAA": 1, "BBB": 2, "CCC": 3, "DDD": 4}
SESSIONS = [
    {"session_key": 9468, "session_name": "Qualifying", "session_type": "Qualifying", "country_name": "Bahrain",
     "location": "Sakhir", "circuit_short_name": "Sakhir", "circuit_key": 63, "year": 2024, "meeting_key": 1229,
     "date_start": "2024-02-29T15:00:00+00:00"},
    {"session_key": 9472, "session_name": "Race", "session_type": "Race", "country_name": "Bahrain",
     "location": "Sakhir", "circuit_short_name": "Sakhir", "circuit_key": 63, "year": 2024, "meeting_key": 1229,
     "date_start": "2024-03-02T15:00:00+00:00"},
    {"session_key": 9500, "session_name": "Qualifying", "session_type": "Qualifying", "country_name": "Italy",
     "location": "Monza", "circuit_short_name": "Monza", "circuit_key": 39, "year": 2024, "meeting_key": 1240,
     "date_start": "2024-08-31T14:00:00+00:00"},
    {"session_key": 9501, "session_name": "Qualifying", "session_type": "Qualifying", "country_name": "Italy",
     "location": "Imola", "circuit_short_name": "Imola", "circuit_key": 6, "year": 2024, "meeting_key": 1236,
     "date_start": "2024-05-18T14:00:00+00:00"},
    {"session_key": 9999, "session_name": "Race", "session_type": "Race", "country_name": "Nowhere",
     "location": "Future", "circuit_short_name": "Future", "circuit_key": 1, "year": 2024, "meeting_key": 1300,
     "date_start": "2099-01-01T14:00:00+00:00"},
]

def laps_json(key):
    d = la.demo_data()
    rows = []
    for r in d.itertuples():
        rows.append({"session_key": key, "driver_number": NUM[r.Driver], "lap_number": int(r.LapNumber),
                     "duration_sector_1": r.Sector1Time, "duration_sector_2": r.Sector2Time,
                     "duration_sector_3": r.Sector3Time,
                     "lap_duration": r.Sector1Time + r.Sector2Time + r.Sector3Time,
                     "is_pit_out_lap": bool(r.IsPitOut),
                     "date_start": (pd.Timestamp("2024-03-02T15:00:00Z") + pd.Timedelta(seconds=95 * int(r.LapNumber))).isoformat()})
    return rows

class Mock:
    def __init__(self):
        self.calls = []
        self.fail = None          # an exception to raise on the next call
        self.empty_laps = False
    def __call__(self, endpoint, params, cache_dir="cache", raw=(), max_age=None):
        self.calls.append((endpoint, dict(params)))
        if self.fail is not None:
            raise self.fail
        if endpoint == "sessions":
            out = SESSIONS
            for k, v in params.items():
                out = [s for s in out if str(s.get(k)) == str(v)]
            return out
        if endpoint == "drivers":
            return [{"driver_number": n, "name_acronym": a} for a, n in NUM.items()]
        if endpoint == "laps":
            return [] if self.empty_laps else laps_json(params["session_key"])
        if endpoint == "stints":
            d = la.demo_data()
            return [{"driver_number": NUM[drv], "compound": "MEDIUM", "lap_start": 1, "lap_end": None,
                     "tyre_age_at_start": 0} for drv in NUM]
        return []
