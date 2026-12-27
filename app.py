"""Local web server for the F1 lap comparison dashboard (the API).

Run it from your "f1 projects" folder, so it shares the same `cache` folder as the other tools:

    python app.py                      then open http://127.0.0.1:5000
    python app.py --port 8000

It needs Flask (pip install flask) and the other files in this folder:
lap_analyser_upgraded.py, lap_picker.py and track_map.py.

It listens on your own computer only (127.0.0.1) unless you pass --host. Everything it does is
read-only: it downloads public data from OpenF1 and runs the same analysis as track_map.py.

API (all GET, all JSON):
    /api/health
    /api/sessions?year=2024                    meetings and sessions of a season
    /api/session?session_key=9468              drivers of a session with their best laps
                                               (add &refresh=1 to download the session's data again)
    /api/laps?session_key=9468&driver=VER      every lap of one driver, with flags
    /api/compare?session_key=9468&driver=VER&lap=after:45&ref_driver=LEC&ref_lap=after:45
        optional: corners=brake|speed  sections=30  turns=own|official
Errors come back as {"error": "..."} with a status code that says whose problem it is:
400 a bad request, 404 nothing found, 502 OpenF1 could not be reached, 500 a bug here.
"""
import argparse
import collections
import contextlib
import io
import json
import re
import threading
import time
import traceback
import urllib.error
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")      # no windows: the server only computes

from flask import Flask, Response, request
from werkzeug.exceptions import HTTPException

import lap_analyser_upgraded as la
import lap_picker as lp
import track_map as tm

FIRST_YEAR = 2023              # OpenF1 has no earlier data
SESSIONS_MAX_AGE = 3600        # the session list of a season is re-read hourly
SESSION_CACHE = 4              # sessions kept in memory
COMPARE_CACHE = 64             # finished comparisons kept in memory
REFRESH_EVERY = 30             # seconds that must pass before the same session can be refreshed again

# The analysis code prints its progress, and printing goes to one global place, so only one
# request at a time may run it (a comparison takes about a second once the data is cached).
ENGINE_LOCK = threading.RLock()


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


# ---------- reading and checking the request ----------

def _int(name, lo, hi, default=None):
    raw = request.args.get(name)
    if raw is None or raw == "":
        if default is None:
            raise ApiError(400, f"Missing '{name}'.")
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ApiError(400, f"'{name}' must be a whole number.") from None
    if not lo <= value <= hi:
        raise ApiError(400, f"'{name}' must be between {lo} and {hi}.")
    return value


def _text(name, pattern, what, default=None, upper=False):
    raw = request.args.get(name)
    if raw is None or raw == "":
        if default is None:
            raise ApiError(400, f"Missing '{name}'.")
        return default
    raw = raw.strip()
    if not re.fullmatch(pattern, raw):
        raise ApiError(400, f"'{name}' is not a valid {what}.")
    return raw.upper() if upper else raw


def _choice(name, options, default):
    raw = request.args.get(name, default)
    if raw not in options:
        raise ApiError(400, f"'{name}' must be one of: {', '.join(options)}.")
    return raw


# ---------- sessions kept in memory ----------

class SessionStore:
    """The last few sessions, already loaded and filtered, so a comparison does not re-read them."""

    def __init__(self, size=SESSION_CACHE):
        self.size = size
        self._items = collections.OrderedDict()

    def drop(self, key):
        with ENGINE_LOCK:
            self._items.pop(key, None)

    def get(self, key, fresh=False):
        """fresh=True downloads the session's data again, ignoring the copy in the cache folder."""
        with ENGINE_LOCK:
            if not fresh and key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            buf = io.StringIO()
            old_age = la.DEFAULT_MAX_AGE
            if fresh:
                la.DEFAULT_MAX_AGE = 0
            try:
                with contextlib.redirect_stdout(buf):
                    laps = lp.add_run_and_minutes(la.prepare(la.load_openf1(session_key=key)))
                    valid = la.clean_laps(laps)
                    info = (la._openf1_get("sessions", {"session_key": key}) or [{}])[0]
            except SystemExit as err:
                raise ApiError(404, str(err)) from None
            finally:
                la.DEFAULT_MAX_AGE = old_age
            item = {"laps": laps, "valid": valid, "info": info,
                    "log": [l for l in buf.getvalue().splitlines() if l.strip()]}
            self._items[key] = item
            while len(self._items) > self.size:
                self._items.popitem(last=False)
            return item


class LruMemo:
    def __init__(self, size=COMPARE_CACHE):
        self.size, self._items = size, collections.OrderedDict()

    def drop_session(self, key):
        """Forget every finished comparison of one session (their keys start with the session key)."""
        with ENGINE_LOCK:
            for k in [k for k in self._items if k[0] == key]:
                del self._items[k]

    def get(self, key):
        with ENGINE_LOCK:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        return None

    def put(self, key, value):
        with ENGINE_LOCK:
            self._items[key] = value
            while len(self._items) > self.size:
                self._items.popitem(last=False)


def _reply(obj, status=200):
    body = json.dumps(tm._clean(obj, 4), allow_nan=False)
    return Response(body, status=status, mimetype="application/json",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


def _meeting_label(info):
    country, place = info.get("country_name") or "?", info.get("location") or ""
    return f"{country} ({place})" if place and place != country else country


# ---------- the app ----------

def create_app():
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    store, memo, last_refresh = SessionStore(), LruMemo(), {}
    app.config["STORE"], app.config["MEMO"] = store, memo

    @app.errorhandler(ApiError)
    def _api_error(err):
        return _reply({"error": err.message}, err.status)

    @app.errorhandler(tm.CompareError)
    def _compare_error(err):
        return _reply({"error": str(err)}, 400)

    @app.errorhandler(urllib.error.HTTPError)
    def _http_error(err):
        if err.code == 429:
            msg = "OpenF1 is limiting how fast it can be asked. Wait a minute and try again."
        else:
            msg = f"OpenF1 answered with an error (HTTP {err.code})."
        return _reply({"error": msg}, 502)

    @app.errorhandler(urllib.error.URLError)
    @app.errorhandler(TimeoutError)
    @app.errorhandler(ConnectionError)
    def _net_error(err):
        return _reply({"error": "Could not reach OpenF1. Check your internet connection and try again."}, 502)

    @app.errorhandler(404)
    def _not_found(err):
        return _reply({"error": "Not found."}, 404)

    @app.errorhandler(405)
    def _not_allowed(err):
        return _reply({"error": "Only GET is supported."}, 405)

    @app.errorhandler(Exception)
    def _unexpected(err):
        if isinstance(err, HTTPException):          # e.g. a malformed request line
            return _reply({"error": err.description or err.name}, err.code or 400)
        traceback.print_exc()
        return _reply({"error": f"The server hit an unexpected problem ({type(err).__name__}). "
                                "Details are in the server window."}, 500)

    @app.get("/")
    def index():
        import os
        page = os.path.join(app.root_path, "static", "index.html")
        if os.path.exists(page):
            return app.send_static_file("index.html")
        return Response("<!doctype html><title>F1 lap dashboard</title><body style='background:#000;"
                        "color:#a8ffb8;font-family:sans-serif;padding:2em'><h2>F1 lap dashboard API is "
                        "running</h2><p>The web page is not installed yet. Try "
                        "<a style='color:#39ff14' href='/api/sessions?year=2024'>/api/sessions?year=2024</a>"
                        ".</p></body>", mimetype="text/html")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.get("/api/health")
    def health():
        return _reply({"ok": True, "time": datetime.now(timezone.utc).isoformat()})

    @app.get("/api/sessions")
    def sessions():
        now = datetime.now(timezone.utc)
        year = _int("year", FIRST_YEAR, now.year + 1)
        rows = la._openf1_get("sessions", {"year": year},
                              max_age=SESSIONS_MAX_AGE if year >= now.year else None)
        meetings = collections.OrderedDict()
        for s in sorted(rows, key=lambda r: str(r.get("date_start", ""))):
            if s.get("session_key") is None:
                continue
            mkey = s.get("meeting_key") or (s.get("country_name"), s.get("location"))
            m = meetings.setdefault(mkey, {
                "meeting_key": s.get("meeting_key"), "name": _meeting_label(s),
                "country": s.get("country_name"), "location": s.get("location"),
                "circuit": s.get("circuit_short_name"), "date_start": s.get("date_start"),
                "sessions": []})
            started = False
            try:
                started = datetime.fromisoformat(str(s.get("date_start"))) <= now
            except ValueError:
                pass
            m["sessions"].append({"session_key": s["session_key"], "name": s.get("session_name"),
                                  "type": s.get("session_type"), "date_start": s.get("date_start"),
                                  "has_started": started})
        return _reply({"year": year, "meetings": list(meetings.values())})

    @app.get("/api/session")
    def session():
        key = _int("session_key", 1, 10 ** 9)
        fresh = request.args.get("refresh") == "1"
        if fresh:
            with ENGINE_LOCK:
                wait = REFRESH_EVERY - (time.monotonic() - last_refresh.get(key, -1e9))
                if wait > 0:
                    raise ApiError(429, f"This session was refreshed a moment ago. Try again in {int(wait) + 1} seconds.")
                last_refresh[key] = time.monotonic()
                memo.drop_session(key)
                store.drop(key)
        item = store.get(key, fresh=fresh)
        laps, valid = item["laps"], item["valid"]
        numbers = laps.drop_duplicates("Driver").set_index("Driver")["driver_number"]
        drivers = []
        for drv, g in valid.groupby("Driver"):
            best = g.loc[g.LapTotal.idxmin()]
            drivers.append({"code": drv, "number": numbers.get(drv), "laps": int((laps.Driver == drv).sum()),
                            "clean_laps": int(len(g)), "best_lap": int(best.LapNumber),
                            "best_time": float(best.LapTotal), "tyre": la.tyre_label(best).strip(" ()") or None})
        drivers.sort(key=lambda r: r["best_time"])
        info = item["info"]
        return _reply({"session": {"session_key": key, "name": info.get("session_name"),
                                   "meeting": _meeting_label(info), "year": info.get("year"),
                                   "date_start": info.get("date_start"), "circuit_key": info.get("circuit_key")},
                       "drivers": drivers, "rules": lp.RULES_HELP, "log": item["log"]})

    @app.get("/api/laps")
    def laps_of_driver():
        key = _int("session_key", 1, 10 ** 9)
        driver = _text("driver", r"[A-Za-z0-9]{2,4}", "driver code", upper=True)
        item = store.get(key)
        try:
            tbl = lp.lap_table(item["laps"], item["valid"], driver)
        except SystemExit as err:
            raise ApiError(400, str(err)) from None
        rows = [{"lap": r.Lap, "time": r.Time, "behind_best": r[2], "tyre": r.Tyre or None,
                 "age": r.Age if r.Age != "" else None, "run": r.Run, "minute": r.Minute,
                 "flags": r.Flags.split()} for r in tbl.itertuples(index=False)]
        best = tbl[tbl.Flags.str.contains("BEST")]
        return _reply({"driver": driver, "best_lap": int(best.Lap.iloc[0]) if len(best) else None,
                       "rows": rows})

    @app.get("/api/compare")
    def compare():
        key = _int("session_key", 1, 10 ** 9)
        driver = _text("driver", r"[A-Za-z0-9]{2,4}", "driver code", upper=True)
        ref_driver = _text("ref_driver", r"[A-Za-z0-9]{2,4}", "driver code", upper=True)
        rule = r"[A-Za-z0-9:._-]{1,24}"
        lap = _text("lap", rule, "lap number or rule", default="fastest")
        ref_lap = _text("ref_lap", rule, "lap number or rule", default="fastest")
        corners = _choice("corners", ("brake", "speed"), "brake")
        sections = _int("sections", 4, 200, default=30)
        turns = _choice("turns", ("own", "official"), "own")
        params = (key, driver, lap, ref_driver, ref_lap, corners, sections, turns)
        hit = memo.get(params)
        if hit is not None:
            return _reply(hit)
        item = store.get(key)
        info = item["info"]
        buf = io.StringIO()
        with ENGINE_LOCK:
            with contextlib.redirect_stdout(buf):
                result = tm.compare(
                    year=info.get("year") or 0, gp=_meeting_label(info), session=info.get("session_name") or "",
                    driver=driver, lap=lap, ref_driver=ref_driver, ref_lap=ref_lap, corners=corners,
                    sections=sections, turns=turns, laps=item["laps"], valid=item["valid"])
        body = {"data": tm.to_dict(result),
                "log": [l for l in buf.getvalue().splitlines() if l.strip()]}
        memo.put(params, body)
        return _reply(body)

    return app


def main():
    p = argparse.ArgumentParser(description="Local F1 lap dashboard server.")
    p.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only (default)")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"Warning: listening on {a.host} lets other computers on your network use this server.")
    print(f"F1 lap dashboard: open http://{a.host}:{a.port}   (Ctrl+C to stop)")
    create_app().run(host=a.host, port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
