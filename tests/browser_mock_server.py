"""A tiny stand-in for app.py used by test_browser.py: the real page, fake API answers.

The comparison data is made up (the demo laps from track_map.py), so the tests need no internet.
Special driver codes trigger special behaviour: ERR (error 400), BAD (a reply that is not JSON),
SLOW (answers after 1.5 s) and NOLOC (no track-map data).
"""
import os, sys, time, copy, threading
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import matplotlib; matplotlib.use("Agg")
from flask import Flask, request, jsonify, send_from_directory
import track_map as tm

import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    FIXTURE = {"data": tm.to_dict(tm.compare(year=2024, gp="Demo", session="Q", driver="AAA", lap="fastest",
                                             ref_driver="BBB", ref_lap="fastest", demo=True, turns="official")),
               "log": ["Rule 'fastest' for AAA: lap 9.", "Comparing AAA lap 9 with BBB lap 8"]}
_d = FIXTURE["data"]
_d["title"] = "Bahrain (Sakhir) 2024 (Qualifying): AAA lap 9 (Soft, 1 lap old) vs BBB lap 8 (Soft, 1 lap old)"
_d["laps"] = [{"driver": "AAA", "lap": 9, "time": _d["lap_times"][0], "tyre": "Soft, 1 lap old"},
              {"driver": "BBB", "lap": 8, "time": _d["lap_times"][1], "tyre": "Soft, 1 lap old"}]
FIXTURE["data"]["checks"] = [{"name": "end of sector 1", "official": -0.1, "map_low": -0.103, "map_high": -0.103},
                             {"name": "end of sector 2", "official": -0.2, "map_low": -0.217, "map_high": -0.217}]

app = Flask(__name__)
HITS = []

@app.after_request
def no_cache(r):
    r.headers["Cache-Control"] = "no-store"; return r

@app.get("/")
def index(): return send_from_directory(os.path.join(ROOT, "static"), "index.html")

@app.get("/api/sessions")
def sessions():
    y = int(request.args["year"]); HITS.append(("sessions", y))
    if y == 2023: return jsonify({"year": y, "meetings": []})
    S = lambda k, n, st=True: {"session_key": k, "name": n, "type": n, "date_start": "2024-03-01T12:00:00+00:00", "has_started": st}
    return jsonify({"year": y, "meetings": [
        {"meeting_key": 1, "name": "Bahrain (Sakhir)", "sessions": [S(9467, "Practice 3"), S(9468, "Qualifying"), S(9472, "Race")]},
        {"meeting_key": 2, "name": "Italy (Monza)", "sessions": [S(9500, "Qualifying")]},
        {"meeting_key": 3, "name": "Future <b>GP</b>", "sessions": [S(9999, "Race", False)]}]})

@app.get("/api/session")
def session():
    k = int(request.args["session_key"]); HITS.append(("session", k, request.args.get("refresh")))
    if request.args.get("refresh") == "1" and k == 9472:
        return jsonify({"error": "This session was refreshed a moment ago. Try again in 20 seconds."}), 429
    if k == 9999: return jsonify({"error": "OpenF1 has no lap data for this session (it may not have run yet)."}), 404
    if k == 9500: time.sleep(1.0)
    codes = ["VER", "LEC", "SAI", "NOR", "ERR", "SLOW", "NOLOC", "BAD"]
    ds = [{"code": c, "number": i + 1, "laps": 20, "clean_laps": 15, "best_lap": 16, "best_time": 89.179 + i * .1, "tyre": "Soft"} for i, c in enumerate(codes)]
    return jsonify({"session": {"session_key": k, "name": "Qualifying", "meeting": "Bahrain (Sakhir)", "year": 2024},
                    "drivers": ds, "rules": "N, fastest, fastest:SOFT, run:N, after:MIN, before:MIN", "log": []})

@app.get("/api/laps")
def laps():
    d = request.args["driver"]; HITS.append(("laps", d))
    rows = [{"lap": n, "time": "1:3%d.%03d" % (n % 10, n * 7 % 1000), "behind_best": "+1.2", "tyre": "SOFT", "age": 1,
             "run": 1 + n // 10, "minute": n * 3, "flags": ["BEST"] if n == 16 else (["OUT"] if n == 1 else [])} for n in range(1, 21)]
    return jsonify({"driver": d, "best_lap": 16, "rows": rows})

@app.get("/api/compare")
def compare():
    HITS.append(("compare", dict(request.args)))
    d = request.args["driver"]
    if d == "ERR": return jsonify({"error": "Lap rule 'after:9999' for ERR: no clean lap matches."}), 400
    if d == "BAD": return "<html>oops", 500
    if d == "SLOW": time.sleep(1.5)
    out = copy.deepcopy(FIXTURE); out["data"]["names"][0] = d
    if d == "NOLOC": out["data"]["path"] = None
    return jsonify(out)

@app.get("/api/hits")
def hits(): return jsonify(HITS)

def serve(port):
    from werkzeug.serving import make_server
    s = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=s.serve_forever, daemon=True).start(); return s

if __name__ == "__main__":
    print("Mock server on http://127.0.0.1:5099 (Ctrl+C to stop)"); app.run(port=5099)
