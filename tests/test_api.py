"""API tests: the Flask server against a fake OpenF1 (no internet needed).

Run from the project folder:  python tests/test_api.py
"""
import io, json, time, threading, urllib.error, urllib.request
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import matplotlib; matplotlib.use("Agg")
import numpy as np
import mock_openf1 as mockf1, lap_analyser_upgraded as la, lap_picker as lp, track_map as tm, app as appmod

tr_a, tr_b, loc, circ, official = tm.demo_laps()
mock = mockf1.Mock()
la._openf1_get = mock
la.openf1_trace = lambda lap: (tr_a if lap["Driver"] == "AAA" else tr_b)
tm.openf1_location = lambda lap: loc
tm.fetch_official_corners = lambda year, ck, jp=None: (official, "fastf1.mvapi")

app = appmod.create_app()
c = app.test_client()
def get(url):
    r = c.get(url)
    body = r.get_data(as_text=True)
    return r.status_code, json.loads(body, parse_constant=lambda x: (_ for _ in ()).throw(AssertionError("NaN in JSON"))), r
n_ok = 0
def ok(msg):
    global n_ok; n_ok += 1; print("ok ", msg)

# health
st, js, r = get("/api/health"); assert st == 200 and js["ok"] and r.headers["Cache-Control"] == "no-store"; ok("health")

# sessions: grouping, order, future flag, Italy has two meetings
st, js, _ = get("/api/sessions?year=2024")
assert st == 200 and js["year"] == 2024
names = [m["name"] for m in js["meetings"]]
assert names == ["Bahrain (Sakhir)", "Italy (Imola)", "Italy (Monza)", "Nowhere (Future)"], names
bah = js["meetings"][0]; assert [s["name"] for s in bah["sessions"]] == ["Qualifying", "Race"] and all(s["has_started"] for s in bah["sessions"])
assert js["meetings"][3]["sessions"][0]["has_started"] is False
ok("sessions grouped by meeting, ordered by date, future flagged")
for bad in ["/api/sessions", "/api/sessions?year=1999", "/api/sessions?year=abc", "/api/sessions?year=3000"]:
    st, js, _ = get(bad); assert st == 400 and "error" in js, bad
ok("sessions: bad years -> 400")

# session
st, js, _ = get("/api/session?session_key=9468")
assert st == 200 and js["session"]["meeting"] == "Bahrain (Sakhir)" and js["session"]["name"] == "Qualifying"
times = [d["best_time"] for d in js["drivers"]]; assert times == sorted(times) and len(times) == 4
assert js["drivers"][0]["best_lap"] > 0 and "log" in js and any("Lap filter" in l for l in js["log"])
direct = la.clean_laps(lp.add_run_and_minutes(la.prepare(la.load_openf1(session_key=9468))))
assert abs(min(times) - direct.LapTotal.min()) < 1e-3
ok("session: drivers sorted by best lap, matches a direct load")
for bad, code in [("/api/session", 400), ("/api/session?session_key=x", 400), ("/api/session?session_key=424242", 404)]:
    st, js, _ = get(bad); assert st == code and "error" in js, (bad, st, js)
ok("session: missing/invalid/unknown key -> 400/400/404")

# laps
st, js, _ = get("/api/laps?session_key=9468&driver=aaa")
assert st == 200 and js["driver"] == "AAA" and js["rows"] and js["best_lap"]
row = js["rows"][0]; assert set(row) == {"lap", "time", "behind_best", "tyre", "age", "run", "minute", "flags"}
assert any("BEST" in r["flags"] for r in js["rows"]) and all(isinstance(r["flags"], list) for r in js["rows"])
ok("laps: rows with flags lists, best lap marked")
st, js, _ = get("/api/laps?session_key=9468&driver=ZZZ"); assert st == 400 and "No laps found" in js["error"]
st, js, _ = get("/api/laps?session_key=9468&driver=A;B"); assert st == 400
ok("laps: unknown driver 400, junk driver 400")

# compare
q = "/api/compare?session_key=9468&driver=AAA&ref_driver=BBB&lap=fastest&ref_lap=fastest"
st, js, _ = get(q)
assert st == 200, js
d = js["data"]; assert d["names"] == ["AAA", "BBB"] and len(d["grid"]) == len(d["gap"]) == len(d["path"]["x"])
assert any("Comparing AAA lap" in l for l in js["log"])
assert abs(sum(s["Gain_s"] for s in d["sections"]) + d["lap_gap"]) < 2e-3
laps = lp.add_run_and_minutes(la.prepare(la.load_openf1(session_key=9468))); valid = la.clean_laps(laps)
direct = tm.to_dict(tm.compare(driver="AAA", ref_driver="BBB", laps=laps, valid=valid, gp="Bahrain (Sakhir)", year=2024, session="Qualifying"))
assert d == direct
ok("compare: equals a direct tm.compare() result, strict JSON, log lines present")

# memo: no more OpenF1 traffic for the same request
before = len(mock.calls)
st, js2, _ = get(q); assert st == 200 and js2 == js and len(mock.calls) == before
ok("compare: repeat served from memory (no OpenF1 calls)")

# rules + options
st, js, _ = get("/api/compare?session_key=9468&driver=AAA&ref_driver=BBB&lap=run:1&ref_lap=after:0&sections=12&corners=speed")
assert st == 200 and len(js["data"]["sections"]) == 12 and js["data"]["method"] == "speed", js
assert any("Rule 'run:1'" in l for l in js["log"]); ok("compare: lap rules, sections and corner method honoured")
st, js, _ = get("/api/compare?session_key=9468&driver=AAA&ref_driver=BBB&turns=official")
assert st == 200 and any(k["turn"] for k in js["data"]["corners"]) and js["data"]["extra_turns"] is not None
ok("compare: official turns flow through")

# validation + user errors
cases = [("&lap=wibble", "not understood"), ("&lap=99", "no lap 99"), ("&lap=after:9999", "no clean lap"),
         ("&sections=3", "between 4 and 200"), ("&sections=x", "whole number"), ("&corners=nope", "one of"),
         ("&turns=x", "one of"), ("&lap=" + "9" * 40, "not a valid"), ("&lap=a/b", "not a valid"),
         ("&driver=ZZZ", "No laps found")]
for extra, frag in cases:
    base = "/api/compare?session_key=9468&driver=AAA&ref_driver=BBB"
    url = base + extra if not extra.startswith("&driver") else "/api/compare?session_key=9468&driver=ZZZ&ref_driver=BBB"
    st, js, _ = get(url); assert st == 400 and frag in js["error"], (extra, st, str(js)[:200])
st, js, _ = get("/api/compare?session_key=9468&driver=AAA"); assert st == 400 and "ref_driver" in js["error"]
st, js, _ = get("/api/compare?driver=AAA&ref_driver=BBB"); assert st == 400 and "session_key" in js["error"]
ok("compare: %d bad requests all -> 400 with the right message" % (len(cases) + 2))

# network and server problems
appmod.create_app  # fresh app so nothing is cached
app2 = appmod.create_app(); c2 = app2.test_client()
def get2(url):
    r = c2.get(url); return r.status_code, json.loads(r.get_data(as_text=True))
mock.fail = urllib.error.URLError("no network")
st, js = get2("/api/session?session_key=9468"); assert st == 502 and "Could not reach OpenF1" in js["error"], js
mock.fail = urllib.error.HTTPError("u", 429, "Too Many", {}, None)
st, js = get2("/api/session?session_key=9468"); assert st == 502 and "limiting" in js["error"], js
mock.fail = urllib.error.HTTPError("u", 500, "boom", {}, None)
st, js = get2("/api/session?session_key=9468"); assert st == 502 and "HTTP 500" in js["error"], js
mock.fail = TimeoutError("slow")
st, js = get2("/api/sessions?year=2024"); assert st == 502, js
mock.fail = None
ok("OpenF1 unreachable / 429 / 500 / timeout -> 502 with a plain message")
mock.empty_laps = True
st, js = get2("/api/session?session_key=9468"); assert st == 404 and "no lap data" in js["error"], js
mock.empty_laps = False
st, js = get2("/api/session?session_key=9468"); assert st == 200      # recovers: the failure was not cached
ok("empty session -> 404; the failure is not remembered")

# unexpected exception -> 500 without leaking a traceback
orig = tm.compare
tm.compare = lambda **k: (_ for _ in ()).throw(ValueError("secret internals"))
import contextlib
with contextlib.redirect_stderr(io.StringIO()):
    st, js = get2("/api/compare?session_key=9468&driver=AAA&ref_driver=BBB&lap=3")
tm.compare = orig
assert st == 500 and "ValueError" in js["error"] and "secret" not in js["error"] and "Traceback" not in js["error"], js
ok("unexpected error -> 500, message does not leak internals")

# 404 / 405 / odd paths as JSON
r = c2.get("/api/nothing"); assert r.status_code == 404 and json.loads(r.get_data(as_text=True))["error"] == "Not found."
r = c2.post("/api/health"); assert r.status_code == 405 and "error" in json.loads(r.get_data(as_text=True))
r = c2.get("/"); assert r.status_code == 200 and b"F1 lap comparison" in r.data
ok("404, 405 and the home page")

# store eviction
app3 = appmod.create_app(); st3 = app3.config["STORE"]; st3.size = 2
for k in (9468, 9472, 9500):
    st3.get(k)
assert list(st3._items) == [9472, 9500], list(st3._items)
st3.get(9472); st3.get(9468)                      # touching 9472 keeps it; 9500 is the oldest, so it goes
assert list(st3._items) == [9472, 9468], list(st3._items)
ok("session store keeps at most N sessions")

# concurrency: parallel compares give identical results and their own logs
app4 = appmod.create_app(); results = []
def worker(i):
    cc = app4.test_client()
    r = cc.get(f"/api/compare?session_key=9468&driver=AAA&ref_driver=BBB&lap={3 + i % 4}&ref_lap=fastest")
    results.append((i, r.status_code, json.loads(r.get_data(as_text=True))))
ths = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
[t.start() for t in ths]; [t.join() for t in ths]
assert len(results) == 12 and all(s == 200 for _, s, _ in results)
for i, s, js in results:
    want = f"AAA lap {3 + i % 4} "
    assert any(want in l for l in js["log"] if l.startswith("Comparing")), (i, js["log"])
    assert js["data"]["laps"][0]["lap"] == 3 + i % 4
ok("12 parallel requests: each got its own lap and its own log")


# ---- refresh ----
app5 = appmod.create_app(); c5 = app5.test_client(); store5, memo5 = app5.config["STORE"], app5.config["MEMO"]
seen_age = []
orig_mock_call = mock.__class__.__call__
def spy(self, *a, **k):
    seen_age.append(la.DEFAULT_MAX_AGE); return orig_mock_call(self, *a, **k)
mock.__class__.__call__ = spy
def g5(u):
    r = c5.get(u); return r.status_code, json.loads(r.get_data(as_text=True))
st, js = g5("/api/session?session_key=9468"); assert st == 200
st, js = g5("/api/compare?session_key=9468&driver=AAA&ref_driver=BBB"); assert st == 200
assert any(k[0] == 9468 for k in memo5._items) and 9468 in store5._items
seen_age.clear(); n_before = len(mock.calls)
st, js = g5("/api/session?session_key=9468&refresh=1"); assert st == 200 and len(mock.calls) > n_before, (st, js)
assert seen_age and all(a == 0 for a in seen_age), seen_age          # every download ignored the cache
assert la.DEFAULT_MAX_AGE is None                                   # and the setting was put back
assert not any(k[0] == 9468 for k in memo5._items)                  # stored comparisons for that session were dropped
ok("refresh: re-downloads (cache ignored), clears stored comparisons, restores the setting")
st, js = g5("/api/session?session_key=9468&refresh=1"); assert st == 429 and "moment ago" in js["error"], js
st, js = g5("/api/session?session_key=9468"); assert st == 200
ok("refresh: a second refresh within 30 s is refused politely; normal reads still work")
seen_age.clear(); n2 = len(mock.calls); g5("/api/session?session_key=9468"); assert len(mock.calls) == n2
ok("normal read after a refresh uses memory again")
app6 = appmod.create_app(); c6 = app6.test_client()
mock.fail = urllib.error.URLError("down")
r = c6.get("/api/session?session_key=9468&refresh=1"); assert r.status_code == 502 and la.DEFAULT_MAX_AGE is None
mock.fail = None
ok("refresh that fails (OpenF1 down): 502 and the cache setting is restored")
mock.__class__.__call__ = orig_mock_call

# real server over a socket
from werkzeug.serving import make_server
srv = make_server("127.0.0.1", 0, appmod.create_app(), threaded=True); port = srv.server_port
th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
    assert r.status == 200 and json.load(r)["ok"] and r.headers["Content-Type"].startswith("application/json")
srv.shutdown()
ok("served over a real socket on 127.0.0.1")

# default host is local only
import argparse, inspect
assert "default=\"127.0.0.1\"" in inspect.getsource(appmod.main)
ok("default host is 127.0.0.1")
print(f"ALL {n_ok} APP CHECKS PASSED")
