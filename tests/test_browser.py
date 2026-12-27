"""Browser tests for the dashboard page (optional: needs `pip install playwright` and a Chrome/Chromium).

    python tests/test_browser.py            uses the Chrome installed on this computer
    CHROME=/path/to/chrome python tests/test_browser.py

The page talks to a mock server with made-up data, so no internet or OpenF1 access is needed.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import browser_mock_server as ms
from playwright.sync_api import sync_playwright

D = ms.FIXTURE["data"]; NC = len(D["corners"])
PORT = 5088; URL = f"http://127.0.0.1:{PORT}/"
srv = ms.serve(PORT)
errors, n = [], 0
def ok(m):
    global n; n += 1; print("ok ", m)
def fmt(s):
    m = int(s // 60); return f"{m}:{s - m * 60:06.3f}"
def hits(pg, kind): return [h for h in json.loads(pg.evaluate("fetch('/api/hits').then(r=>r.text())")) if h[0] == kind]
def idle(pg, t=8000): pg.wait_for_function("document.getElementById('go').disabled===false", timeout=t)

launch = {"headless": True, "args": ["--no-sandbox"]}
if os.environ.get("CHROME"): launch["executable_path"] = os.environ["CHROME"]
elif os.path.exists("/usr/bin/google-chrome"): launch["executable_path"] = "/usr/bin/google-chrome"
else: launch["channel"] = "chrome"

with sync_playwright() as p:
    b = p.chromium.launch(**launch)
    pg = b.new_page(viewport={"width": 1400, "height": 1000})
    pg.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
    pg.on("console", lambda m: errors.append("console." + m.type + ": " + m.text) if m.type in ("error", "warning") else None)
    pg.goto(URL); idle(pg)
    assert pg.input_value("#year") == "2024"
    assert pg.eval_on_selector("#meeting", "s=>s.options[s.selectedIndex].text") == "Bahrain (Sakhir)"
    assert pg.eval_on_selector("#session", "s=>s.options[s.selectedIndex].text") == "Qualifying"
    assert pg.input_value("#drvA") == "VER" and pg.input_value("#drvB") == "LEC"
    assert pg.eval_on_selector("#lapA", "s=>s.options.length") == 28
    ok("page loads: 2024 Bahrain Qualifying, VER vs LEC preselected, 7 rules + 20 laps in the picker")
    assert pg.is_hidden("#main"); ok("results hidden before the first comparison")
    pg.select_option("#lapA", "16"); assert pg.input_value("#ruleA") == "16"; ok("lap picker writes the rule box")
    pg.select_option("#lapA", "after:45"); assert pg.input_value("#ruleA") == "after:45"; ok("rule shortcuts write the rule box")
    pg.fill("#ruleB", "after:45"); pg.click("#go"); pg.wait_for_selector("#main.show", timeout=8000)
    assert "lap 9" in pg.inner_text("#title")
    cards = pg.inner_text("#cards")
    assert fmt(D["laps"][0]["time"]) in cards and fmt(D["laps"][1]["time"]) in cards
    assert f"{abs(D['lap_gap']):.3f} s quicker" in cards and "VER" in cards, cards
    chk = pg.inner_text("#checks"); assert "end of sector 1" in chk and "0.003" in chk and "0.017" in chk, chk
    ok("compare renders: title, both lap times, lap gap sentence, sector cross-check")
    q = hits(pg, "compare")[-1][1]
    assert q["lap"] == "after:45" and q["ref_lap"] == "after:45" and q["driver"] == "VER" and q["ref_driver"] == "LEC" and q["session_key"] == "9468" and q["turns"] == "own" and q["sections"] == "30", q
    ok("request sent to the API has the right parameters")
    npts = len(D["grid"])
    assert pg.locator("#map svg line").count() >= npts - 5
    assert pg.locator("#c-delta svg rect").count() >= npts
    assert pg.locator("#c-sec svg rect").count() >= 30 and pg.locator("#ctable tbody tr").count() == NC
    assert pg.locator("#c-gap svg path").count() >= 2 and pg.locator("#c-speed svg path").count() >= 3
    assert "S/F" in pg.inner_text("#map")
    ok(f"map ({npts} points), gap, speed, delta, section bars and {NC} corner rows drawn")
    shot = os.environ.get("SHOT")
    if shot: pg.screenshot(path=shot, full_page=True)
    box = pg.locator("#c-gap svg").bounding_box()
    pg.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    ro = pg.inner_text("#readout"); assert "distance" in ro and "km/h" in ro, ro
    vis = pg.evaluate("[...document.querySelectorAll('svg line[stroke=\"#ffffff\"]')].filter(l=>l.getAttribute('opacity')!='0').length")
    assert vis == 4, vis
    assert pg.evaluate("document.querySelector('#map svg circle[opacity=\"1\"]') !== null")
    ok("hover on the gap chart: readout, cursor on all 4 charts and a dot on the map (linked)")
    m1 = pg.inner_text("#readout"); pg.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + box["height"] * 0.5)
    assert pg.inner_text("#readout") != m1; ok("readout follows the mouse")
    mb = pg.locator("#map svg").bounding_box(); pg.mouse.move(mb["x"] + mb["width"] * 0.5, mb["y"] + mb["height"] * 0.5)
    assert "distance" in pg.inner_text("#readout"); ok("hover on the map drives the readout")
    pg.mouse.move(5, 5); assert "Move the mouse" in pg.inner_text("#readout"); ok("leaving resets the readout")
    c2 = D["corners"][1]
    pg.click("#ctable tbody tr:nth-child(2)")
    ro = pg.inner_text("#readout"); assert f"{int(c2['apex_m'])} m" in ro and (c2["turn"] or c2["id"]) in ro, ro
    ok("clicking a corner row jumps the cursor to its apex")
    tbl = pg.inner_text("#ctable")
    npos = pg.locator("#ctable td.pos").count(); nneg = pg.locator("#ctable td.neg").count()
    assert npos == sum(1 for c in D["corners"] if c["gain_s"] >= 0) and npos + nneg == NC
    assert any(c["brake_resolved"] is False and c["brake_delta_m"] is not None for c in D["corners"]) and "~" in pg.inner_text("#cnote")
    ok("corner table: gain colours match the data, '~' note shown for unresolved braking differences")
    assert D["extra_turns"][0]["label"] in pg.inner_text("#cnote"); ok("note lists the turn with no detected corner")
    assert pg.eval_on_selector("#log", "e=>e.textContent").startswith("Rule"); ok("server log is shown")
    hsh = pg.evaluate("location.hash"); assert "s=9468" in hsh and "l=after%3A45" in hsh; ok("URL hash holds the comparison")
    pg.select_option("#turns", "official"); pg.click("#go"); idle(pg)
    assert hits(pg, "compare")[-1][1]["turns"] == "official"; ok("options are sent (turns=official)")

    pg.select_option("#drvA", "SAI"); pg.fill("#ruleA", "3"); pg.fill("#ruleB", "after:45"); pg.click("#refresh")
    pg.wait_for_function("document.getElementById('status').textContent.includes('downloaded again')", timeout=6000)
    assert hits(pg, "session")[-1][2] == "1"
    assert pg.input_value("#drvA") == "SAI" and pg.input_value("#ruleA") == "3" and pg.input_value("#ruleB") == "after:45" and pg.input_value("#drvB") == "LEC"
    assert pg.is_enabled("#go") and pg.is_enabled("#refresh")
    ok("refresh button re-requests the session with refresh=1 and keeps drivers and rules")
    pg.select_option("#session", "9472"); idle(pg); pg.click("#refresh"); pg.wait_for_selector("#status.err")
    assert "refreshed a moment ago" in pg.inner_text("#status")
    pg.select_option("#session", "9468"); idle(pg)
    ok("a refused refresh shows the server's message; Compare works again after switching session")

    before = len(hits(pg, "compare"))
    pg.fill("#ruleA", "after:45"); pg.select_option("#drvA", "VER"); pg.select_option("#drvB", "VER"); pg.fill("#ruleB", "after:45"); pg.click("#go")
    assert "same driver and the same lap rule" in pg.inner_text("#status") and len(hits(pg, "compare")) == before
    ok("same driver and same rule: friendly message, no request"); pg.select_option("#drvB", "LEC")

    pg.select_option("#drvA", "ERR"); pg.click("#go"); pg.wait_for_selector("#status.err")
    assert "no clean lap matches" in pg.inner_text("#status") and pg.is_enabled("#go") and pg.is_visible("#main")
    ok("400 error shown in the status bar; button usable again")
    pg.select_option("#drvA", "BAD"); pg.click("#go")
    pg.wait_for_function("document.getElementById('status').className==='err' && document.getElementById('status').textContent.includes('not valid')")
    ok("a reply that is not JSON gives a readable message")
    pg.select_option("#drvA", "SLOW"); pg.click("#go")
    assert "Comparing" in pg.inner_text("#status") and pg.is_disabled("#go"); ok("loading message shown and button disabled while waiting")
    idle(pg, 6000); assert "SLOW" in pg.inner_text("#cards"); ok("slow result arrives and renders")
    pg.select_option("#drvA", "NOLOC"); pg.click("#go"); idle(pg)
    assert "No position data" in pg.inner_text("#map") and pg.locator("#c-gap svg path").count() >= 2
    ok("no position data: message instead of the map, charts still drawn")
    pg.select_option("#drvA", "VER"); pg.click("#go"); idle(pg); assert pg.locator("#map svg line").count() > 1000; ok("map comes back on the next comparison")

    pg.select_option("#meeting", "1"); assert pg.is_disabled("#go")
    pg.select_option("#meeting", "0"); idle(pg, 6000); time.sleep(1.3)
    assert pg.eval_on_selector("#meeting", "s=>s.options[s.selectedIndex].text") == "Bahrain (Sakhir)" and pg.is_enabled("#go")
    assert pg.eval_on_selector("#session", "s=>s.options[s.selectedIndex].text") == "Qualifying"
    ok("a late reply for a session you already left does not overwrite the current one")
    opts = pg.eval_on_selector_all("#meeting option", "o=>o.map(x=>x.text)"); assert "Future <b>GP</b> (not started)" in opts
    assert pg.locator("#meeting b").count() == 0; ok("meeting names are shown as text (no HTML injection)")
    pg.select_option("#meeting", "2"); assert pg.eval_on_selector("#session", "s=>s.options[0].disabled") and pg.is_disabled("#go")
    assert "Nothing has run" in pg.inner_text("#status"); ok("a meeting with nothing run yet: message shown, Compare disabled")
    pg.select_option("#meeting", "0"); idle(pg)
    pg.select_option("#year", "2023"); pg.wait_for_function("document.getElementById('status').textContent.includes('no sessions')")
    assert pg.is_disabled("#go"); ok("a season with no data: message, Compare disabled")
    pg.select_option("#year", "2024"); idle(pg)

    pg2 = b.new_page(viewport={"width": 1400, "height": 1000}); pg2.on("pageerror", lambda e: errors.append("pageerror2: " + str(e)))
    pg2.goto(URL + "#s=9468&d=VER&l=after%3A45&r=LEC&rl=after%3A45"); pg2.wait_for_selector("#main.show", timeout=8000)
    assert pg2.input_value("#ruleA") == "after:45" and pg2.input_value("#drvA") == "VER"
    ok("opening a saved link restores the selection and runs the comparison")
    srv.shutdown(); pg.click("#go"); pg.wait_for_selector("#status.err")
    assert "Could not reach the dashboard server" in pg.inner_text("#status"); ok("server stopped: clear message")
    pg2.set_viewport_size({"width": 420, "height": 900}); sw = pg2.evaluate("document.documentElement.scrollWidth")
    assert sw <= 430, sw; ok("420 px wide: no sideways page scroll (scrollWidth %d)" % sw)
    b.close()
bad = [e for e in errors if "Failed to load resource" not in e]
assert not bad, bad
ok("no JavaScript errors or console warnings (expected 4xx/5xx network logs aside)")
print("ALL %d BROWSER CHECKS PASSED" % n)
