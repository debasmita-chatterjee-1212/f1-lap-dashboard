# F1 lap comparison dashboard

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/debasmita-chatterjee-1212/f1-lap-dashboard)

Pick any two laps from any session since 2023 and see **where on the track one driver gained time**, how their
speeds and braking points differ, and how the gap builds up corner by corner. It runs on your own computer
and uses the free [OpenF1](https://openf1.org) API: no account, no API key.

![The dashboard comparing Verstappen's and Leclerc's laps in Bahrain 2024 qualifying](docs/screenshot.png)

*Bahrain 2024 qualifying, VER lap 16 (1:29.179) against LEC lap 18 (1:29.407). The gap of 0.228 s matches the
official result. Turn names are the official ones.*

## What it shows

- **Track map** coloured by who is gaining time at each point (stronger colour = bigger gain per 100 m).
- **Time gap** along the lap, **speed** traces with the point where each driver starts braking,
  **speed difference**, and the **time gained in each of N equal sections** of the lap.
- **Corner table**: time gained through each corner, braking points, entry, minimum and exit speeds,
  throttle-on points. Click a row to jump to that corner.
- **Linked hover**: move the mouse over any chart or over the map and every other view follows.
- **Lap rules** instead of lap numbers when you want them: `fastest`, `fastest:SOFT`, `run:2`, `after:45`
  (the fastest clean lap after minute 45, which picks out Q3), `before:30`, or a plain lap number.
- **Cross-check against the official sector times**, so you can see how far to trust the map.
- A comparison can be shared as a link (the address bar holds the selection).

## Try it in your browser (no install)

Click the **Open in GitHub Codespaces** badge at the top. You need a free GitHub account. GitHub builds a small
cloud machine from `.devcontainer/`, installs the requirements and starts the dashboard, which opens in a
preview tab. The first start takes a few minutes. If the preview does not open by itself, open the **Ports**
tab and click the globe icon next to port 5000.

Codespaces usage counts against the visitor's own GitHub account, not
against mine. Stop the codespace when you are done.

## Run it

You need Python 3. It was developed and tested on **Python 3.15.3** (Windows).

Windows (Command Prompt):

```
git clone git clone https://github.com/debasmita-chatterjee-1212/f1-lap-dashboard.git
cd f1-lap-dashboard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

macOS or Linux:

```
git clone git clone https://github.com/debasmita-chatterjee-1212/f1-lap-dashboard.git
cd f1-lap-dashboard
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>. `start.bat` (Windows) or `./start.sh` does the last step for you.

The server listens only on your own computer. Options: `--port 8000`, `--host 0.0.0.0` (lets other computers on
your network in; it prints a warning, because the server is not meant to face the internet).

The first time you open a session it downloads data from OpenF1 and keeps it in a `cache` folder next to
`app.py`; opening it again is much quicker. Run the server from the project folder so every tool shares the same cache.

## How it works

```
OpenF1 API ──► lap_analyser_upgraded.py   loads laps, telemetry and positions; disk cache; lap clean-up
                lap_picker.py              lap table and lap rules
                track_map.py               compare(): the analysis engine (also a command-line tool)
                app.py                     Flask server: /api/sessions, /api/session, /api/laps, /api/compare
                static/index.html          the page: plain JavaScript and hand-drawn SVG, no libraries
```

- Both laps are put on a common **distance grid** (5 m steps) and the time difference is the difference in the
  time each driver reaches each point. Section gains add up to the lap gap.
- **Corners** are found from where the cars brake (or, optionally, from speed dips).
- The server runs the same `compare()` function as the command-line tool, so the page and the tool always agree.
- Finished sessions are kept in the cache folder; recent comparisons are also kept in memory.

## Reading the results honestly

- OpenF1 telemetry is sampled about **3.7 times a second**. At 300 km/h that is one sample every ~22 m, so a
  braking point is only good to about one sample. Differences smaller than that are marked `~` in the table and
  should not be read as "he braked later".
- The **sector cross-check** compares the map's gap at the official sector lines with the official sector times.
  In the example above it agrees to 0.003 s (sector 1) and 0.017 s (sector 2). A larger difference means the
  distance alignment of that pair of laps is less reliable. The source of the 0.017 s difference in sector 2 has not been investigated.
- The cause of a speed difference (engine mode, tow, tyre state, driving style) is **not** in the data; the page
  shows what happened, not why.

## Official turn names

Turn names default to `C1, C2, ...` from the detected corners. Choosing "official" in the page (or `--turns official`
on the command line) asks FastF1 for MultiViewer's circuit data, matches it to the lap path, and labels corners
`T1/T2/T3` and so on. It needs `pip install fastf1` and an internet connection. The circuit data is **fetched live
and not stored or shipped** with this project. All credit for it goes to [MultiViewer](https://multiviewer.app/),
via [FastF1](https://docs.fastf1.dev/).

## Command-line tools

The same engine can be used without the page:

```
python track_map.py --year 2024 --gp Bahrain --session Q --driver VER --lap after:45 --ref-driver LEC --ref-lap after:45
python track_map.py --year 2024 --gp Bahrain --session Q --list-laps LEC       # the lap table for one driver
python lap_picker.py --year 2024 --gp Bahrain --session R --driver VER         # lap table only
python race_view_v2.py --year 2024 --gp Bahrain --session R --driver VER --ref-driver LEC
python track_map.py --demo                                                     # no internet needed
```

`track_map.py` writes a chart (`track_map.png`) and two CSV files; `race_view_v2.py` shows pace, tyre stints, pit
stops, positions, tyre degradation slopes and traffic over a whole race. `tools/check_same.py` compares two CSV
files from `track_map.py` (used to confirm a refactor changed nothing). The first versions of the lap tools are in
`archive/`.

## Tests

None of these need internet.

```
python tests/test_api.py        server against a fake OpenF1 (24 checks)
python tests/test_cache.py      cache behaviour
python tests/test_browser.py    the page in a real browser (34 checks; needs: pip install playwright, and Chrome)
```

The dashboard was developed and used on Python 3.15.3. The tests were also run on Python 3.13 with Flask 3.1, matplotlib 3.11, numpy 2.5, pandas 3.0 and scipy 1.18. The live OpenF1 service
is not called by the tests, so changes on OpenF1's side would not be caught by them.

## Known limits

- OpenF1 data starts in 2023.
- A session that was still running when you first opened it is cached incomplete. Use **Reload data** in the page
  (or delete the `cache` folder) to download it again.
- The free OpenF1 tier is rate limited; the tool waits and retries, and says so if it gives up.
- Only one comparison is computed at a time; this is a single-user tool.

## License

MIT. See [LICENSE](LICENSE).

## Credits and notice

- Timing and telemetry: [OpenF1](https://openf1.org).
- Optional circuit data for official turn names: [MultiViewer](https://multiviewer.app/) through [FastF1](https://docs.fastf1.dev/).
- This is an unofficial project. It is not affiliated with or endorsed by Formula 1, the FIA or any team.
  F1, FORMULA ONE and related marks belong to their owners.
