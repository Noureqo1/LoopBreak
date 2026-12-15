# DriftOff — User Guide

How to install, run and use DriftOff. For the math and the design rules see [CLAUDE.md](CLAUDE.md). For the order in
which the project was built see [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md). For the write-up see
[docs/REPORT.md](docs/REPORT.md).

## What DriftOff does

You tell DriftOff what you are doing during the day (*Deep Work, Quick Check, Social Feed, Doomscroll Loop, Rest*),
either by tapping a button whenever you switch or by importing a log. DriftOff learns how you tend to move from one
activity to the next and tells you, in plain English:

1. **where your time really goes** if your habits stay the same (hours per day in each activity);
2. **how sticky your distraction loops are** and **how long it takes you to bounce back** to focused work;
3. **which single habit change buys back the most focus time**, with sliders to try changes yourself.

Behind the scenes it models your day as a Markov chain and uses the Perron–Frobenius theorem. You never have to read
the math, but it is there in the *Show the math* tab. Everything runs on your own computer: no account, no cloud, and
no network calls.

---

## 1. Install (once)

You need **Python 3.12 or newer**. `make` is optional: every `make` command below also has a plain command next to it.

**With make** (Windows with Git Bash, macOS, Linux):

```
make setup
```

**Without make** (Windows PowerShell or cmd, from the project folder):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

On macOS/Linux, use `python3` and replace `.venv\Scripts\python` with `.venv/bin/python` in every command in this guide.

Check that it worked:

```
make test                               # or: .venv\Scripts\python -m pytest
```

All tests should pass (138 at the time of writing).

---

## 2. Start the app

```
make app                                # or: .venv\Scripts\python -m streamlit run app/main.py
```

Your browser opens at **http://localhost:8501**. If it doesn't, open that address yourself. Stop the app with
`Ctrl+C` in the terminal.

### The sidebar: whose day?

| Choice | What it does |
|---|---|
| **A demo profile** | Two weeks of made-up data for one of three typical people: *High-Focus Builder*, *Afternoon Doomscroller* (the default) or *Late-Night Rabbit Hole*. Good for a first look. |
| **Upload a log** | Drop in a CSV or JSON file in the format of §4. |
| **My check-in log** | Your own data, collected with the *Check in* tab or the `checkin` command (§3). |

- **What counts as focus time?** Usually *Deep Work*. Change it if you want to grow something else, such as *Rest*.
  The fixes and the bounce-back numbers follow this choice.
- **Advanced → Smoothing.** Adds a small imaginary count to every possible switch, so that a switch you simply haven't
  logged yet isn't treated as impossible. Leave it at 0.5 unless you know why you want something else. Setting it to 0
  with very little data can make the app say it can't build a reliable picture.
- The line under the sidebar shows the date range and how many days of data are being used.

### Tab 1 — Your pattern

- **Model health badge.**
  - Green: there is enough data.
  - Yellow ("early estimate"): less than 3 days of data, or some activity has been left fewer than 30 times. The
    numbers are a first guess and will move as you log more.
  - Red: the log doesn't show how you move between all activities, so there is no single long-run picture. Log more or
    raise the smoothing.

  If the importer had to fix or skip rows, an **Import notes** box lists them.
- **Your day, as it is now.** Hours per 16-hour waking day in each activity, if your current habits continue.
- **Where you get pulled in.**
  - The *stickiest loop*: how long you stay each time you land in it.
  - The *main way in*: which activity you usually come from just before entering it.
  - A grid of "if I'm doing *row* now, what's the chance I'm doing *column* five minutes later". The diagonal is how
    sticky each activity is. Hover a square for the exact number.
- **Bounce-back.** On average, how long it takes to get back to your focus activity from each other activity, and how
  quickly your day settles back into its usual rhythm after a disruption.

### Tab 2 — Fix it

- **Top 3 fixes.** DriftOff tries every possible single change of 5 % (for example "when I'm in Quick Check, go to
  Deep Work instead of Social Feed 5 % of the time"), recomputes your long-run day for each one, and lists the three
  that buy back the most focus minutes per day.
- **What if… sliders.** One slider per top fix. Drag it to make that change bigger. Changes add up. The two numbers
  above the chart show your new focus time per day and your new bounce-back time. The chart shows hours per day now
  (gray) and with your changes (blue).
- **Try your own change.** Pick "when I'm in X, instead of Y, I'll go to Z" and how often.

A typical result for the *Afternoon Doomscroller*: making the Doomscroll Loop easier to leave is worth roughly 5×
more focus time than adding friction between Quick Check and Social Feed.

### Tab 3 — Check in

One button per activity. Tap the one you are switching to, each time you switch. Each tap adds a line to
`data/my_log.csv` on this computer, and the latest check-ins are listed below the buttons. To see your results, choose
**My check-in log** in the sidebar.

### Tab 4 — Show the math

For the curious, and for the course: the hypothesis checks (stochastic, irreducible, primitive, enough data), the
estimated transition matrix, the stationary distribution and everything derived from it, the eigenvalues, the spectral
gap, and how the first-order sensitivity formula compares with the exact recompute for the top fix.

---

## 3. Log your own day

You can use either of these. Both write to the same file, `data/my_log.csv`.

- **In the app:** the *Check in* tab (above).
- **From a terminal:**

  ```
  make checkin STATE="Deep Work"         # or: .venv\Scripts\python scripts/checkin.py "Deep Work"
  .venv\Scripts\python scripts/checkin.py "quick check"    # capitals don't matter
  .venv\Scripts\python scripts/checkin.py --list           # the activity names
  .venv\Scripts\python scripts/checkin.py --show           # your last 10 check-ins
  ```

**Tips for useful data**

- Check in **every time you switch**, not on a timer. Each line means "from now on I'm doing this".
- **A gap of more than 3 hours counts as a break** (sleep, away). DriftOff cuts the day there and doesn't pretend you
  switched. If you do one thing for more than 3 hours, check in again with the same activity once in a while.
- Within a gap shorter than 3 hours, your last activity is assumed to continue.
- The day is cut into 5-minute slots. If you check in twice within the same 5 minutes, the later one wins.
- Plan for about **a week** of logging before trusting the numbers. The health badge tells you when the estimate is
  still early. Activities you rarely do need the most data.
- `data/my_log.csv` is personal. It is listed in `.gitignore`, so it isn't committed.

---

## 4. Import a log file

**CSV:** a header line `timestamp,state`, then one line per switch.

```
timestamp,state
2026-01-05 08:00,Rest
2026-01-05 08:45,Deep Work
2026-01-05 10:05,Quick Check
2026-01-05 10:10,Social Feed
```

**JSON:** a list of objects with the same two fields.

```json
[{"timestamp": "2026-01-05 08:00", "state": "Rest"},
 {"timestamp": "2026-01-05 08:45", "state": "Deep Work"}]
```

- `state` must be one of the five activity names. Capitals and extra spaces don't matter.
- Most common date formats work (`2026-01-05 08:45`, `2026-01-05T08:45:00`, …).
- **Rows DriftOff fixes or skips, and tells you about under *Import notes*:**
  - an unknown activity is skipped;
  - an unreadable time is skipped;
  - rows out of time order are sorted;
  - when two rows have the same time, the later row is kept.
- A missing `timestamp` or `state` column is an error, and the app says so.

[data/sample_log.csv](data/sample_log.csv) is a small two-day example with one unknown activity ("Gaming") and one
out-of-order row, so you can see the import notes in action.

---

## 5. The demo scripts (for the course and the report)

| Command | Plain command | What it prints / saves |
|---|---|---|
| `make demo` | `.venv\Scripts\python scripts/pf_demo.py` | Checks every Perron–Frobenius claim on the demo chain, shows the periodic and reducible counter-examples, and saves `docs/figs/pf_convergence.png`. |
| `make engine` | `.venv\Scripts\python scripts/engine_demo.py` | Every quantity the engine computes for the demo chain (hours/day, dwell, return and bounce-back times, recovery speed). |
| `make validate` | `.venv\Scripts\python scripts/validate_estimator.py` | How accurately `P`, the long-run mix and `λ₂` are recovered from 500 to 500 000 simulated slots. Saves `estimator_error.png` and `alpha_bias.png`. Takes about 10 s. |
| `make levers` | `.venv\Scripts\python scripts/lever_demo.py` | The top 10 habit tweaks in plain English, and first-order vs exact sensitivity. Saves `lever_first_order.png`. |
| `make presets` | `.venv\Scripts\python scripts/make_presets.py` | Rebuilds the three demo profiles in `data/presets/` (fixed seeds, so the files come out identical). |
| `make report-figs` | — | `demo` + `validate` + `levers`: every figure used in the report. |
| `make test` | `.venv\Scripts\python -m pytest` | The whole test suite. `make test-engine`, `test-estimation`, `test-levers`, `test-io` and `test-app` run one part. |
| `make clean` | — | Deletes caches and the generated figures. |

Running `make` with no target lists all of these.

---

## 6. Using the engine from Python

```python
from driftoff import io, estimation, markov, levers
from driftoff.config import STATES

segments, notes = io.load_paths("data/sample_log.csv")      # log -> 5-minute slot paths
P = estimation.estimate_P(segments, len(STATES))            # smoothed transition matrix
pi = markov.stationary(P)                                   # long-run mix
print(dict(zip(STATES, markov.hours_per_day(pi).round(1).tolist())))
top = levers.rank_levers(P, target=STATES.index("Deep Work"))[0]
print(levers.describe_lever(top, STATES))
```

Engine functions raise `markov.HypothesisError` (a `ValueError`) when a Perron–Frobenius hypothesis doesn't hold,
instead of returning a meaningless number.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `make: command not found` | Use the plain commands in this guide, or install make (for example with `scoop install make` or `choco install make` on Windows). |
| `No module named driftoff` or `streamlit` | Setup didn't finish. Run `make setup` (or the three install commands in §1) again, and run commands through `.venv\Scripts\python`. |
| App says *Demo profiles are missing* | Run `make presets`. |
| Port 8501 is already in use | Another Streamlit app is running. Stop it, or run `.venv\Scripts\python -m streamlit run app/main.py --server.port 8502`. |
| *Couldn't read that log* | The file needs the columns `timestamp` and `state` (§4). |
| Red health badge / "no reliable long-run picture" | Some activity never leads anywhere in your data. Log more, or raise *Smoothing* under *Advanced*. |
| Yellow badge that won't go away | One activity has been left fewer than 30 times. The badge names it. Keep logging; rare activities need the most data. |
| Odd characters (`?`) instead of `→` in a terminal | Use Windows Terminal or PowerShell 7; the scripts already write UTF-8. |

---

## Privacy

DriftOff makes no network calls and has no accounts. Your check-ins stay in `data/my_log.csv` on your computer, and an
uploaded file is only read in memory by the local app. Delete the CSV to delete your data.
