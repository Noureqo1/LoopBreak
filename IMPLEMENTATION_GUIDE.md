# IMPLEMENTATION_GUIDE.md — How to start building DriftOff

Read [CLAUDE.md](CLAUDE.md) first (project + math reference). This guide is the **order of work**.

**Guiding principle: theorem first, app second.** We first convince ourselves — by computation — that Perron–Frobenius
behaves the way we claim on a Markov chain. Only then do we wrap an app around it. Each phase ends with a
"Definition of Done" so the team knows when to move on.

```
Phase 0  Setup
Phase 1  Verify Perron–Frobenius by computation     <- the theory section of the report
Phase 2  Engine API (markov.py)                     <- the heart of the project
Phase 3  Synthetic data + estimating P from logs
Phase 4  What-if levers (perturbation + ranking)
Phase 5  Logger / importer          (can run in parallel after Phase 0)
Phase 6  Streamlit UI
Phase 7  Report + demo
```

---

## Phase 0 — Setup (½ day, everyone)

1. Create the venv and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install numpy scipy pandas networkx streamlit plotly matplotlib pytest
   pip freeze > requirements.txt
   ```
2. Create the skeleton from [CLAUDE.md](CLAUDE.md) (`driftoff/`, `app/`, `tests/`, `scripts/`, `data/`), with an empty
   `driftoff/__init__.py`. Initialise git so three people can work in parallel.
3. Agree on the **state list** and **slot length** (default: 5 min, 16 waking hours = 192 slots/day). Put them in
   `driftoff/config.py` so nobody hard-codes them:
   ```python
   STATES = ["Deep Work", "Quick Check", "Social Feed", "Doomscroll Loop", "Rest"]
   SLOT_MINUTES = 5
   WAKING_HOURS = 16
   ```

**Done when:** `pytest` runs (even with zero tests) and every teammate can `import driftoff`.

---

## Phase 1 — Verify the theorem by computation (Math lead, 1–2 days)

Write `scripts/pf_demo.py`. Goal: *see* every PF claim hold on a hand-made chain, and see it **fail** when the
hypotheses fail. This script becomes the "theory" section of the report.

**Use this 5-state "Afternoon Doomscroller"-style matrix** (order = `STATES`; rows sum to 1):

```python
import numpy as np
P = np.array([
    [0.80, 0.10, 0.03, 0.02, 0.05],   # Deep Work
    [0.20, 0.30, 0.30, 0.15, 0.05],   # Quick Check
    [0.05, 0.10, 0.40, 0.40, 0.05],   # Social Feed
    [0.02, 0.03, 0.10, 0.85, 0.00],   # Doomscroll Loop  (85% stay)
    [0.30, 0.10, 0.10, 0.10, 0.40],   # Rest
])
n = len(P)
```

**Checks to implement, in order:**

1. **Stochastic:** `np.allclose(P.sum(axis=1), 1)` and `(P >= 0).all()`.
2. **Primitive** (irreducible + aperiodic): some power is strictly positive. Wielandt's bound says it suffices to test
   `k = (n-1)**2 + 1`:
   ```python
   (np.linalg.matrix_power(P, (n-1)**2 + 1) > 0).all()    # True  -> primitive
   ```
   Also build the graph with NetworkX (edge i→j if `P[i,j] > 0`) and confirm `nx.is_strongly_connected` — this is the
   graph-theory meaning of irreducible.
3. **Eigenvalues:** `np.abs(np.linalg.eigvals(P))` → expect one eigenvalue of modulus exactly 1 and all others strictly
   smaller. (For this P: `1, 0.834, 0.434, 0.326, 0.155`.)
4. **Stationary vector from the LEFT eigenvector** (note the transpose):
   ```python
   w, V = np.linalg.eig(P.T)
   k = np.argmin(np.abs(w - 1))
   pi = np.real(V[:, k]); pi = pi / pi.sum()       # fixes sign AND scale
   assert (pi > 0).all() and np.allclose(pi @ P, pi)
   # -> [0.223, 0.080, 0.143, 0.517, 0.037]: this person spends ~52% of the day in the Doomscroll Loop
   ```
5. **Cross-check π two more ways** — they must agree:
   - linear solve: stack `P.T - I` with a row of ones, RHS `[0,…,0,1]`, solve with `np.linalg.lstsq`;
   - power iteration: start from any distribution, repeat `mu = mu @ P`.
6. **Convergence rate = |λ₂|:** start from `mu = e_Doomscroll`, plot `‖mu·Pᵏ − π‖₁` vs `k` on a log axis. It should be a
   straight line with slope `log|λ₂|`; the ratio of consecutive errors tends to `|λ₂| ≈ 0.834`. So
   gap `= 1 − |λ₂| ≈ 0.166`, relaxation time ≈ 6 slots.
7. **Counter-examples where the hypotheses fail** (print the eigenvalues and explain):
   - periodic `[[0,1],[1,0]]` → eigenvalues `1, −1`: no strict dominance, `mu·Pᵏ` oscillates forever;
   - reducible `[[1,0],[0.5,0.5]]` → state 0 is absorbing: π = `[1,0]`, **not** strictly positive.

**Done when:** the script prints all of the above, the three π computations agree to 1e-10, the error-decay plot is saved
to `docs/figs/`, and the team can explain in one minute why π is a *left* eigenvector and where each hypothesis was used.

---

## Phase 2 — Engine API: `driftoff/markov.py` (Math lead, 2–3 days)

Turn Phase 1 into reusable pure functions. **No Streamlit/IO imports here.** Write the test *before* each function.

| Function | Returns | PF link |
|---|---|---|
| `validate_stochastic(P)` | raises/returns bool | precondition |
| `is_irreducible(P)` | bool (strong connectivity) | hypothesis of PF |
| `is_primitive(P)` | bool (`P^k > 0`) | hypothesis for `\|λ₂\| < 1` |
| `stationary(P)` | π (positive, sums to 1) | **PF vector** |
| `spectral_gap(P)` / `second_eigenvalue(P)` | `1 − \|λ₂\|` / `\|λ₂\|` | **convergence rate** |
| `relaxation_time(P)` | `1 / gap` slots | recovery speed |
| `expected_dwell(P)` | `1 / (1 − P_ii)` per state | loop stickiness |
| `fundamental_matrix(P, pi)` | `Z = (I − P + 𝟙πᵀ)⁻¹` | tool for next two |
| `mean_first_passage(P)` | matrix `M[i,j] = (Z_jj − Z_ij)/π_j` (diag unused) | bounce-back time |
| `hours_per_day(pi)` | `pi * WAKING_HOURS` | what users see |

Reference implementations of the non-obvious ones (verified numerically against a direct linear solve):

```python
def stationary(P):
    w, V = np.linalg.eig(P.T)
    pi = np.real(V[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()

def spectral_gap(P):
    mods = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    return 1 - mods[1]

def mean_first_passage(P):
    n = len(P); pi = stationary(P)
    Z = np.linalg.inv(np.eye(n) - P + np.outer(np.ones(n), pi))
    return (np.diag(Z)[None, :] - Z) / pi[None, :]     # M[i, j] = E[steps from i to first reach j]
```

**Tests (hand-solved, put in `tests/test_markov.py`):**

- `P = [[0.9, 0.1], [0.5, 0.5]]` → `π = [5/6, 1/6]` (from `0.1·π₀ = 0.5·π₁`), `λ₂ = 0.4` (trace − 1), gap `0.6`.
- `P = [[0.5, 0.5], [0.5, 0.5]]` → `π = [0.5, 0.5]`, `λ₂ = 0`.
- Periodic and reducible matrices make `is_primitive` return `False`.
- Random stochastic matrices: `π @ P ≈ π`, `π > 0`, `sum(π) = 1`, and `stationary` agrees with the linear-solve method.
- `mean_first_passage` agrees with solving `(I − Q) t = 1` on the sub-matrix `Q` that excludes the target state.

**Pitfalls:** using `eig(P)` instead of `eig(P.T)`; forgetting to normalise (sign flips make π negative); complex output
from `eig` (take `np.real` only after confirming the imaginary part is ~0); picking the "largest" eigenvalue by `argmax`
of the real part when a periodic chain has `−1`.

**Done when:** all engine functions exist with docstrings stating their hypothesis, tests pass, and `stationary` is
cross-checked against a second method inside the test-suite.

---

## Phase 3 — Synthetic data and estimating P (Math lead + Data lead, 2–3 days)

**3a. Archetype matrices** (`synthetic.py`): `HIGH_FOCUS_BUILDER`, `AFTERNOON_DOOMSCROLLER` (the Phase-1 matrix works),
`LATE_NIGHT_RABBIT_HOLE`. Each must be a valid, primitive matrix; unit-test that.

**3b. Simulate a timeline** from a known P:

```python
def simulate(P, n_steps, start=0, rng=None):
    rng = rng or np.random.default_rng()
    cum = np.cumsum(P, axis=1)
    path = np.empty(n_steps, dtype=int); path[0] = start
    for t in range(1, n_steps):
        path[t] = np.searchsorted(cum[path[t-1]], rng.random())
    return path
```

**3c. Estimate P** (`estimation.py`) — count consecutive pairs, smooth, normalise:

```python
def estimate_P(path, n, alpha=0.5):
    C = np.zeros((n, n))
    np.add.at(C, (path[:-1], path[1:]), 1)     # counts c_ij
    C += alpha                                 # additive smoothing -> every entry > 0 -> primitive
    return C / C.sum(axis=1, keepdims=True)
```

**3d. Validation experiment (a great report figure):** for `N ∈ {500, 5 000, 50 000, 500 000}` slots, simulate, estimate,
and plot the error of `P̂`, `π̂` and `λ̂₂` against the truth. Sample run on the Phase-1 matrix: L1 error of π̂ drops from
≈ 0.14 (N=500) to ≈ 0.001 (N=500 000). Also show the effect of α (bias vs. stability when N is small).
Remember a real user has ~192 slots/day, so N=500 is ~2.5 days of data — **tell the user when data is too thin**.

**Done when:** the estimator recovers each archetype's `π` and `λ₂` within tolerance for large N, and the error-vs-N plot exists.

---

## Phase 4 — What-if levers (`levers.py`) (Math lead, 2 days)

This is where the app turns theory into advice: *"if you change one habit, how does the long-run mix change?"*

```python
def perturb(P, i, src, dst, delta):
    """Move `delta` probability mass inside row i from column src to column dst (row stays stochastic)."""
    P2 = P.copy(); delta = min(delta, P2[i, src])
    P2[i, src] -= delta; P2[i, dst] += delta
    return P2

def rank_levers(P, target=0, delta=0.05):
    pi = stationary(P); n = len(P); out = []
    for i in range(n):
        for src in range(n):
            for dst in range(n):
                if src != dst and P[i, src] > 0:
                    gain = stationary(perturb(P, i, src, dst, delta))[target] - pi[target]
                    out.append((gain, i, src, dst))
    return sorted(out, reverse=True)        # biggest gain in Deep-Work share first
```

**Tests / validation:**

- Rows still sum to 1 and stay ≥ 0 after every perturbation.
- First-order formula vs. exact recompute: `dπᵀ ≈ πᵀ E Z`. Example on the Phase-1 matrix — move 0.05 in row *Quick Check* from
  *Social Feed* to *Deep Work*: first-order `Δπ_deep ≈ +0.0196`, exact `+0.0200` (≈ +0.3 h/day of deep work).
- Sanity result to expect on that matrix: the **top lever is in the Doomscroll Loop row** (make it easier to exit to
  Deep Work — gain ≈ +0.109 in Deep-Work share), which beats adding friction at *Quick Check → Social Feed*.
  That is exactly the "loop stickiness / recovery" insight the project is built on — keep it as the demo story.
- Convert to user units: `Δ minutes/day = Δπ_target × WAKING_HOURS × 60`.

**Done when:** `rank_levers` returns a ranked list, the sensitivity formula matches finite differences, and a lever is
described in one plain sentence ("Make leaving the Doomscroll Loop 5 points easier → +X min/day of deep work").

---

## Phase 5 — Logger / importer (Data lead, parallel after Phase 0)

No Markov math here — just clean data in.

- Log format: `timestamp,state` (CSV) or a SQLite table; state names must come from `STATES`.
- **Resample to fixed slots** (`SLOT_MINUTES`): forward-fill the last state into each slot so the result is a clean integer
  path `[0, 0, 1, 2, 2, 3, …]` that plugs straight into `estimate_P`.
- Quick check-in input (a button/CLI "I'm now doing X"), CSV importer, and 3 preset profiles generated from the Phase-3
  archetypes (saved under `data/`).
- Handle bad rows (unknown state, out-of-order timestamps, gaps > N hours = sleep → drop, do not count as a transition).

**Done when:** a raw CSV becomes an integer path that the engine accepts, with tests for gaps and unknown states.

---

## Phase 6 — Streamlit UI (App lead, 3–4 days; mock with Phase-1's P until the engine is ready)

Flow: **pick a profile or upload a log → see your pattern → drag sliders → see the payoff.**

- **Your day, as it is now:** bar chart of `hours_per_day(π)` per state ("If nothing changes you'll spend ~8 h/day in the Doomscroll Loop").
- **Where you get pulled in:** heat-map of `P` (rows = "right now", columns = "next"), highlight the sticky self-loop.
- **Bounce-back score:** from the spectral gap / `mean_first_passage` to Deep Work, in minutes ("After a doomscroll it takes ~2 h on average to get back to deep work").
- **What-if sliders:** one per top lever; show a before/after bar and "+X min/day".
- **Top 3 fixes** from `rank_levers`, in plain English.
- **Model health badge:** primitive? enough data? (from `is_primitive`, slot count, smoothing α) + a "show the math" expander.

UI copy rule: no "eigenvalue", "stationary", "spectral" in the main view.

**Done when:** a non-technical person can load a preset and tell you, unprompted, which habit to change.

---

## Phase 7 — Report and demo (everyone, last week)

Structure the write-up around the theorem:

1. Markov chains, transition matrices, stationary distributions (definitions).
2. Perron–Frobenius: statement, hypotheses (irreducible, primitive), proof sketch or reference, the counter-examples from Phase 1.
3. Application: states, estimation, π as long-run mix, spectral gap as recovery speed, first-passage times, sensitivity.
4. Validation: Phase-3 error-vs-N plots; Phase-4 first-order vs. exact.
5. Limitations: memoryless assumption, time-of-day effects, smoothing bias, self-reported states.

---

## Suggested schedule (3 people, ~3–4 weeks)

| Week | Math & Simulation | Data & Logging | App & Visualization |
|---|---|---|---|
| 1 | Phase 1 → Phase 2 | Phase 0 + start Phase 5 (schema, importer) | Wireframes; mock UI using hard-coded P |
| 2 | Phase 3 (archetypes, estimator, validation) | Finish Phase 5, preset profiles | Phase 6 with the real engine API |
| 3 | Phase 4 (levers) | Tests, edge cases, sample data | Plain-English copy, charts, model-health badge |
| 4 | Report sections 1–4 | Report data section | Demo script + report section on app |

**Interfaces to freeze early** (so work does not block): the integer-path format (`np.ndarray[int]`, values index `STATES`),
`estimate_P(path, n, alpha) -> P`, and the engine function names/signatures in the Phase-2 table.

---

## Common pitfalls checklist

- [ ] π from `eig(P.T)` (left), normalised to sum 1, real part, all entries > 0.
- [ ] Rows (not columns) sum to 1 after estimation, smoothing and perturbation.
- [ ] Hypotheses (irreducible / primitive) **checked at runtime**, not assumed.
- [ ] Zero-count rows handled (smoothing, or tell the user a state was never observed).
- [ ] State granularity: too many states → sparse counts; keep to ~5–7.
- [ ] Time slots are fixed length, so "π × waking hours" means something.
- [ ] No jargon in the UI; math lives in the engine, the report, and the "show the math" panel.
