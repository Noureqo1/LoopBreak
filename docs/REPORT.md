# DriftOff: Markov Chains and the Perron–Frobenius Theorem Applied to Daily Attention

> **DRAFT for the team to edit.** Every number below was produced by a script in this repository (named next to each
> table). If you change a matrix or a setting, re-run `make report-figs` and update the numbers. Do not edit them by hand.

**Course:** Discrete Mathematics · **Topic:** Markov chains and the Perron–Frobenius theorem
**Team roles:** Math & Simulation Lead · Data & Logging Lead · App & Visualization Lead

---

## Abstract

We model a person's waking day as a sequence of activity states sampled every 5 minutes (*Deep Work, Quick Check,
Social Feed, Doomscroll Loop, Rest*) and estimate the transition matrix `P` of a finite Markov chain from their log.
The Perron–Frobenius (PF) theorem then gives three things that screen-time totals cannot:

1. the long-run share of time in each activity (the stationary distribution `π`);
2. how sticky distraction loops are and how fast the person recovers (dwell times, the spectral gap `1 − |λ₂|`, and
   mean first-passage times);
3. which single habit change buys back the most focus time (exact and first-order perturbation of `π`).

We check every claim of the theorem by computation, show that it fails when its hypotheses fail, validate the
estimator on synthetic data with a known answer, and wrap the engine in a local-first app for non-technical users.

---

## 1. Markov chains: definitions

**States.** A finite set `S = {1, …, n}`, here `n = 5`. Time is cut into fixed slots of 5 minutes, so a waking day of
16 h is 192 steps. Because slots have a fixed length, "fraction of steps in state i" equals "fraction of time in state i".

**Markov chain.** A sequence `X₀, X₁, …` with values in `S` such that
`Pr(X_{t+1} = j | X_t = i, X_{t−1}, …, X₀) = Pr(X_{t+1} = j | X_t = i) = P_ij` (memoryless, time-homogeneous).

**Transition matrix.** `P = (P_ij)` is **row-stochastic**: `P_ij ≥ 0` and `Σ_j P_ij = 1` for every row. If `μ_t` is the
row vector of probabilities at step `t`, then `μ_{t+1}ᵀ = μ_tᵀ P` and `μ_tᵀ = μ₀ᵀ Pᵗ`.

**Transition graph.** A directed graph `G(P)` on `S` with an edge `i → j` whenever `P_ij > 0`. Graph language gives
the two hypotheses of the theorem:

- `P` is **irreducible** if `G(P)` is strongly connected: every state can reach every other state.
- The **period** of state `i` is `gcd{k ≥ 1 : (Pᵏ)_ii > 0}`. An irreducible chain is **aperiodic** if the period is 1
  (one self-loop `P_ii > 0` is enough).
- `P` is **primitive** if some power is strictly positive, `Pᵏ > 0`. For a non-negative matrix,
  primitive ⇔ irreducible **and** aperiodic. Wielandt's bound says it is enough to test `k = (n − 1)² + 1`
  (`k = 17` for `n = 5`).

**Stationary distribution.** A probability row vector `π` (`π ≥ 0`, `Σπ_i = 1`) with `πᵀ P = πᵀ`. So `π` is a **left**
eigenvector of `P` for eigenvalue 1, an eigenvector of `Pᵀ`. The right eigenvector for 1 is just `𝟙`, since `P𝟙 = 𝟙`
says the rows sum to 1, and it carries no information.

---

## 2. The Perron–Frobenius theorem for stochastic matrices

**Theorem.** Let `P` be an `n × n` row-stochastic matrix.

| Claim | Hypothesis |
|---|---|
| (a) The spectral radius is `ρ(P) = 1`, and 1 is an eigenvalue (`P𝟙 = 𝟙`). | stochastic |
| (b) There is a stationary distribution `π ≥ 0`. | stochastic |
| (c) `λ = 1` is a **simple** eigenvalue and `π` is **unique** and **strictly positive**. | **irreducible** |
| (d) Every other eigenvalue has `|λ| < 1` (strict dominance). | **primitive** |
| (e) For every start `μ₀`: `‖μ₀ᵀ Pᵏ − πᵀ‖ = O(|λ₂|ᵏ)` (up to a polynomial factor if `λ₂` is defective). | primitive |
| (f) Ergodic theorem: the long-run fraction of steps spent in `i` tends to `π_i` almost surely. | irreducible |

**Proof sketch** (full proofs: Seneta, *Non-negative Matrices and Markov Chains*, ch. 1; Horn & Johnson, *Matrix
Analysis*, ch. 8).

- *(a)* For any eigenpair `Pv = λv`, take `i` with `|v_i|` maximal: `|λ||v_i| = |Σ_j P_ij v_j| ≤ Σ_j P_ij |v_i| = |v_i|`,
  so `|λ| ≤ 1`. And `P𝟙 = 𝟙`.
- *(b)* `μ ↦ μᵀP` maps the probability simplex (compact and convex) into itself, so Brouwer's fixed-point theorem gives a
  fixed point. (Alternatively, take a limit point of the Cesàro averages `(1/K) Σ_{k<K} μ₀ᵀPᵏ`.)
- *(c) positivity.* Suppose `π_j = 0`. Then `0 = π_j = Σ_i π_i P_ij`, and every term is ≥ 0, so `π_i = 0` for every `i`
  with an edge `i → j`. Repeating backwards along edges and using strong connectivity gives `π = 0`, which contradicts `Σπ_i = 1`.
- *(c) uniqueness.* If `π` and `π'` are both stationary, let `c = min_i π_i / π'_i` and `w = π − cπ'`. Then `w ≥ 0`, `wᵀP = wᵀ`
  and `w` has a zero entry. By the positivity argument `w = 0`, so `π = cπ'`, and normalising gives `c = 1`. (That the
  eigenvalue is *algebraically* simple needs a little more; see the references.)
- *(d)* Let `A = Pᵏ > 0`. In the argument of (a) applied to `A`, equality `|μ| = 1` forces every `|v_j| = |v_i|`
  (all `A_ij > 0`) with a common phase, so `v` is constant and `μ = 1`: the only eigenvalue of `A` on the unit circle
  is 1. If `P` had an eigenvalue `λ` with `|λ| = 1`, then `λᵏ` is such an eigenvalue of `Pᵏ`, so `λᵏ = 1`. Also
  `P^{k+1} = P·Pᵏ > 0` (no zero rows), so `λ^{k+1} = 1` as well. Hence `λ = λ^{k+1}/λᵏ = 1`.
- *(e)* Write `μ₀ᵀ = πᵀ + Σ_{r≥2} c_r u_rᵀ` in the left eigenbasis. Then `μ₀ᵀPᵏ − πᵀ = Σ_{r≥2} c_r λ_rᵏ u_rᵀ`, which is
  dominated by `|λ₂|ᵏ`.

### 2.1 Verified by computation (`scripts/pf_demo.py`, `make demo`)

We use the *Afternoon Doomscroller* matrix (rows: now, columns: next, order as listed above):

```
            DW    QC    SF    DL    Rest
Deep Work  0.80  0.10  0.03  0.02  0.05
Quick Chk  0.20  0.30  0.30  0.15  0.05
Social     0.05  0.10  0.40  0.40  0.05
Doomscrl   0.02  0.03  0.10  0.85  0.00
Rest       0.30  0.10  0.10  0.10  0.40
```

| Check | Result |
|---|---|
| stochastic | yes |
| strongly connected (irreducible) | yes |
| `P¹⁷ > 0` (primitive, Wielandt bound) | yes |
| eigenvalue moduli | `1, 0.8344, 0.4342, 0.3264, 0.1550`, with exactly one of modulus 1 |
| `π` from left eigenvector, from a linear solve, and from power iteration | `[0.2231, 0.0798, 0.1433, 0.5166, 0.0372]` for all three; they agree to `2.6 × 10⁻¹⁵` |
| `π > 0`, `Σπ = 1`, `πᵀP = πᵀ` | yes, yes, yes |
| ratio of consecutive errors `‖μ₀ᵀPᵏ − π‖₁` | `0.8344 = |λ₂|` |

So this person spends **51.7 % of the day, about 8.3 h, in the Doomscroll Loop** in the long run. Starting from the
Doomscroll Loop, the distance to `π` falls geometrically at rate `|λ₂|` (Figure 1).

![Figure 1: convergence to pi is geometric with rate |lambda_2|](figs/pf_convergence.png)

*Figure 1. `‖e_Doomscroll Pᵏ − π‖₁` on a log scale (from `make demo`). The slope matches `log|λ₂|`.*

### 2.2 When the hypotheses fail

- **Periodic** `[[0,1],[1,0]]`: irreducible, but the period is 2. The eigenvalues are `1` and `−1`, so there is no
  strict dominance. `π = [½, ½]` exists and is unique (irreducibility is enough for (c)), but `e₀Pᵏ` alternates
  `[1,0], [0,1], …` forever and never converges. So (d)–(e) really need aperiodicity.
- **Reducible** `[[1,0],[½,½]]`: state 0 is absorbing. The only stationary vector is `[1, 0]`, which is not strictly
  positive. So (c) really needs irreducibility.

The engine checks these hypotheses at runtime (`markov.check_hypotheses`) and raises a `HypothesisError` rather than
returning a meaningless number.

---

## 3. Application: from a log to advice

### 3.1 Estimating `P`
Count consecutive pairs inside each logged session, `c_ij = #{t : X_t = i, X_{t+1} = j}`, and normalise each row with
additive (Laplace) smoothing:

`P̂_ij = (c_ij + α) / (Σ_j c_ij + nα)`, with default `α = 0.5`.

Without smoothing, a real log often breaks the hypotheses. A state that is never left gives a 0/0 row, and a switch that
is never observed becomes "impossible", which can make the chain reducible. With `α > 0` every entry is positive, so
`P̂` is primitive and PF applies. The price is a bias towards uniform rows, so the app always reports `α` and a
"model health" check (§5). Gaps longer than 3 h between check-ins are treated as sleep or time away: the path is cut
there and no transition is counted across the gap.

### 3.2 What the user sees, and where it comes from

| User-facing quantity | Formula | PF hypothesis |
|---|---|---|
| Hours per day in state `i` | `π_i × 16 h` | irreducible |
| Minutes per visit ("stickiness") | `1 / (1 − P_ii)` slots (geometric dwell) | stochastic |
| "Back every …" | mean return time `1/π_i` (Kac) | irreducible |
| Bounce-back to Deep Work | mean first passage `m_ij = (Z_jj − Z_ij)/π_j`, `Z = (I − P + 𝟙πᵀ)⁻¹` | irreducible (makes `Z` exist) |
| "Settles back into its usual rhythm in …" | relaxation time `1 / (1 − |λ₂|)` slots | primitive |
| Main way into a loop | largest long-run flow `π_i P_ij`, `i ≠ j` | irreducible |
| Top fixes / what-if | exact `π̃` of `P̃ = P + E`; first order `πᵀ E Z` | irreducible before and after |

`m_ij` solves `m_ij = 1 + Σ_{k≠j} P_ik m_kj`. In the tests we check it against a direct solve of `(I − Q)t = 𝟙` on the
sub-matrix `Q` that leaves out the target state.

**Afternoon Doomscroller** (`make engine`): a doomscroll lasts **33 min** per visit on average. After one, it takes
**124 min** on average to get back to Deep Work (85 min from Quick Check, 110 min from Social Feed, 62 min from Rest).
The relaxation time is about **6 slots, or 30 min**.

### 3.3 The three archetypes

`driftoff/synthetic.py` defines three primitive archetype matrices. They are used as validation ground truth and as
demo profiles.

| Archetype | Deep Work h/day | Doomscroll h/day | `|λ₂|` | gap | minutes per doomscroll | Doomscroll → Deep Work |
|---|---|---|---|---|---|---|
| High-Focus Builder | 13.1 | 0.1 | 0.564 | 0.436 | 10 | 17 min |
| Afternoon Doomscroller | 3.6 | 8.3 | 0.834 | 0.166 | 33 | 124 min |
| Late-Night Rabbit Hole | 0.9 | 12.4 | 0.733 | 0.267 | 63 | 303 min |

**Observation (an honest nuance).** The Rabbit Hole has the stickier loop and much the slower bounce-back to Deep Work,
yet it has the *larger* spectral gap. The gap measures how fast the chain forgets where it started and returns to
*its own* long-run mix. For the Rabbit Hole that mix is mostly doomscrolling, so the chain "recovers" quickly to a bad
place. The gap is therefore not a "recovery to focus" score. For that the app uses the mean first-passage time to the
focus state, and it reports the relaxation time only as "how quickly your day settles back into its usual rhythm".

### 3.4 Habit levers (perturbation)

A lever moves probability `δ` inside one row `i`, from column `src` to column `dst`: `P̃ = P + E` with
`E_{i,src} = −δ` and `E_{i,dst} = +δ`. Every row of `E` sums to 0, so `P̃` stays stochastic. Entries stay ≥ 0 because
`δ` is clipped to `P_{i,src}`.

**Exact identity.** From `π̃ᵀ = π̃ᵀ(P + E)` we get `π̃ᵀ(I − P) = π̃ᵀE`. Multiplying by `Z`, and using
`(I − P)Z = I − 𝟙πᵀ` and `π̃ᵀ𝟙 = 1`, gives

`π̃ᵀ − πᵀ = π̃ᵀ E Z` (exact), and therefore `dπᵀ ≈ πᵀ E Z` (first order).

The ranker (`levers.rank_levers`) tries every `(i, src, dst)` with `δ = 0.05` (96 candidate moves for the
Doomscroller) and ranks them by the **exact** gain in the Deep Work share, computed by recomputing `π̃`.

| Rank | Lever (plain English, from `make levers`) | exact Δπ_DW | first order | min/day |
|---|---|---|---|---|
| 1 | In Doomscroll Loop, switch to Deep Work 5 % more often instead of staying | +0.1093 | +0.1429 | +105 |
| 2 | In Doomscroll Loop, go to Deep Work instead of Social Feed | +0.1073 | +0.1272 | +103 |
| 3 | In Doomscroll Loop, switch to Rest 5 % more often instead of staying | +0.0575 | +0.0719 | +55 |
| 5 | In Deep Work, stay with it instead of drifting to Quick Check | +0.0525 | +0.0425 | +50 |
| – | In Quick Check, go to Deep Work instead of Social Feed (friction on the feed) | +0.0200 | +0.0196 | +19 |

The headline result is that **making the loop easier to leave beats adding friction at the gateway by more than 5×.** The
"obvious" fix (*Quick Check → Social Feed*) is worth about 19 min/day. Leaving the Doomscroll Loop sooner is worth about
105 min/day, because the loop holds about half of `π`. Of all the transition quantities, `π` is most sensitive to that
row.

![Figure 2: first-order vs exact](figs/lever_first_order.png)

*Figure 2. First-order prediction (dashed) vs exact recompute (solid) as `δ` grows (from `make levers`).*

The first-order formula is excellent for the Quick Check lever (0.0196 vs 0.0200). For the loop lever it overshoots
(0.143 vs 0.109 at `δ = 0.05`): the exact identity shows that the error is `(π̃ − π)ᵀ E Z`, which is large when `π`
itself moves a lot. As `δ → 0` the two agree. In a test, a finite-difference derivative matches `πᵀEZ` to a relative
error of 10⁻⁴, and at `δ = 0.001` the first-order and exact values agree within 1 %. This is why the app ranks levers
by the exact recompute and keeps the linear formula for explanation.

---

## 4. Validation

### 4.1 Does the estimator recover a known chain? (`scripts/validate_estimator.py`, `make validate`)

For each archetype we simulated `N` slots from the true `P`, estimated `P̂` with `α = 0.5`, and averaged the error over 3
seeds. About 192 slots make one day.

| Archetype | N | ≈ days | max abs error of `P̂` | L1 error of `π̂` | abs error of `|λ̂₂|` |
|---|---|---|---|---|---|
| High-Focus Builder | 500 | 2.6 | 0.264 | 0.057 | 0.064 |
| | 5 000 | 26 | 0.122 | 0.015 | 0.039 |
| | 50 000 | 260 | 0.030 | 0.008 | 0.020 |
| | 500 000 | 2 604 | 0.012 | 0.002 | 0.008 |
| Afternoon Doomscroller | 500 | 2.6 | 0.115 | 0.102 | 0.030 |
| | 5 000 | 26 | 0.036 | 0.028 | 0.002 |
| | 50 000 | 260 | 0.011 | 0.010 | 0.002 |
| | 500 000 | 2 604 | 0.006 | 0.003 | 0.001 |
| Late-Night Rabbit Hole | 500 | 2.6 | 0.189 | 0.057 | 0.061 |
| | 5 000 | 26 | 0.069 | 0.025 | 0.010 |
| | 50 000 | 260 | 0.016 | 0.007 | 0.004 |
| | 500 000 | 2 604 | 0.005 | 0.002 | 0.001 |

![Figure 3: estimator error vs N](figs/estimator_error.png)

*Figure 3. All three errors shrink roughly like `1/√N`, which is the expected rate for counting estimates.*

The worst row error of `P̂` is driven by states that are rarely visited. The Builder almost never doomscrolls, so that
row has few observations. This is exactly why the app counts the transitions out of every state and warns when any
state has fewer than 30 ("not enough data per row"). The 14-day Builder demo profile triggers this warning on purpose.

### 4.2 Smoothing strength (`docs/figs/alpha_bias.png`)

Mean L1 error of `π̂` over 20 seeds, Afternoon Doomscroller:

| N | α = 0.01 | α = 0.5 | α = 2 | α = 5 |
|---|---|---|---|---|
| 200 | 0.226 | **0.213** | 0.233 | 0.312 |
| 500 | 0.150 | **0.146** | 0.148 | 0.189 |
| 2 000 | 0.073 | **0.072** | 0.072 | 0.081 |

![Figure 4: smoothing bias](figs/alpha_bias.png)

A little smoothing helps slightly and guarantees primitivity. Heavy smoothing pulls `P̂` towards uniform rows and hurts.
The effect of `α` fades as `N` grows. `α = 0.5` is the default.

### 4.3 Other checks (in `tests/`, 138 tests; `make test`)

- `π` from the left eigenvector agrees with a linear solve on 20 random chains (to 10⁻¹⁰); `m_ij` agrees with an
  absorbing-chain solve.
- The long-run frequencies of a simulated path converge to `π` (ergodic theorem).
- **The planted lever is found from data:** on a 50 000-slot simulated log of the Doomscroller, the ranker working on
  `P̂` alone finds the same top lever (leave the Doomscroll Loop for Deep Work).
- Importing a log: forward-filling into slots, splitting at sleep gaps (no transition is counted across a gap), skipping
  unknown activities with a note, and sorting out-of-order rows.
- The UI: every demo profile renders without errors, the main view contains no math words, and moving a what-if slider
  changes the payoff.

---

## 5. The app (Module 4)

`make app` opens a local Streamlit page with four tabs. *Your pattern* shows a model-health badge, hours per day, a
heat-map of "what you do next", the stickiest loop and its main entry, and bounce-back times. *Fix it* shows the top 3
fixes in plain English, what-if sliders with before/after bars, and a "try your own change" form. *Check in* has
one-tap logging. *Show the math* shows `P`, `π`, the eigenvalue moduli, the hypothesis checks, `α`, and first order vs
exact for the top lever. The main view never says "eigenvalue", "stationary" or "spectral". The math tab is the only
place where they appear. Data never leaves the machine.

On the 14-day *Afternoon Doomscroller* demo log, which the app sees only as a CSV of check-ins, it estimates 8.3 h/day
of doomscrolling and 3.7 h/day of Deep Work, and finds the same top fix (+113 min/day estimated vs +105 for the true
`P`). The difference is estimation error from two weeks of data.

---

## 6. Limitations

- **Memoryless assumption.** The next activity is modelled as depending only on the current one. Real attention
  depends on the time of day (the "afternoon" in Afternoon Doomscroller), on how long you have already been scrolling,
  and on outside events. A higher-order chain or a time-inhomogeneous `P(t)` would capture more, at the cost of many
  more parameters to estimate.
- **Fixed slots.** Forward-filling 5-minute slots turns irregular check-ins into a regular path. Very short switches
  inside one slot are lost (the last report in a slot wins), and a missed check-in stretches the previous activity.
- **Smoothing bias.** `α > 0` guarantees the PF hypotheses but invents a little probability for switches that never
  happened. It matters most when data is thin, which is exactly when the app shows its "early estimate" badge.
- **Self-reported states.** The five categories are coarse and subjective; logging itself may change behaviour.
- **Levers are what-ifs, not predictions.** A lever assumes that one probability can be changed while everything else
  stays the same. A real habit change can shift several rows at once.
- **The spectral gap is not a focus score** (§3.3). It measures the speed of return to the person's own long-run mix.

---

## References

- E. Seneta, *Non-negative Matrices and Markov Chains*, 2nd ed., Springer, 1981 — Perron–Frobenius for stochastic matrices.
- R. A. Horn and C. R. Johnson, *Matrix Analysis*, 2nd ed., Cambridge, 2013 — ch. 8, non-negative matrices.
- J. G. Kemeny and J. L. Snell, *Finite Markov Chains*, Springer, 1976 — fundamental matrix, first-passage times.
- D. A. Levin, Y. Peres and E. L. Wilmer, *Markov Chains and Mixing Times*, 2nd ed., AMS, 2017 — convergence, relaxation time.
- C. D. Meyer, "The role of the group generalized inverse in the theory of finite Markov chains", *SIAM Review* 17 (1975) — sensitivity of `π`.

## Appendix: reproducing every number

```
make setup         # once
make test          # 138 tests
make report-figs   # Figures 1–4 and the tables in §2.1, §3.4, §4.1, §4.2
make engine        # §3.2 numbers
make app           # §5
```
