"""Synthetic ground truth: archetype transition matrices and a timeline simulator.

Because the true ``P`` of an archetype is known, we can check that the estimator recovers it
(``estimate_P -> P``, ``pi_hat -> pi``, ``|lambda_2_hat| -> |lambda_2|``) and that the lever ranker finds the lever we
planted. The same archetypes are the app's demo profiles. Row/column order = ``config.STATES``:
Deep Work, Quick Check, Social Feed, Doomscroll Loop, Rest. Every archetype is strictly positive on enough entries to be
**primitive** (checked in the tests), so Perron-Frobenius applies to it.
"""

import numpy as np

from driftoff.markov import validate_stochastic

__all__ = ["HIGH_FOCUS_BUILDER", "AFTERNOON_DOOMSCROLLER", "LATE_NIGHT_RABBIT_HOLE", "ARCHETYPES", "simulate"]

# Mostly deep work; quick checks usually lead back to work; the loop exists but is easy to leave.
HIGH_FOCUS_BUILDER = np.array([
    [0.90, 0.05, 0.01, 0.00, 0.04],  # Deep Work
    [0.50, 0.25, 0.10, 0.02, 0.13],  # Quick Check
    [0.30, 0.20, 0.30, 0.10, 0.10],  # Social Feed
    [0.20, 0.10, 0.10, 0.50, 0.10],  # Doomscroll Loop
    [0.50, 0.10, 0.05, 0.00, 0.35],  # Rest
])

# The Phase-1 matrix (same numbers as scripts/pf_demo.py): an 85% sticky loop, fed by Social Feed.
AFTERNOON_DOOMSCROLLER = np.array([
    [0.80, 0.10, 0.03, 0.02, 0.05],  # Deep Work
    [0.20, 0.30, 0.30, 0.15, 0.05],  # Quick Check
    [0.05, 0.10, 0.40, 0.40, 0.05],  # Social Feed
    [0.02, 0.03, 0.10, 0.85, 0.00],  # Doomscroll Loop (85% stay)
    [0.30, 0.10, 0.10, 0.10, 0.40],  # Rest
])

# Quick checks slide into the feed, the feed slides into a 92% loop, and Rest rarely leads back to work.
LATE_NIGHT_RABBIT_HOLE = np.array([
    [0.70, 0.15, 0.08, 0.02, 0.05],  # Deep Work
    [0.10, 0.25, 0.40, 0.20, 0.05],  # Quick Check
    [0.02, 0.05, 0.38, 0.50, 0.05],  # Social Feed
    [0.01, 0.02, 0.03, 0.92, 0.02],  # Doomscroll Loop (92% stay)
    [0.10, 0.20, 0.25, 0.25, 0.20],  # Rest
])

ARCHETYPES = {
    "High-Focus Builder": HIGH_FOCUS_BUILDER,
    "Afternoon Doomscroller": AFTERNOON_DOOMSCROLLER,
    "Late-Night Rabbit Hole": LATE_NIGHT_RABBIT_HOLE,
}


def simulate(P, n_steps, start=0, rng=None):
    """Simulate ``n_steps`` slots of the chain ``P`` starting in state ``start``; returns an int array of state indices.

    Hypothesis: stochastic (checked). ``rng`` may be ``None``, an int seed or a ``numpy.random.Generator``.
    Each step draws ``u ~ U[0, 1)`` and picks the first ``j`` with ``cumsum(P[i])[j] > u``.
    """
    A = validate_stochastic(P)
    n = len(A)
    if not 0 <= start < n:
        raise ValueError(f"start must be a state index in 0..{n - 1}, got {start}")
    rng = np.random.default_rng(rng)
    cum = np.cumsum(A, axis=1)
    cum[:, -1] = 1.0  # guard against rounding: the last bucket always closes at 1
    u = rng.random(n_steps)
    path = np.empty(n_steps, dtype=np.int64)
    if n_steps == 0:
        return path
    path[0] = state = start
    for t in range(1, n_steps):
        state = int(np.searchsorted(cum[state], u[t], side="right"))
        path[t] = state
    return path
