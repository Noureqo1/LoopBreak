"""Estimating the transition matrix ``P`` from logged slot paths (Module 2).

A *path* is an integer array of state indices, one per fixed-length slot. A log can have several path *segments*
(e.g. one per waking day): pairs are counted inside a segment only, never across a sleep gap.

    c_ij  = number of slots in state i immediately followed by state j
    P_ij  = (c_ij + alpha) / (sum_j c_ij + n * alpha)        (additive / Laplace smoothing)

With ``alpha > 0`` every entry is positive, so the estimate is **primitive** and Perron-Frobenius applies. That is a
modelling choice that biases the estimate towards uniform rows, so ``alpha`` is always reported (see
:func:`data_health`).
"""

import numpy as np

from driftoff.config import DEFAULT_ALPHA, MIN_TRANSITIONS_PER_ROW, SLOTS_PER_DAY
from driftoff.markov import HypothesisError, check_hypotheses

__all__ = ["count_transitions", "estimate_P", "data_health"]


def _segments(paths):
    """Normalise "one path" or "a list of path segments" to a list of 1-D int arrays."""
    if isinstance(paths, np.ndarray) and paths.ndim == 1:
        return [paths]
    paths = list(paths)
    if paths and all(np.isscalar(x) for x in paths):  # a plain list of ints is one path
        return [np.asarray(paths)]
    return [np.asarray(p) for p in paths]


def count_transitions(paths, n):
    """The n x n count matrix ``C[i, j]`` of consecutive pairs (i -> j) inside each segment."""
    C = np.zeros((n, n), dtype=np.int64)
    for seg in _segments(paths):
        seg = seg.astype(np.int64, copy=False)
        if seg.size and (seg.min() < 0 or seg.max() >= n):
            raise ValueError(f"path contains a state index outside 0..{n - 1}")
        if seg.size >= 2:
            np.add.at(C, (seg[:-1], seg[1:]), 1)
    return C


def _normalise(C, alpha):
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    S = C.astype(float) + alpha
    sums = S.sum(axis=1, keepdims=True)
    if (sums == 0).any():
        never = [int(i) for i in np.flatnonzero(sums[:, 0] == 0)]
        raise HypothesisError(f"state(s) {never} were never left in the data; use alpha > 0 or log more")
    return S / sums


def estimate_P(paths, n, alpha=DEFAULT_ALPHA):
    """Smoothed maximum-likelihood estimate of ``P`` from one path or a list of path segments.

    Returns a row-stochastic matrix. Raises :class:`HypothesisError` if ``alpha == 0`` and some state is never left
    (its row would be 0/0).
    """
    return _normalise(count_transitions(paths, n), alpha)


def data_health(counts, alpha=DEFAULT_ALPHA):
    """Is there enough data, and does the estimate satisfy the PF hypotheses?

    Returns a dict with ``transitions`` (total pairs), ``row_counts`` (pairs leaving each state), ``unseen_states``
    (never left), ``thin_states`` (fewer than ``MIN_TRANSITIONS_PER_ROW``), ``days`` (transitions / slots per day),
    ``alpha``, ``enough_data`` and the ``stochastic`` / ``irreducible`` / ``primitive`` flags of the smoothed estimate.
    """
    C = np.asarray(counts)
    rows = C.sum(axis=1)
    out = {
        "transitions": int(C.sum()),
        "row_counts": [int(r) for r in rows],
        "unseen_states": [int(i) for i in np.flatnonzero(rows == 0)],
        "thin_states": [int(i) for i in np.flatnonzero(rows < MIN_TRANSITIONS_PER_ROW)],
        "days": float(C.sum()) / SLOTS_PER_DAY,
        "alpha": alpha,
    }
    out["enough_data"] = not out["thin_states"]
    try:
        out.update(check_hypotheses(_normalise(C, alpha)))
    except HypothesisError:
        out.update({"stochastic": False, "irreducible": False, "primitive": False})
    return out
