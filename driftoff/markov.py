"""Module 2 — the Markov & Perron-Frobenius engine.

Pure functions on a row-stochastic transition matrix ``P`` (``P[i, j] = Pr(next = j | now = i)``).
No UI and no IO: everything the app shows is computed here from ``P`` at runtime.

Hypotheses used below (see CLAUDE.md for the exact theorem statements):

    stochastic  : P >= 0, every row sums to 1          -> rho(P) = 1 and P @ 1 = 1
    irreducible : transition graph strongly connected   -> PF: unique, strictly positive pi with pi P = pi
    primitive   : irreducible AND aperiodic (P^k > 0)   -> every other |lambda| < 1, mu P^k -> pi at rate |lambda_2|

Each public function says in its docstring which of these it needs. Functions that need a hypothesis check
it and raise :class:`HypothesisError` instead of silently returning a meaningless number.
"""

import networkx as nx
import numpy as np

from driftoff.config import SLOT_MINUTES, WAKING_HOURS

__all__ = [
    "HypothesisError",
    "validate_stochastic",
    "is_stochastic",
    "is_irreducible",
    "is_primitive",
    "check_hypotheses",
    "stationary",
    "eigenvalue_moduli",
    "second_eigenvalue",
    "spectral_gap",
    "relaxation_time",
    "expected_dwell",
    "fundamental_matrix",
    "mean_first_passage",
    "mean_return_time",
    "hours_per_day",
    "slots_to_minutes",
]

_GAP_TOL = 1e-12  # a spectral gap below this is treated as 0 (periodic / reducible chain)


class HypothesisError(ValueError):
    """A hypothesis of the Perron-Frobenius theory (stochastic / irreducible / primitive) does not hold."""


# --------------------------------------------------------------------------- hypothesis checks
def validate_stochastic(P, tol=1e-9):
    """Check that ``P`` is a square, finite, row-stochastic matrix and return it as a float array.

    Hypothesis: none — this *is* the precondition every other function relies on.
    Raises :class:`HypothesisError` naming the first violated condition.
    """
    A = np.asarray(P, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise HypothesisError(f"P must be a non-empty square matrix, got shape {A.shape}")
    if not np.isfinite(A).all():
        raise HypothesisError("P must contain only finite numbers (found NaN or inf)")
    if (A < 0).any():
        raise HypothesisError("P has negative entries; probabilities must be >= 0")
    sums = A.sum(axis=1)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=tol):
        bad = int(np.argmax(np.abs(sums - 1.0)))
        raise HypothesisError(f"every row of P must sum to 1; row {bad} sums to {sums[bad]:.6g}")
    return A


def is_stochastic(P, tol=1e-9):
    """Non-raising version of :func:`validate_stochastic` (for health checks)."""
    try:
        validate_stochastic(P, tol)
    except HypothesisError:
        return False
    return True


def is_irreducible(P):
    """True iff the graph with an edge i -> j whenever ``P[i, j] > 0`` is strongly connected.

    This is the graph-theoretic meaning of *irreducible*: every state can reach every other state.
    It is the hypothesis Perron-Frobenius needs for a unique, strictly positive stationary vector.
    """
    A = validate_stochastic(P)
    G = nx.from_numpy_array((A > 0).astype(int), create_using=nx.DiGraph)
    return bool(nx.is_strongly_connected(G))


def is_primitive(P):
    """True iff some power of ``P`` is strictly positive (irreducible AND aperiodic).

    By Wielandt's bound it suffices to test ``k = (n-1)^2 + 1``. The power is taken on the boolean zero/non-zero
    pattern (repeated squaring, clipped to {0, 1}), so tiny probabilities cannot underflow to 0.
    Primitivity is what makes ``|lambda| < 1`` for every eigenvalue other than 1.
    """
    A = validate_stochastic(P)
    n = len(A)
    base = (A > 0).astype(np.int64)
    k = (n - 1) ** 2 + 1
    result = np.eye(n, dtype=np.int64)
    while k:
        if k & 1:
            result = np.minimum(result @ base, 1)
        base = np.minimum(base @ base, 1)
        k >>= 1
    return bool(result.all())


def check_hypotheses(P):
    """Model-health summary ``{"stochastic", "irreducible", "primitive"}`` (all False if P is not stochastic)."""
    if not is_stochastic(P):
        return {"stochastic": False, "irreducible": False, "primitive": False}
    return {"stochastic": True, "irreducible": is_irreducible(P), "primitive": is_primitive(P)}


# --------------------------------------------------------------------------- stationary distribution
def stationary(P, check=True):
    """The stationary distribution ``pi`` (``pi P = pi``, ``sum(pi) = 1``): the Perron-Frobenius vector.

    Hypothesis: **irreducible** (PF guarantees existence, uniqueness and ``pi > 0``; aperiodicity is *not* needed).
    ``pi`` is the LEFT eigenvector of P for eigenvalue 1, i.e. an eigenvector of ``P.T``. The eigenvalue is chosen
    by distance to 1, not by largest real part (a periodic chain also has -1). Sign and scale are fixed by
    normalising to ``sum(pi) = 1``.

    With ``check=True`` (default) a non-stochastic or reducible ``P`` raises :class:`HypothesisError`.
    ``check=False`` skips the irreducibility and positivity checks and returns *a* stationary vector,
    which need not be unique or positive. Use it only to demonstrate the counter-examples.
    """
    A = validate_stochastic(P)
    if check and not is_irreducible(A):
        raise HypothesisError("P is not irreducible: some state cannot reach another, so pi is not unique/positive")
    w, V = np.linalg.eig(A.T)
    v = V[:, np.argmin(np.abs(w - 1.0))]
    if not np.allclose(v.imag, 0.0, atol=1e-10):
        raise HypothesisError("eigenvector for lambda = 1 is not real; P is not a valid stochastic matrix")
    pi = v.real / v.real.sum()
    if check and not (pi > 0).all():
        raise HypothesisError(f"numerical pi is not strictly positive: {pi}")
    return pi


# --------------------------------------------------------------------------- spectrum
def eigenvalue_moduli(P):
    """Moduli ``|lambda|`` of all eigenvalues of ``P``, largest first (the first is always 1 for stochastic P)."""
    A = validate_stochastic(P)
    return np.sort(np.abs(np.linalg.eigvals(A)))[::-1]


def second_eigenvalue(P):
    """``|lambda_2|``: the second-largest eigenvalue modulus; it sets the rate at which ``mu P^k -> pi``.

    Hypothesis: **primitive** for ``|lambda_2| < 1``. A periodic or reducible chain gives ``|lambda_2| = 1``.
    """
    mods = eigenvalue_moduli(P)
    return float(mods[1]) if len(mods) > 1 else 0.0


def spectral_gap(P):
    """``1 - |lambda_2|``: how quickly the chain forgets where it started (larger = faster recovery).

    Hypothesis: **primitive** for a positive gap. Returns 0 for periodic or reducible chains.
    """
    gap = 1.0 - second_eigenvalue(P)
    return 0.0 if gap < _GAP_TOL else gap


def relaxation_time(P):
    """``1 / (1 - |lambda_2|)`` slots: the typical time to get back to the long-run mix after a disturbance.

    Hypothesis: **primitive**. Returns ``inf`` when the gap is 0 (the chain never settles).
    """
    gap = spectral_gap(P)
    return np.inf if gap == 0.0 else 1.0 / gap


# --------------------------------------------------------------------------- times in slots
def expected_dwell(P):
    """Expected consecutive slots spent in each state per visit: ``1 / (1 - P_ii)`` (geometric).

    Hypothesis: stochastic only. This is the "stickiness" of a loop. An absorbing state (``P_ii = 1``) gives ``inf``.
    """
    A = validate_stochastic(P)
    with np.errstate(divide="ignore"):
        return 1.0 / (1.0 - np.diag(A))


def fundamental_matrix(P, pi=None):
    """``Z = (I - P + 1 pi^T)^(-1)``, the fundamental matrix of an ergodic chain.

    Hypothesis: **irreducible**. Then ``I - P + 1 pi^T`` is invertible because eigenvalue 1 is simple (PF).
    ``pi`` defaults to :func:`stationary`.
    """
    A = validate_stochastic(P)
    if pi is None:
        pi = stationary(A)
    n = len(A)
    return np.linalg.inv(np.eye(n) - A + np.outer(np.ones(n), pi))


def mean_first_passage(P):
    """``M[i, j]``: expected number of slots to first reach state j when starting from state i (i != j).

    ``M[i, j] = (Z_jj - Z_ij) / pi_j``. The diagonal is 0 by this formula and is not used; for the expected
    time to come *back* to j, see :func:`mean_return_time`.
    Hypothesis: **irreducible**. This is the "bounce-back" time, e.g. Doomscroll Loop -> Deep Work.
    """
    A = validate_stochastic(P)
    pi = stationary(A)
    Z = fundamental_matrix(A, pi)
    return (np.diag(Z)[None, :] - Z) / pi[None, :]


def mean_return_time(P):
    """Expected slots between successive visits to each state: ``1 / pi_i`` (Kac's formula).

    Hypothesis: **irreducible** (so that ``pi > 0``).
    """
    return 1.0 / stationary(P)


# --------------------------------------------------------------------------- user units
def hours_per_day(pi, waking_hours=WAKING_HOURS):
    """Expected hours per waking day in each state: ``pi_i * waking_hours`` (needs fixed-length slots)."""
    return np.asarray(pi, dtype=float) * waking_hours


def slots_to_minutes(slots):
    """Convert a number (or array) of slots to minutes using ``SLOT_MINUTES``."""
    return np.asarray(slots, dtype=float) * SLOT_MINUTES
