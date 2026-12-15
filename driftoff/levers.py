"""Module 3 — habit levers: "if I change one habit, how does my long-run day change?"

A *lever* moves probability ``delta`` inside one row ``i`` of ``P``, from column ``src`` to column ``dst``
(e.g. row Quick Check: less Social Feed, more Deep Work). The row still sums to 1, so the new matrix ``P~`` is
stochastic, and its Perron-Frobenius vector ``pi~`` is the new long-run mix. Two ways to get the change:

    exact        : pi~ - pi, recomputing the stationary distribution of P~      (used for ranking)
    first order  : d pi^T ~= pi^T E Z,  E = P~ - P (rows sum to 0), Z = (I - P + 1 pi^T)^(-1)

Hypothesis: **irreducible** before and after the change (checked by ``markov.stationary``). A lever that would make the
chain reducible (e.g. removing the only way out of a state) is skipped by the ranker.
"""

from dataclasses import dataclass

import numpy as np

from driftoff.config import WAKING_HOURS
from driftoff.markov import HypothesisError, fundamental_matrix, stationary, validate_stochastic

__all__ = [
    "Lever",
    "perturb",
    "apply_changes",
    "perturbation_matrix",
    "first_order_change",
    "rank_levers",
    "describe_lever",
    "share_to_minutes",
]


@dataclass(frozen=True)
class Lever:
    """One habit tweak and its payoff for the ``target`` state.

    ``gain_share`` is the exact change of ``pi[target]``; ``first_order`` the linear prediction ``(pi^T E Z)[target]``;
    ``minutes_per_day`` is ``gain_share`` in minutes of a waking day; ``delta`` is the probability actually moved.
    """

    row: int
    src: int
    dst: int
    delta: float
    target: int
    gain_share: float
    first_order: float
    minutes_per_day: float


def share_to_minutes(share, waking_hours=WAKING_HOURS):
    """A change in long-run share -> minutes per waking day."""
    return share * waking_hours * 60


def _check_move(n, i, src, dst, delta):
    if not all(0 <= k < n for k in (i, src, dst)):
        raise ValueError(f"state indices must be in 0..{n - 1}, got row={i}, src={src}, dst={dst}")
    if src == dst:
        raise ValueError("src and dst must differ")
    if delta < 0:
        raise ValueError(f"delta must be >= 0, got {delta}")


def perturb(P, i, src, dst, delta):
    """Copy of ``P`` with ``delta`` moved in row ``i`` from column ``src`` to ``dst``.

    ``delta`` is clipped to ``P[i, src]`` so entries stay >= 0; the row sum is unchanged, so the result is stochastic.
    """
    A = validate_stochastic(P).copy()
    _check_move(len(A), i, src, dst, delta)
    delta = min(delta, A[i, src])
    A[i, src] -= delta
    A[i, dst] += delta
    return A


def apply_changes(P, changes):
    """Apply several ``(i, src, dst, delta)`` moves in order (each clipped against the current matrix)."""
    A = validate_stochastic(P).copy()
    for i, src, dst, delta in changes:
        A = perturb(A, i, src, dst, delta)
    return A


def perturbation_matrix(n, i, src, dst, delta):
    """The matrix ``E`` of one move: ``-delta`` at ``(i, src)``, ``+delta`` at ``(i, dst)``; every row sums to 0."""
    _check_move(n, i, src, dst, delta)
    E = np.zeros((n, n))
    E[i, src] -= delta
    E[i, dst] += delta
    return E


def first_order_change(P, E):
    """First-order change of the stationary distribution, ``pi^T E Z``, for a row-sum-zero perturbation ``E``.

    Hypothesis: **irreducible** ``P`` (so ``Z`` exists). Accurate for small ``E``; use :func:`perturb` +
    ``stationary`` for the exact answer.
    """
    A = validate_stochastic(P)
    E = np.asarray(E, dtype=float)
    if not np.allclose(E.sum(axis=1), 0.0):
        raise ValueError("every row of E must sum to 0 so that P + E stays stochastic")
    pi = stationary(A)
    return pi @ E @ fundamental_matrix(A, pi)


def rank_levers(P, target=0, delta=0.05):
    """Try every single move of size ``delta`` and rank by the exact gain in ``pi[target]`` (largest first).

    Skips ``src == dst``, moves with nothing to take (``P[i, src] == 0``) and moves that would break irreducibility.
    """
    A = validate_stochastic(P)
    n = len(A)
    pi = stationary(A)
    ZT = fundamental_matrix(A, pi)[:, target]  # only column `target` of Z is needed for the first-order term
    out = []
    for i in range(n):
        for src in range(n):
            if A[i, src] <= 0:
                continue
            for dst in range(n):
                if dst == src:
                    continue
                moved = min(delta, A[i, src])
                try:
                    gain = stationary(perturb(A, i, src, dst, moved))[target] - pi[target]
                except HypothesisError:
                    continue
                first = pi[i] * moved * (ZT[dst] - ZT[src])  # (pi^T E Z)[target] for this single move
                out.append(Lever(i, src, dst, float(moved), target, float(gain), float(first),
                                 float(share_to_minutes(gain))))
    out.sort(key=lambda l: l.gain_share, reverse=True)
    return out


def describe_lever(lever, states):
    """One plain-English sentence for a lever (no math words)."""
    row, src, dst, target = (states[k] for k in (lever.row, lever.src, lever.dst, lever.target))
    pts = f"{lever.delta * 100:.0f}"
    if lever.src == lever.row:
        action = f"When you're in {row}, switch to {dst} {pts}% more often instead of staying"
    elif lever.dst == lever.row:
        action = f"When you're in {row}, stay with it instead of drifting to {src} ({pts}% of the time)"
    else:
        action = f"When you're in {row}, go to {dst} instead of {src} ({pts}% of the time)"
    return f"{action} → {lever.minutes_per_day:+.0f} min/day of {target}."
