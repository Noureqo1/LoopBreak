"""Tests for the Markov & Perron-Frobenius engine (driftoff/markov.py).

Every expected number below is solved by hand (2-state chains) or cross-checked by an independent method
(linear solve, absorbing-chain solve) — never copied from the engine's own output.
"""

import numpy as np
import pytest

from driftoff import markov as m
from driftoff.config import SLOT_MINUTES, WAKING_HOURS
from pf_demo import P_DOOMSCROLLER

P_TWO = np.array([[0.9, 0.1], [0.5, 0.5]])  # pi = [5/6, 1/6], lambda_2 = trace - 1 = 0.4
P_FAIR = np.array([[0.5, 0.5], [0.5, 0.5]])  # pi = [1/2, 1/2], lambda_2 = 0
P_PERIODIC = np.array([[0.0, 1.0], [1.0, 0.0]])  # irreducible, period 2
P_REDUCIBLE = np.array([[1.0, 0.0], [0.5, 0.5]])  # state 0 absorbing


# --------------------------------------------------------------------------- independent reference methods
def pi_by_linear_solve(P):
    """Second method for pi: solve pi (P - I) = 0 with sum(pi) = 1 (least squares on the stacked system)."""
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def first_passage_by_absorption(P, j):
    """E[steps to first hit j] from every i != j: solve (I - Q) t = 1, Q = P without row/col j."""
    keep = [k for k in range(len(P)) if k != j]
    Q = P[np.ix_(keep, keep)]
    t = np.linalg.solve(np.eye(len(keep)) - Q, np.ones(len(keep)))
    return dict(zip(keep, t))


def random_stochastic(n, rng):
    return rng.dirichlet(np.ones(n), size=n)  # strictly positive rows summing to 1 -> primitive


# --------------------------------------------------------------------------- validation / hypotheses
class TestValidation:
    def test_valid_matrix_is_returned_as_float(self):
        out = m.validate_stochastic([[1, 0], [0, 1]])
        assert out.dtype == float and out.shape == (2, 2)
        assert m.is_stochastic(P_TWO)

    @pytest.mark.parametrize("bad, reason", [
        ([[1.2, -0.2], [0.5, 0.5]], "negative"),
        ([[0.5, 0.4], [0.5, 0.5]], "sum"),
        ([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]], "square"),
        ([[np.nan, 1.0], [0.5, 0.5]], "finite"),
        ([0.5, 0.5], "square"),
    ])
    def test_invalid_matrices_raise(self, bad, reason):
        with pytest.raises(m.HypothesisError, match=reason):
            m.validate_stochastic(bad)
        assert not m.is_stochastic(bad)

    def test_hypothesis_error_is_a_value_error(self):
        assert issubclass(m.HypothesisError, ValueError)


class TestHypotheses:
    def test_positive_chains_are_primitive(self):
        for P in (P_TWO, P_FAIR, P_DOOMSCROLLER):
            assert m.is_irreducible(P) and m.is_primitive(P)

    def test_periodic_is_irreducible_but_not_primitive(self):
        assert m.is_irreducible(P_PERIODIC)
        assert not m.is_primitive(P_PERIODIC)

    def test_reducible_is_neither(self):
        assert not m.is_irreducible(P_REDUCIBLE)
        assert not m.is_primitive(P_REDUCIBLE)

    def test_primitive_with_zeros_needs_a_power(self):
        # 3-cycle plus one self-loop: irreducible, aperiodic, but P itself has zeros.
        P = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        assert m.is_primitive(P)

    def test_tiny_probabilities_do_not_underflow(self):
        # Numerically P^k could underflow to 0; the boolean pattern test must not.
        eps = 1e-200
        P = np.array([[1 - eps, eps], [eps, 1 - eps]])
        assert m.is_primitive(P)

    def test_check_hypotheses_summary(self):
        assert m.check_hypotheses(P_DOOMSCROLLER) == {"stochastic": True, "irreducible": True, "primitive": True}
        assert m.check_hypotheses(P_PERIODIC) == {"stochastic": True, "irreducible": True, "primitive": False}
        assert m.check_hypotheses([[0.5, 0.4], [0.5, 0.5]]) == {
            "stochastic": False, "irreducible": False, "primitive": False}


# --------------------------------------------------------------------------- stationary distribution
class TestStationary:
    def test_hand_solved_two_state(self):
        assert m.stationary(P_TWO) == pytest.approx([5 / 6, 1 / 6])
        assert m.stationary(P_FAIR) == pytest.approx([0.5, 0.5])

    def test_periodic_still_has_unique_pi(self):
        # PF needs only irreducibility for pi; aperiodicity is for convergence.
        assert m.stationary(P_PERIODIC) == pytest.approx([0.5, 0.5])

    def test_reducible_raises_unless_check_disabled(self):
        with pytest.raises(m.HypothesisError, match="irreducible"):
            m.stationary(P_REDUCIBLE)
        assert m.stationary(P_REDUCIBLE, check=False) == pytest.approx([1.0, 0.0])

    def test_invalid_matrix_raises(self):
        with pytest.raises(m.HypothesisError):
            m.stationary([[0.5, 0.4], [0.5, 0.5]])

    def test_doomscroller_matches_phase_1(self):
        pi = m.stationary(P_DOOMSCROLLER)
        assert pi == pytest.approx([0.223, 0.080, 0.143, 0.517, 0.037], abs=1e-3)

    @pytest.mark.parametrize("seed", range(20))
    def test_random_chains_cross_checked_by_linear_solve(self, seed):
        rng = np.random.default_rng(seed)
        P = random_stochastic(rng.integers(3, 8), rng)
        pi = m.stationary(P)
        assert (pi > 0).all()
        assert pi.sum() == pytest.approx(1.0)
        assert np.allclose(pi @ P, pi)
        assert np.abs(pi - pi_by_linear_solve(P)).max() < 1e-10


# --------------------------------------------------------------------------- spectrum
class TestSpectrum:
    def test_two_state(self):
        assert m.eigenvalue_moduli(P_TWO) == pytest.approx([1.0, 0.4])
        assert m.second_eigenvalue(P_TWO) == pytest.approx(0.4)
        assert m.spectral_gap(P_TWO) == pytest.approx(0.6)
        assert m.relaxation_time(P_TWO) == pytest.approx(1 / 0.6)

    def test_fair_coin_mixes_in_one_step(self):
        assert m.second_eigenvalue(P_FAIR) == pytest.approx(0.0, abs=1e-12)
        assert m.relaxation_time(P_FAIR) == pytest.approx(1.0)

    def test_periodic_has_zero_gap(self):
        assert m.second_eigenvalue(P_PERIODIC) == pytest.approx(1.0)
        assert m.spectral_gap(P_PERIODIC) == pytest.approx(0.0, abs=1e-12)
        assert m.relaxation_time(P_PERIODIC) == np.inf

    def test_doomscroller_matches_phase_1(self):
        assert m.second_eigenvalue(P_DOOMSCROLLER) == pytest.approx(0.834, abs=1e-3)

    def test_gap_predicts_convergence_rate(self):
        P = P_DOOMSCROLLER
        pi = m.stationary(P)
        mu = np.eye(len(P))[3]
        errs = []
        for _ in range(60):
            errs.append(np.abs(mu - pi).sum())
            mu = mu @ P
        assert errs[-1] / errs[-2] == pytest.approx(m.second_eigenvalue(P), abs=0.01)


# --------------------------------------------------------------------------- dwell, Z, first passage, return
class TestTimes:
    def test_expected_dwell(self):
        assert m.expected_dwell(P_TWO) == pytest.approx([10.0, 2.0])
        dwell = m.expected_dwell(P_REDUCIBLE)
        assert dwell[0] == np.inf and dwell[1] == pytest.approx(2.0)

    def test_fundamental_matrix_identities(self):
        P = P_DOOMSCROLLER
        pi = m.stationary(P)
        Z = m.fundamental_matrix(P)
        assert np.allclose(pi @ Z, pi)
        assert np.allclose(Z @ np.ones(len(P)), np.ones(len(P)))
        assert np.allclose(Z, m.fundamental_matrix(P, pi))

    def test_first_passage_two_state(self):
        M = m.mean_first_passage(P_TWO)
        assert M[0, 1] == pytest.approx(10.0)  # leave state 0 w.p. 0.1 each step
        assert M[1, 0] == pytest.approx(2.0)  # leave state 1 w.p. 0.5 each step
        assert np.diag(M) == pytest.approx([0.0, 0.0], abs=1e-12)

    @pytest.mark.parametrize("seed", range(5))
    def test_first_passage_matches_absorbing_chain_solve(self, seed):
        rng = np.random.default_rng(100 + seed)
        P = random_stochastic(5, rng)
        M = m.mean_first_passage(P)
        for j in range(len(P)):
            for i, t in first_passage_by_absorption(P, j).items():
                assert M[i, j] == pytest.approx(t, rel=1e-9)

    def test_doomscroller_first_passage_matches_absorbing_solve(self):
        M = m.mean_first_passage(P_DOOMSCROLLER)
        for i, t in first_passage_by_absorption(P_DOOMSCROLLER, 0).items():
            assert M[i, 0] == pytest.approx(t, rel=1e-9)

    def test_mean_return_time_is_kac(self):
        assert m.mean_return_time(P_TWO) == pytest.approx([1.2, 6.0])
        pi = m.stationary(P_DOOMSCROLLER)
        assert m.mean_return_time(P_DOOMSCROLLER) * pi == pytest.approx(np.ones(5))


# --------------------------------------------------------------------------- user units
class TestUnits:
    def test_hours_per_day_sums_to_waking_hours(self):
        pi = m.stationary(P_DOOMSCROLLER)
        hours = m.hours_per_day(pi)
        assert hours.sum() == pytest.approx(WAKING_HOURS)
        assert m.hours_per_day([0.5, 0.5], waking_hours=10) == pytest.approx([5.0, 5.0])

    def test_slots_to_minutes(self):
        assert m.slots_to_minutes(6) == pytest.approx(6 * SLOT_MINUTES)
        assert m.slots_to_minutes(np.array([1.0, 2.0])) == pytest.approx([SLOT_MINUTES, 2 * SLOT_MINUTES])


@pytest.mark.parametrize("module", ["markov", "estimation", "synthetic", "levers"])
def test_engine_has_no_ui_or_io_imports(module):
    import ast
    import importlib
    import inspect

    tree = ast.parse(inspect.getsource(importlib.import_module(f"driftoff.{module}")))
    imported = {
        (n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
        for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert imported <= {"numpy", "networkx", "driftoff", "dataclasses", "__future__"}, imported
