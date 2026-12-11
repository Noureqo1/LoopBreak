"""Guard tests for scripts/pf_demo.py (the real engine tests arrive with Phase 2)."""

import numpy as np
import pytest

import pf_demo as d
from driftoff import config


def test_config():
    assert len(config.STATES) == 5
    assert config.SLOTS_PER_DAY == 192


def test_doomscroller_is_valid_primitive_chain():
    P = d.P_DOOMSCROLLER
    assert d.check_stochastic(P)
    assert d.check_irreducible(P)
    assert d.check_primitive(P)
    mods = d.eigen_moduli(P)
    assert np.isclose(mods[0], 1.0) and mods[1] < 1.0


def test_three_pi_methods_agree():
    P = d.P_DOOMSCROLLER
    a, b, c = d.pi_left_eigenvector(P), d.pi_linear_solve(P), d.pi_power_iteration(P)
    assert np.abs(a - b).max() < 1e-10
    assert np.abs(a - c).max() < 1e-10
    assert (a > 0).all()
    assert a.sum() == pytest.approx(1.0)
    assert np.allclose(a @ P, a)


def test_hand_solved_two_state_chain():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert d.pi_left_eigenvector(P) == pytest.approx([5 / 6, 1 / 6])
    assert d.eigen_moduli(P)[1] == pytest.approx(0.4)


def test_counterexamples_fail_hypotheses():
    assert d.check_irreducible(d.P_PERIODIC) and not d.check_primitive(d.P_PERIODIC)
    assert not d.check_irreducible(d.P_REDUCIBLE)
    assert not d.check_primitive(d.P_REDUCIBLE)
    assert d.pi_left_eigenvector(d.P_REDUCIBLE) == pytest.approx([1.0, 0.0])


def test_convergence_ratio_matches_second_eigenvalue():
    P = d.P_DOOMSCROLLER
    pi = d.pi_left_eigenvector(P)
    errs = d.convergence_errors(P, pi, start=3, k_max=60)
    ok = errs > 1e-12
    ratio = errs[ok][-1] / errs[ok][-2]
    assert ratio == pytest.approx(d.eigen_moduli(P)[1], abs=0.01)
