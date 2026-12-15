"""Tests for the archetype matrices and the timeline simulator (driftoff/synthetic.py)."""

import numpy as np
import pytest

from driftoff import markov as m
from driftoff import synthetic as s
from driftoff.config import STATES
from pf_demo import P_DOOMSCROLLER

DEEP, DOOM = STATES.index("Deep Work"), STATES.index("Doomscroll Loop")


class TestArchetypes:
    def test_three_named_archetypes(self):
        assert set(s.ARCHETYPES) == {"High-Focus Builder", "Afternoon Doomscroller", "Late-Night Rabbit Hole"}

    @pytest.mark.parametrize("name", list(s.ARCHETYPES))
    def test_each_archetype_is_a_valid_primitive_chain(self, name):
        P = s.ARCHETYPES[name]
        assert P.shape == (len(STATES), len(STATES))
        assert m.check_hypotheses(P) == {"stochastic": True, "irreducible": True, "primitive": True}

    def test_doomscroller_is_the_phase_1_matrix(self):
        assert np.array_equal(s.AFTERNOON_DOOMSCROLLER, P_DOOMSCROLLER)

    def test_archetypes_tell_different_stories(self):
        assert m.stationary(s.HIGH_FOCUS_BUILDER)[DEEP] > 0.5
        assert m.stationary(s.AFTERNOON_DOOMSCROLLER)[DOOM] > 0.4
        assert m.stationary(s.LATE_NIGHT_RABBIT_HOLE)[DOOM] > 0.4
        # the rabbit hole is the stickiest loop of the three
        dwell = {k: m.expected_dwell(P)[DOOM] for k, P in s.ARCHETYPES.items()}
        assert max(dwell, key=dwell.get) == "Late-Night Rabbit Hole"


class TestSimulate:
    def test_reproducible_with_seed(self):
        a = s.simulate(P_DOOMSCROLLER, 1000, rng=7)
        b = s.simulate(P_DOOMSCROLLER, 1000, rng=np.random.default_rng(7))
        assert np.array_equal(a, b)

    def test_shape_dtype_and_start(self):
        path = s.simulate(P_DOOMSCROLLER, 50, start=3, rng=0)
        assert path.shape == (50,) and np.issubdtype(path.dtype, np.integer)
        assert path[0] == 3
        assert path.min() >= 0 and path.max() < len(STATES)

    def test_only_allowed_transitions_occur(self):
        P = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.5]])
        path = s.simulate(P, 2000, rng=1)
        for a, b in zip(path[:-1], path[1:]):
            assert P[a, b] > 0

    def test_long_run_frequencies_match_pi(self):
        # Ergodic theorem: the fraction of time in each state tends to pi (PF vector).
        P = s.AFTERNOON_DOOMSCROLLER
        path = s.simulate(P, 200_000, rng=2)
        freq = np.bincount(path, minlength=len(P)) / len(path)
        assert np.abs(freq - m.stationary(P)).max() < 0.02

    def test_invalid_matrix_raises(self):
        with pytest.raises(m.HypothesisError):
            s.simulate([[0.5, 0.4], [0.5, 0.5]], 10)

    def test_bad_start_raises(self):
        with pytest.raises(ValueError):
            s.simulate(P_DOOMSCROLLER, 10, start=9)
