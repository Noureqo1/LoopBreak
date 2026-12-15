"""Tests for estimating P from logged paths (driftoff/estimation.py). Expected counts are worked out by hand."""

import numpy as np
import pytest

from driftoff import estimation as e
from driftoff import markov as m
from driftoff import synthetic as s
from driftoff.config import MIN_TRANSITIONS_PER_ROW, SLOTS_PER_DAY


class TestCounts:
    def test_hand_counted_pairs(self):
        # pairs: 0->0, 0->1, 1->0
        assert np.array_equal(e.count_transitions([0, 0, 1, 0], 2), [[1, 1], [1, 0]])

    def test_segments_do_not_create_cross_pairs(self):
        # [0,1] and [1,0]: pairs 0->1 and 1->0 only; the 1 | 1 across the gap is NOT a transition
        C = e.count_transitions([np.array([0, 1]), np.array([1, 0])], 2)
        assert np.array_equal(C, [[0, 1], [1, 0]])

    def test_short_segments_are_ignored(self):
        assert e.count_transitions([[0], [], [1, 1]], 2).sum() == 1

    def test_out_of_range_state_raises(self):
        with pytest.raises(ValueError):
            e.count_transitions([0, 2], 2)


class TestEstimate:
    def test_no_smoothing_is_row_normalised_counts(self):
        assert e.estimate_P([0, 0, 1, 0], 2, alpha=0) == pytest.approx(np.array([[0.5, 0.5], [1.0, 0.0]]))

    def test_laplace_smoothing(self):
        # row 0: (1+1, 1+1)/(2+2);  row 1: (1+1, 0+1)/(1+2)
        assert e.estimate_P([0, 0, 1, 0], 2, alpha=1) == pytest.approx(np.array([[0.5, 0.5], [2 / 3, 1 / 3]]))

    def test_smoothing_makes_an_unseen_state_primitive(self):
        P = e.estimate_P([0, 1, 0, 1, 0], 3, alpha=0.5)  # state 2 never observed
        assert m.is_stochastic(P) and m.is_primitive(P)
        assert P[2] == pytest.approx([1 / 3] * 3)

    def test_unseen_state_without_smoothing_raises(self):
        with pytest.raises(m.HypothesisError, match="never"):
            e.estimate_P([0, 1, 0], 3, alpha=0)

    def test_negative_alpha_raises(self):
        with pytest.raises(ValueError):
            e.estimate_P([0, 1], 2, alpha=-1)

    @pytest.mark.parametrize("name", list(s.ARCHETYPES))
    def test_estimator_recovers_the_archetype(self, name):
        P = s.ARCHETYPES[name]
        path = s.simulate(P, 200_000, rng=11)
        P_hat = e.estimate_P(path, len(P))
        assert np.abs(P_hat - P).max() < 0.02
        assert np.abs(m.stationary(P_hat) - m.stationary(P)).sum() < 0.02
        assert m.second_eigenvalue(P_hat) == pytest.approx(m.second_eigenvalue(P), abs=0.02)


class TestHealth:
    def test_health_flags_unseen_and_thin_rows(self):
        C = e.count_transitions([0, 1] * 100, 3)  # state 2 never seen; rows 0, 1 have ~100 each
        h = e.data_health(C, alpha=0.5)
        assert h["transitions"] == 199
        assert h["unseen_states"] == [2]
        assert h["thin_states"] == [2]
        assert h["row_counts"] == [100, 99, 0]
        assert h["days"] == pytest.approx(199 / SLOTS_PER_DAY)
        assert h["alpha"] == 0.5
        assert h["primitive"] is True  # smoothed estimate
        assert h["enough_data"] is False

    def test_plenty_of_data_is_healthy(self):
        path = s.simulate(s.HIGH_FOCUS_BUILDER, 50_000, rng=3)
        h = e.data_health(e.count_transitions(path, 5), alpha=0.5)
        assert h["unseen_states"] == [] and h["thin_states"] == []
        assert min(h["row_counts"]) >= MIN_TRANSITIONS_PER_ROW
        assert h["enough_data"] is True

    def test_without_smoothing_a_reducible_estimate_is_reported(self):
        C = e.count_transitions([0, 0, 0, 1, 1, 1], 2)  # never goes 1 -> 0
        h = e.data_health(C, alpha=0)
        assert h["irreducible"] is False and h["primitive"] is False
