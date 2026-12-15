"""Tests for the habit-lever ranker (driftoff/levers.py).

Anchors were computed independently with the Phase-2 engine before levers.py existed:
moving 0.05 in row Quick Check from Social Feed to Deep Work gives first-order 0.019647 and exact 0.019970.
"""

import numpy as np
import pytest

from driftoff import estimation as e
from driftoff import levers as lv
from driftoff import markov as m
from driftoff import synthetic as s
from driftoff.config import STATES, WAKING_HOURS

P = s.AFTERNOON_DOOMSCROLLER
DW, QC, SF, DL, RE = range(5)


class TestPerturb:
    def test_moves_mass_within_the_row(self):
        P2 = lv.perturb(P, QC, SF, DW, 0.05)
        assert P2[QC, SF] == pytest.approx(0.25) and P2[QC, DW] == pytest.approx(0.25)
        assert np.array_equal(np.delete(P2, QC, axis=0), np.delete(P, QC, axis=0))
        assert m.is_stochastic(P2)

    def test_does_not_mutate_input(self):
        before = P.copy()
        lv.perturb(P, QC, SF, DW, 0.05)
        assert np.array_equal(P, before)

    def test_delta_is_clipped_to_available_mass(self):
        P2 = lv.perturb(P, DL, DW, RE, 0.5)  # only 0.02 available
        assert P2[DL, DW] == 0.0 and P2[DL, RE] == pytest.approx(0.02)
        assert m.is_stochastic(P2)

    @pytest.mark.parametrize("args", [(QC, SF, SF, 0.05), (QC, 7, DW, 0.05), (QC, SF, DW, -0.1)])
    def test_invalid_arguments_raise(self, args):
        with pytest.raises(ValueError):
            lv.perturb(P, *args)

    def test_apply_changes_composes_and_stays_stochastic(self):
        P2 = lv.apply_changes(P, [(QC, SF, DW, 0.05), (DL, DL, DW, 0.10), (DL, DL, RE, 0.05)])
        assert P2[DL, DL] == pytest.approx(0.70) and P2[DL, DW] == pytest.approx(0.12)
        assert m.is_stochastic(P2)
        assert np.array_equal(lv.apply_changes(P, []), P)

    def test_perturbation_matrix_rows_sum_to_zero(self):
        E = lv.perturbation_matrix(5, QC, SF, DW, 0.05)
        assert E.sum(axis=1) == pytest.approx(np.zeros(5))
        assert np.allclose(P + E, lv.perturb(P, QC, SF, DW, 0.05))


class TestSensitivity:
    def test_first_order_vs_exact_quick_check_lever(self):
        E = lv.perturbation_matrix(5, QC, SF, DW, 0.05)
        first = lv.first_order_change(P, E)
        exact = m.stationary(P + E) - m.stationary(P)
        assert first[DW] == pytest.approx(0.019647, abs=1e-5)
        assert exact[DW] == pytest.approx(0.019970, abs=1e-5)
        assert first.sum() == pytest.approx(0.0, abs=1e-12)  # the mix still sums to 1

    def test_first_order_is_the_derivative(self):
        E = lv.perturbation_matrix(5, DL, DL, DW, 1.0) * 0.1
        h = 1e-6
        finite_diff = (m.stationary(P + h * E) - m.stationary(P)) / h
        assert finite_diff == pytest.approx(lv.first_order_change(P, E), rel=1e-4, abs=1e-8)


class TestRanking:
    def test_top_lever_is_leaving_the_doomscroll_loop_for_deep_work(self):
        ranked = lv.rank_levers(P, target=DW, delta=0.05)
        top = ranked[0]
        assert (top.row, top.src, top.dst) == (DL, DL, DW)
        assert top.gain_share == pytest.approx(0.1093, abs=1e-3)
        assert top.minutes_per_day == pytest.approx(top.gain_share * WAKING_HOURS * 60)
        # The ranker's first-order shortcut is exactly pi^T E Z ...
        E = lv.perturbation_matrix(5, DL, DL, DW, top.delta)
        assert top.first_order == pytest.approx(lv.first_order_change(P, E)[DW], rel=1e-12)
        # ... but the loop holds half of pi, so at delta = 0.05 the linear guess overshoots (0.143 vs 0.109):
        # that is why levers are ranked by the exact recompute.
        assert top.first_order > top.gain_share

    def test_first_order_matches_exact_for_small_moves(self):
        small = next(l for l in lv.rank_levers(P, target=DW, delta=0.001) if (l.row, l.src, l.dst) == (DL, DL, DW))
        assert small.first_order == pytest.approx(small.gain_share, rel=0.01)

    def test_ranking_is_sorted_and_skips_impossible_moves(self):
        ranked = lv.rank_levers(P, target=DW)
        gains = [l.gain_share for l in ranked]
        assert gains == sorted(gains, reverse=True)
        assert all(l.src != l.dst and P[l.row, l.src] > 0 for l in ranked)
        assert not any(l.row == DL and l.src == RE for l in ranked)  # P[DL, Rest] = 0: nothing to move

    def test_beats_the_quick_check_friction_lever(self):
        ranked = lv.rank_levers(P, target=DW)
        qc = next(l for l in ranked if (l.row, l.src, l.dst) == (QC, SF, DW))
        assert ranked[0].gain_share > 5 * qc.gain_share

    def test_planted_lever_is_found_from_simulated_data(self):
        # The engine only sees a 50k-slot simulated log, never the true P.
        P_hat = e.estimate_P(s.simulate(P, 50_000, rng=5), 5)
        top = lv.rank_levers(P_hat, target=DW)[0]
        assert (top.row, top.src, top.dst) == (DL, DL, DW)

    def test_target_other_than_deep_work(self):
        top = lv.rank_levers(P, target=RE)[0]
        assert top.dst == RE and top.gain_share > 0


class TestDescribe:
    def test_staying_lever_sentence(self):
        top = lv.rank_levers(P, target=DW)[0]
        text = lv.describe_lever(top, STATES)
        assert "Doomscroll Loop" in text and "Deep Work" in text and "min/day" in text
        assert "stay" in text.lower()

    def test_switching_lever_sentence(self):
        lever = next(l for l in lv.rank_levers(P, target=DW) if (l.row, l.src, l.dst) == (QC, SF, DW))
        text = lv.describe_lever(lever, STATES)
        assert "Quick Check" in text and "Social Feed" in text and "Deep Work" in text

    def test_no_jargon(self):
        for lever in lv.rank_levers(P, target=DW)[:10]:
            text = lv.describe_lever(lever, STATES).lower()
            assert not any(w in text for w in ("eigen", "stationary", "spectral", "matrix", "perturb"))
