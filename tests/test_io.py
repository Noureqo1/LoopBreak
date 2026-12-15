"""Tests for the logger / importer (driftoff/io.py): raw timestamped logs -> clean integer slot paths."""

import io as _io
import json

import numpy as np
import pandas as pd
import pytest

from driftoff import io as dio
from driftoff import markov as m
from driftoff import synthetic as s
from driftoff.config import MAX_GAP_HOURS, SLOTS_PER_DAY, STATES
from driftoff.estimation import count_transitions, estimate_P

DW, QC, SF, DL, RE = range(5)


def csv_buf(text):
    return _io.StringIO(text.strip() + "\n")


class TestReadLog:
    def test_reads_clean_csv(self):
        df, issues = dio.read_log(csv_buf("timestamp,state\n2026-01-05 09:00,Deep Work\n2026-01-05 09:12,Rest"))
        assert list(df.columns) == ["timestamp", "state"]
        assert list(df.state) == ["Deep Work", "Rest"]
        assert pd.api.types.is_datetime64_any_dtype(df.timestamp)
        assert issues == []

    def test_state_names_are_matched_case_insensitively(self):
        df, issues = dio.read_log(csv_buf("timestamp,state\n2026-01-05 09:00,  deep work \n"))
        assert list(df.state) == ["Deep Work"] and issues == []

    def test_unknown_state_is_dropped_and_reported(self):
        df, issues = dio.read_log(csv_buf(
            "timestamp,state\n2026-01-05 09:00,Deep Work\n2026-01-05 09:05,Gaming\n2026-01-05 09:10,Rest"))
        assert list(df.state) == ["Deep Work", "Rest"]
        assert len(issues) == 1 and "Gaming" in issues[0]

    def test_bad_timestamp_is_dropped_and_reported(self):
        df, issues = dio.read_log(csv_buf("timestamp,state\nyesterday-ish,Rest\n2026-01-05 09:10,Rest"))
        assert len(df) == 1 and any("time" in i for i in issues)

    def test_out_of_order_rows_are_sorted_and_reported(self):
        df, issues = dio.read_log(csv_buf("timestamp,state\n2026-01-05 09:10,Rest\n2026-01-05 09:00,Deep Work"))
        assert list(df.state) == ["Deep Work", "Rest"]
        assert any("order" in i for i in issues)

    def test_duplicate_timestamps_keep_the_last(self):
        df, issues = dio.read_log(csv_buf("timestamp,state\n2026-01-05 09:00,Rest\n2026-01-05 09:00,Deep Work"))
        assert list(df.state) == ["Deep Work"]
        assert any("same time" in i for i in issues)

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match="timestamp"):
            dio.read_log(csv_buf("time,activity\n2026-01-05 09:00,Rest"))

    def test_json_matches_csv(self, tmp_path):
        rows = [{"timestamp": "2026-01-05 09:00", "state": "Deep Work"},
                {"timestamp": "2026-01-05 09:12", "state": "Quick Check"}]
        (tmp_path / "log.json").write_text(json.dumps(rows))
        (tmp_path / "log.csv").write_text("timestamp,state\n2026-01-05 09:00,Deep Work\n2026-01-05 09:12,Quick Check\n")
        a, _ = dio.read_log(tmp_path / "log.json")
        b, _ = dio.read_log(tmp_path / "log.csv")
        pd.testing.assert_frame_equal(a, b)


class TestToSlots:
    def frame(self, rows):
        df, _ = dio.read_log(csv_buf("timestamp,state\n" + "\n".join(f"{t},{st}" for t, st in rows)))
        return df

    def test_forward_fill_into_fixed_slots(self):
        df = self.frame([("2026-01-05 09:00", "Deep Work"), ("2026-01-05 09:12", "Quick Check"),
                         ("2026-01-05 09:20", "Social Feed")])
        segs = dio.to_slots(df, slot_minutes=5)
        assert len(segs) == 1
        assert segs[0].tolist() == [DW, DW, QC, QC, SF]

    def test_same_slot_last_event_wins(self):
        df = self.frame([("2026-01-05 09:00", "Deep Work"), ("2026-01-05 09:02", "Rest")])
        assert dio.to_slots(df, slot_minutes=5)[0].tolist() == [RE]

    def test_long_gap_splits_the_path(self):
        late = pd.Timestamp("2026-01-05 09:10") + pd.Timedelta(hours=MAX_GAP_HOURS, minutes=5)
        df = self.frame([("2026-01-05 09:00", "Deep Work"), ("2026-01-05 09:10", "Rest"),
                         (late.strftime("%Y-%m-%d %H:%M"), "Social Feed"),
                         ((late + pd.Timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M"), "Deep Work")])
        segs = dio.to_slots(df, slot_minutes=5)
        assert [x.tolist() for x in segs] == [[DW, DW, RE], [SF, DW]]
        C = count_transitions(segs, 5)
        assert C[RE, SF] == 0  # no transition across the sleep gap

    def test_gap_below_threshold_is_filled(self):
        df = self.frame([("2026-01-05 09:00", "Deep Work"), ("2026-01-05 10:00", "Rest")])
        assert dio.to_slots(df, slot_minutes=5)[0].tolist() == [DW] * 12 + [RE]

    def test_empty_log_gives_no_segments(self):
        assert dio.to_slots(pd.DataFrame({"timestamp": pd.to_datetime([]), "state": []})) == []

    def test_load_paths(self):
        segs, issues = dio.load_paths(csv_buf("timestamp,state\n2026-01-05 09:00,Deep Work\n2026-01-05 09:05,Rest\n"
                                              "2026-01-05 09:07,Bogus"))
        assert [x.tolist() for x in segs] == [[DW, RE]] and len(issues) == 1


class TestCheckin:
    def test_append_creates_header_then_appends(self, tmp_path):
        log = tmp_path / "sub" / "my_log.csv"
        dio.append_checkin(log, "deep work", when=pd.Timestamp("2026-01-05 09:00"))
        dio.append_checkin(log, "Rest", when=pd.Timestamp("2026-01-05 09:30"))
        lines = log.read_text().splitlines()
        assert lines == ["timestamp,state", "2026-01-05 09:00:00,Deep Work", "2026-01-05 09:30:00,Rest"]
        df, issues = dio.read_log(log)
        assert list(df.state) == ["Deep Work", "Rest"] and issues == []

    def test_unknown_state_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="Gaming"):
            dio.append_checkin(tmp_path / "log.csv", "Gaming")
        assert not (tmp_path / "log.csv").exists()


class TestPresets:
    def test_events_round_trip_to_the_same_path(self):
        path = s.simulate(s.AFTERNOON_DOOMSCROLLER, 300, rng=4)
        ev = dio.events_from_path(path, pd.Timestamp("2026-01-05 07:00"))
        assert len(ev) < len(path)  # only changes are stored
        segs = dio.to_slots(ev)
        assert len(segs) == 1 and np.array_equal(segs[0], path)

    def test_preset_has_one_segment_per_day(self):
        df = dio.make_preset(s.HIGH_FOCUS_BUILDER, n_days=3, seed=1)
        segs = dio.to_slots(df)
        assert len(segs) == 3 and all(len(x) == SLOTS_PER_DAY for x in segs)
        assert set(df.state) <= set(STATES)

    def test_preset_round_trip_recovers_the_archetype(self, tmp_path):
        P = s.AFTERNOON_DOOMSCROLLER
        dio.write_log(dio.make_preset(P, n_days=200, seed=2), tmp_path / "p.csv")
        segs, issues = dio.load_paths(tmp_path / "p.csv")
        assert issues == []
        P_hat = estimate_P(segs, 5)
        assert np.abs(m.stationary(P_hat) - m.stationary(P)).sum() < 0.05
