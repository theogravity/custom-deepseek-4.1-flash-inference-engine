import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stream_phases import summarize


class StreamPhasesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)

    def write_observation(self, events, start, end, span, level=1):
        record = {
            "ok": True, "begin_ns": 1, "done_ns": 100,
            "output_ns": [time for time, kind in events if kind in ("content", "reasoning_content")],
            "events": [{"ns": time, "kind": kind} for time, kind in events],
        }
        window = {
            "start_ns": start, "end_ns": end, "longest_interval_ns": span,
            "longest_ns": span[1] - span[0] if span else None,
        }
        key = "through_last_cold_done" if level else "sentinel_after_trigger"
        wave = {"status": "passed", "level": level, "index": 11, "timing": {key: window}}
        (self.path / "sentinel.json").write_text(json.dumps(record))
        (self.path / "wave.json").write_text(json.dumps(wave))

    def test_arrival_boundaries_and_channel_transition(self):
        self.write_observation([(5, "reasoning_content"), (30, "reasoning_content"), (31, "empty_content"),
                                (32, "content"), (70, "content")], 30, 32, [30, 32])
        result = summarize(self.path)
        self.assertEqual(result["longest_gap_channels"], ["reasoning_content", "content"])
        self.assertEqual(result["channels"]["content"],
                         {"nonempty_deltas": 2, "first_from_request_ns": 31, "max_adjacent_gap_ns": 38})
        self.assertEqual(result["first_visible_minus_last_cold_done_ns"], 0)

    def test_visible_gap_includes_interleaved_reasoning(self):
        self.write_observation([(2, "content"), (10, "reasoning_content"), (80, "content")],
                               3, 80, [10, 80])
        result = summarize(self.path)
        self.assertEqual(result["channels"]["content"]["max_adjacent_gap_ns"], 78)
        self.assertEqual(result["longest_gap_ns"], 70)
        self.assertEqual(result["longest_gap_channels"], ["reasoning_content", "content"])

    def test_reasoning_only_and_incomplete_coverage(self):
        self.write_observation([(5, "reasoning_content"), (10, "reasoning_content")], 6, 20, [5, 10])
        result = summarize(self.path)
        self.assertFalse(result["fully_observed"])
        self.assertIsNone(result["channels"]["content"]["max_adjacent_gap_ns"])
        self.assertIsNone(result["first_visible_minus_last_cold_done_ns"])

    def test_single_visible_event_and_no_peers(self):
        self.write_observation([(5, "content")], 5, 5, None, level=0)
        result = summarize(self.path)
        self.assertEqual(result["gap_window"], "sentinel_after_trigger")
        self.assertIsNone(result["longest_gap_channels"])
        self.assertIsNone(result["first_visible_minus_last_cold_done_ns"])

    def test_inconsistent_timeline_and_wrong_original_gap(self):
        self.write_observation([(5, "content"), (10, "content")], 5, 10, [4, 10])
        with self.assertRaisesRegex(ValueError, "audited gap"):
            summarize(self.path)
        path = self.path / "sentinel.json"
        record = json.loads(path.read_bytes())
        record["output_ns"] = [7, 9]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "audited output timeline"):
            summarize(self.path)


if __name__ == "__main__":
    unittest.main()
