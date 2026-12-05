"""Verify that the steady decode estimate only counts the same resident cohort."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import long_decode


class ResidentDecodeTests(unittest.TestCase):
    def measure(self, records):
        clients = {object(), object()}
        polls = [(set(), clients) for _ in records] + [(clients, set())]
        times = [t + offset for t, _, _ in records for offset in (0, 0.002)]
        states = [dict(requests_started=2, active=2, decoding=2, logical_active=2,
                       prefilling=0, swapped=0, processed_tokens=count) | extra
                  for _, count, extra in records]
        with (patch.object(long_decode, "wait", side_effect=polls),
              patch.object(long_decode, "query", side_effect=states),
              patch.object(long_decode, "monotonic", side_effect=times)):
            return long_decode.sample_resident_decode(clients, "", "", 2, 0)

    def test_uses_longest_continuous_interval_and_excludes_prefill(self):
        r = self.measure([(0, 1000, {}), (0.2, 1070, {}), (0.4, 5000, {"prefilling": 1}),
                          (0.6, 6000, {}), (1.2, 6100, {}), (1.8, 6240, {}),
                          (2.0, 6800, {"swapped": 1}), (2.2, 7000, {}), (3.25, 7030, {})])
        self.assertEqual((r["committed_tokens"], r["samples"]), (240, 3))
        self.assertAlmostEqual(r["tok_s"], 200)
        self.assertAlmostEqual(r["max_metrics_rtt_ms"], 2)

    def test_one_second_with_the_same_cohort_is_required(self):
        records = [(0, 500, {}), (0.8, 560, {}), (1.5, 700, {"requests_started": 3})]
        self.assertIsNone(self.measure(records))
        with self.assertRaisesRegex(RuntimeError, "moved backwards"):
            self.measure([(0, 500, {}), (1.5, 499, {})])


ENGINE = 'engine="0",model_name="DeepSeek V4.1 Flash"'


def prom(running=0, waiting=0, length=0, abort=0, preempt=0, local=0, cached=0, external=0,
         drafts=0, draft_tokens=0, accepted=0):
    """Canned vLLM 0.23-style /metrics text (two engines for the running gauge)."""
    return f"""# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{{ENGINE}}} {running}
vllm:num_requests_running{{engine="1",model_name="DeepSeek V4.1 Flash"}} 0.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{{ENGINE}}} {waiting}
# TYPE vllm:num_preemptions counter
vllm:num_preemptions_total{{{ENGINE}}} {preempt}
vllm:num_preemptions_created{{{ENGINE}}} 1.7e+09
# TYPE vllm:request_success counter
vllm:request_success_total{{{ENGINE},finished_reason="stop"}} 3.0
vllm:request_success_total{{{ENGINE},finished_reason="length"}} {length}
vllm:request_success_total{{{ENGINE},finished_reason="abort"}} {abort}
# TYPE vllm:prompt_tokens_by_source counter
vllm:prompt_tokens_by_source_total{{{ENGINE},source="local_compute"}} {local}
vllm:prompt_tokens_by_source_total{{{ENGINE},source="local_cache_hit"}} {cached}
vllm:prompt_tokens_by_source_total{{{ENGINE},source="external_kv_transfer"}} {external}
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{{{ENGINE}}} {local + cached + external}
# TYPE vllm:spec_decode_num_drafts counter
vllm:spec_decode_num_drafts_total{{{ENGINE}}} {drafts}
vllm:spec_decode_num_draft_tokens_total{{{ENGINE}}} {draft_tokens}
vllm:spec_decode_num_accepted_tokens_total{{{ENGINE}}} {accepted}
# TYPE vllm:request_prompt_tokens histogram
vllm:request_prompt_tokens_bucket{{{ENGINE},le="+Inf"}} 9.0
vllm:request_prompt_tokens_sum{{{ENGINE}}} 1234.0
vllm:request_prompt_tokens_count{{{ENGINE}}} 9.0
vllm:request_prompt_tokens_created{{{ENGINE}}} 1.7e+09
vllm:prompt_tokens_cached_total{{{ENGINE}}} {cached}
vllm:kv_cache_usage_perc{{{ENGINE}}} 0.5
"""


class PrometheusTests(unittest.TestCase):
    def test_labels_kinds_and_skipped_series(self):
        series = long_decode.parse_prom(prom(running=2, length=7, cached=640, local=10))
        names = {name for name, _ in series}
        self.assertNotIn("vllm:kv_cache_usage_perc", names)
        self.assertFalse([n for n in names if n.endswith(("_bucket", "_sum", "_count", "_created"))])
        self.assertNotIn("vllm:request_prompt_tokens", names)
        by_reason = {dict(ls)["finished_reason"]: v for (n, ls), v in series.items()
                     if n == "vllm:request_success_total"}
        self.assertEqual(by_reason, {"stop": ("counter", 3.0), "length": ("counter", 7.0),
                                     "abort": ("counter", 0.0)})
        self.assertEqual(series[("vllm:num_requests_running",
                                 (("engine", "0"), ("model_name", "DeepSeek V4.1 Flash")))], ("gauge", 2.0))
        self.assertEqual(long_decode.metric_sum(series, "vllm:num_requests_running"), 2)
        self.assertEqual(long_decode.metric_sum(series, "vllm:prompt_tokens_by_source_total",
                                                source="local_cache_hit"), 640)
        # Undeclared names: *_total is a counter, anything else a gauge.
        self.assertEqual(series[("vllm:prompt_tokens_cached_total",
                                 (("engine", "0"), ("model_name", "DeepSeek V4.1 Flash")))][0], "counter")
        undeclared = long_decode.parse_prom("vllm:num_requests_waiting 4\nvllm:prefix_cache_hits_total 5 1700\n")
        self.assertEqual(undeclared, {("vllm:num_requests_waiting", ()): ("gauge", 4.0),
                                      ("vllm:prefix_cache_hits_total", ()): ("counter", 5.0)})

    def test_delta_needs_both_scrapes_and_skips_gauges(self):
        before = long_decode.parse_prom(prom(running=0, length=1))
        after = long_decode.parse_prom(prom(running=3, length=4))
        self.assertIsNone(long_decode.counter_delta({}, after))
        delta = long_decode.counter_delta(before, after)
        self.assertEqual(long_decode.finished(delta), {"stop": 0, "length": 3, "abort": 0})
        self.assertFalse([n for n, _ in delta if n.startswith("vllm:num_requests")])

    def test_idle_check(self):
        long_decode.require_idle(long_decode.parse_prom(prom()), None, 0)
        for text, error, message in ((prom(running=1), None, "not idle"), (prom(waiting=2), None, "not idle"),
                                     ("", None, "lacks"), ("", "URLError: refused", "refused")):
            with self.assertRaisesRegex(RuntimeError, message):
                long_decode.require_idle(long_decode.parse_prom(text), error, 1)

    def checks(self, after, error=None, **base):
        before = long_decode.parse_prom(prom(length=10, cached=1000, local=50, **base))
        return long_decode.wave_checks(before, long_decode.parse_prom(after) if after else {}, error, 6, 768)

    def test_clean_wave_records_reuse_and_dspark(self):
        record, errors = self.checks(prom(length=16, cached=1000 + 700, external=68, local=60,
                                          drafts=100, draft_tokens=500, accepted=250))
        self.assertEqual(errors, [])
        self.assertEqual(record["prefix"]["prompt_tokens_by_source"],
                         {"local_compute": 10, "local_cache_hit": 700, "external_kv_transfer": 68})
        self.assertEqual(record["prefix"]["reused_tokens"], 768)
        self.assertTrue(record["prefix"]["reused_matches_expected"])
        self.assertEqual(record["preemptions"], 0)
        self.assertEqual((record["dspark"]["accepted_per_draft"], record["dspark"]["acceptance_rate"]), (2.5, 0.5))
        self.assertIn('vllm:request_success_total{engine="0",finished_reason="length",'
                      'model_name="DeepSeek V4.1 Flash"}', record["counters_delta"])

    def test_bad_waves(self):
        cases = ((prom(length=15, cached=1000, local=50), "length} delta 5"),
                 (prom(length=16, abort=1, cached=1000, local=50), "unexpected finished reasons {'abort': 1.0}"),
                 (prom(length=16, preempt=2, cached=1000, local=50), "2 preemptions"),
                 (prom(length=16, running=1, cached=1000, local=50), "still running"))
        for text, message in cases:
            record, errors = self.checks(text)
            self.assertTrue(any(message in e for e in errors), (message, errors))
        record, errors = self.checks(prom(length=16, cached=1500, local=50))
        self.assertEqual(errors, [])
        self.assertFalse(record["prefix"]["reused_matches_expected"])  # recorded, not enforced
        record, errors = self.checks(None, "URLError: down")
        self.assertEqual((record["metrics_error"], record["counters_delta"]), ("URLError: down", None))
        self.assertTrue(errors)

    def test_settle_polls_until_finished(self):
        before = long_decode.parse_prom(prom(length=10))
        scrapes = [(long_decode.parse_prom(prom(length=14, running=2)), None), ({}, "timeout"),
                   (long_decode.parse_prom(prom(length=16)), None)]
        with (patch.object(long_decode, "prom_counters", side_effect=scrapes),
              patch.object(long_decode, "sleep"), patch.object(long_decode, "monotonic", return_value=0)):
            after, error = long_decode.settle("", "", before, 6)
        self.assertIsNone(error)
        self.assertEqual(long_decode.metric_sum(after, "vllm:request_success_total", finished_reason="length"), 16)


class ExternalWaveTests(unittest.TestCase):
    def run_wave(self, after_text, identities, wave=1, serial=False):
        import io
        import json
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        rows = [dict(stream_id=f"s{i}", exact=True, output=4, finish="length", prompt=100 + i, sha256=f"h{i}",
                     first=1.0 + i * (3 if serial else 0.1), last=3.0 + i / 10, end=4.5) for i in range(2)]
        args = SimpleNamespace(base="", output=4, clients=2)
        prompts = [([], [], 100), ([], [], 999)]
        scrapes = [(long_decode.parse_prom(prom(length=1)), None), (long_decode.parse_prom(after_text), None)]
        rates, out = [], io.StringIO()
        with (patch.object(long_decode, "prom_counters", side_effect=scrapes),
              patch.object(long_decode, "stream", side_effect=lambda *a: rows[a[-1]]), patch.object(long_decode, "monotonic", return_value=0),
              redirect_stdout(out)):
            try:
                return long_decode.ext_wave(args, "", prompts, None, None, wave, identities, rates, [], 0), rates, None
            except RuntimeError as exc:
                return json.loads(out.getvalue()), rates, exc

    def test_records_and_fails_after_printing(self):
        record, rates, exc = self.run_wave(prom(length=3), ["h0", "x"])
        self.assertIsNone(exc)
        self.assertEqual((record["prompt_size_match"], record["hashes_match_previous_wave"]),
                         ([True, False], [True, False]))
        self.assertEqual(len(rates), 1)
        summary = long_decode.ext_summary([record])
        self.assertEqual((summary["all_prompt_sizes_match"], summary["hash_matches_previous_wave"]), (False, [1]))
        record, rates, exc = self.run_wave(prom(length=3, preempt=1), [])
        self.assertRegex(str(exc), "1 preemptions")
        self.assertEqual((len(record["rows"]), record["preemptions"], rates), (2, 1, []))

    def test_serial_cold_warmup_is_recorded_not_rejected(self):
        record, rates, exc = self.run_wave(prom(length=3), [], wave=0, serial=True)
        self.assertIsNone(exc)
        self.assertLess(record["overlap_s"], 0)
        self.assertEqual(rates, [])
        record, rates, exc = self.run_wave(prom(length=3), [], wave=1, serial=True)
        self.assertRegex(str(exc), "overlap=")
