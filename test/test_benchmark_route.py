import unittest
from types import SimpleNamespace

from scripts.benchmark_route import _stage_analysis, percentile, rate_ratio, summarize, summarize_rate
from pool.protocol import StageTiming

class TestBenchmarkStatistics(unittest.TestCase):
  def test_percentile_uses_nearest_rank(self):
    self.assertEqual(percentile([9, 1, 5], 50), 5)
    self.assertEqual(percentile([9, 1, 5], 95), 9)

  def test_empty_summary_has_null_statistics(self):
    self.assertEqual(summarize([]), {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None})

  def test_summary_reports_consistent_latency_statistics(self):
    report = summarize([4.0, 1.0, 3.0, 2.0])
    self.assertEqual(report["count"], 4)
    self.assertEqual(report["min"], 1.0)
    self.assertEqual(report["mean"], 2.5)
    self.assertEqual(report["p50"], 2.5)
    self.assertEqual(report["p95"], 4.0)
    self.assertEqual(report["max"], 4.0)

  def test_rate_summary_reports_low_tail_instead_of_latency_p95(self):
    report = summarize_rate([1.0, 2.0, 3.0, 4.0, 5.0])
    self.assertEqual(report["p05"], 1.0)
    self.assertEqual(report["p50"], 3.0)
    self.assertEqual(report["max"], 5.0)

  def test_rate_ratio_ignores_missing_or_zero_denominators(self):
    self.assertEqual(rate_ratio(10.0, 5.0), 2.0)
    self.assertIsNone(rate_ratio(None, 5.0))
    self.assertIsNone(rate_ratio(5.0, 0.0))

  def test_stage_analysis_counts_compute_bytes_and_residuals(self):
    stages = (StageTiming("node-a", "first", 2.0, 10.0, 4, 8, 0.5, 0.75, 9.0),
              StageTiming("node-b", "final", 5.0, 0.0, 8, 16))
    event = SimpleNamespace(operation="prefill", stage_timings=stages, elapsed_ms=16.0)
    report, peer, gateway = _stage_analysis([{"events": [event]}])
    self.assertEqual(report["first"]["prefill"]["total_input_bytes"], 4)
    self.assertEqual(report["final"]["prefill"]["total_output_bytes"], 16)
    self.assertEqual(report["first"]["prefill"]["downstream_transport_ms"]["connect"]["p50"], 0.5)
    self.assertEqual(report["first"]["prefill"]["downstream_transport_ms"]["send"]["p50"], 0.75)
    self.assertEqual(peer["prefill"], [5.0])
    self.assertEqual(gateway["prefill"], [4.0])

if __name__ == "__main__":
  unittest.main()
