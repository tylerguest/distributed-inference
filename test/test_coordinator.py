import json
import unittest
from pathlib import Path

from pool.model import add_tinygrad_path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json"
manifest = json.loads(MANIFEST_PATH.read_text())
add_tinygrad_path(manifest["tinygrad_commit"])

from pool.runtime import InProcessCoordinator, cpu_specs  # noqa: E402
from pool.protocol import FakeWorker, StageAddress, StageSpec  # noqa: E402

class TestCoordinator(unittest.TestCase):
  def setUp(self):
    first = StageSpec(StageAddress(1, "manifest", "first"), 0, 1, "tokens", "hidden", 2, 4, 8, 2, "float32")
    final = StageSpec(StageAddress(1, "manifest", "final"), 1, 2, "hidden", "logits", 2, 4, 8, 2, "float32")
    self.workers = (FakeWorker(first, 16), FakeWorker(final, 16))
    for worker in self.workers:
      worker.load_range(worker.spec.address)
    self.coordinator = InProcessCoordinator(self.workers)

  def test_stages_run_in_order_for_prefill_and_decode(self):
    events = []
    tokens = list(self.coordinator.generate((1, 2), 2, on_event=events.append, request_id="test-request"))
    self.assertEqual(tokens, [0, 0])
    self.assertEqual([(event.operation, event.range_id, event.step, event.position, event.next_position) for event in events], [
      ("prefill", "first", 0, 0, 2),
      ("prefill", "final", 0, 0, 2),
      ("decode", "first", 1, 2, 3),
      ("decode", "final", 1, 2, 3),
    ])
    self.assertTrue(all(worker.health().reserved_kv_bytes == 0 for worker in self.workers))

  def test_stop_token_finishes_after_the_committed_token(self):
    tokens = list(self.coordinator.generate((1,), 4, stop_token_id=0))
    self.assertEqual(tokens, [0])
    self.assertTrue(all(worker.health().active_sessions == 0 for worker in self.workers))

  def test_closing_partial_generation_releases_all_stage_sessions(self):
    stream = self.coordinator.generate((1, 2), 3)
    self.assertEqual(next(stream), 0)
    stream.close()
    self.assertTrue(all(worker.health().reserved_kv_bytes == 0 for worker in self.workers))

  def test_rejects_nonadjacent_ranges(self):
    first, final = self.workers
    gap = StageSpec(StageAddress(1, "manifest", "gap"), 2, 3, "hidden", "logits", 2, 4, 8, 2, "float32")
    wrong_kind = StageSpec(StageAddress(1, "manifest", "wrong-kind"), 1, 2, "tokens", "logits", 2, 4, 8, 2, "float32")
    with self.assertRaisesRegex(ValueError, "adjacent"):
      InProcessCoordinator((first, FakeWorker(gap, 16)))
    with self.assertRaisesRegex(ValueError, "adjacent"):
      InProcessCoordinator((first, FakeWorker(wrong_kind, 16)))

  def test_manifest_ranges_can_be_evenly_partitioned(self):
    manifest = json.loads(MANIFEST_PATH.read_text())
    stages = cpu_specs(manifest, "digest", shard_count=3)
    self.assertEqual([(stage.start_block, stage.end_block) for stage in stages], [(0, 10), (10, 20), (20, 30)])
    self.assertEqual([stage.input_kind for stage in stages], ["tokens", "hidden", "hidden"])
    self.assertEqual([stage.output_kind for stage in stages], ["hidden", "hidden", "logits"])

  def test_manifest_ranges_reject_incomplete_coverage(self):
    manifest = json.loads(MANIFEST_PATH.read_text())
    with self.assertRaisesRegex(ValueError, "cover every model block"):
      cpu_specs(manifest, "digest", boundaries=(0, 10, 20, 29))

  def test_invalid_shard_counts_are_rejected(self):
    manifest = json.loads(MANIFEST_PATH.read_text())
    for shard_count in (0, 31, 2.0, True):
      with self.subTest(shard_count=shard_count), self.assertRaisesRegex(ValueError, "shard count"):
        cpu_specs(manifest, "digest", shard_count=shard_count)

if __name__ == "__main__":
  unittest.main()
