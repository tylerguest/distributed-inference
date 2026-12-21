import json
import unittest
from pathlib import Path

from pool.resource_budget import GPU_SAFETY_RESERVE_BYTES, MIB, available_gpu_budget, gpu_plan

ROOT = Path(__file__).resolve().parents[1]

class TestResourceBudget(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.manifest = json.loads((ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json").read_text())
    cls.base = gpu_plan(cls.manifest, 0).base_bytes
    cls.per_block = gpu_plan(cls.manifest, 0).per_block_bytes

  def test_zero_budget_keeps_all_blocks_on_cpu(self):
    plan = gpu_plan(self.manifest, 0)
    self.assertEqual(plan.gpu_blocks, 0)
    self.assertEqual(plan.estimated_bytes, 0)

  def test_budget_maps_to_the_largest_fitting_contiguous_gpu_prefix(self):
    plan = gpu_plan(self.manifest, self.base + 3 * self.per_block + self.per_block - 1)
    self.assertEqual(plan.gpu_blocks, 3)
    self.assertEqual(plan.estimated_bytes, self.base + 3 * self.per_block)

  def test_full_budget_caps_the_plan_at_model_block_count(self):
    budget = self.base + (self.manifest["architecture"]["block_count"] + 1) * self.per_block
    plan = gpu_plan(self.manifest, budget)
    self.assertEqual(plan.gpu_blocks, self.manifest["architecture"]["block_count"])
    self.assertEqual(plan.estimated_bytes, self.base + plan.block_count * self.per_block)

  def test_invalid_budget_is_rejected(self):
    for budget in (-1, 1.0, True):
      with self.subTest(budget=budget), self.assertRaises(ValueError):
        gpu_plan(self.manifest, budget)

  def test_available_budget_reserves_memory_for_other_apps(self):
    gpu = {"free_bytes": 2 * 1024 ** 3}
    self.assertEqual(available_gpu_budget([gpu], 0), 2 * 1024 ** 3 - GPU_SAFETY_RESERVE_BYTES)
    self.assertEqual(available_gpu_budget([gpu], 128 * MIB), 2 * 1024 ** 3 + 128 * MIB - GPU_SAFETY_RESERVE_BYTES)
    self.assertEqual(available_gpu_budget([], 2 * 1024 ** 3), 0)
    self.assertEqual(available_gpu_budget([{"free_bytes": 100 * MIB}], 0), 0)

if __name__ == "__main__":
  unittest.main()
