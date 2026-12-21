"""Estimate a safe GPU block range from a contributor's VRAM budget."""

from dataclasses import dataclass
from math import prod

GPU_SAFETY_RESERVE_BYTES = 512 * 1024 ** 2
GPU_RUNTIME_OVERHEAD_BYTES = 128 * 1024 ** 2
MIB = 1024 ** 2

@dataclass(frozen=True)
class GPUPlan:
  budget_bytes: int
  estimated_bytes: int
  gpu_blocks: int
  block_count: int
  base_bytes: int
  per_block_bytes: int

def gpu_plan(manifest: dict, budget_bytes: int) -> GPUPlan:
  if type(budget_bytes) is not int or budget_bytes < 0:
    raise ValueError("GPU contribution budget must be a nonnegative integer")
  architecture = manifest["architecture"]
  block_count = architecture["block_count"]
  block_weight_bytes = sum(prod(tensor["shape"]) * 2 for tensor in manifest["block_tensors"].values())
  embedding = manifest["global_tensors"]["token_embd.weight"]
  embedding_bytes = prod(embedding["shape"]) * 2
  kv_bytes_per_block = 2 * architecture["kv_heads"] * architecture["head_dim"] * 2 * manifest["proof"]["max_context"]
  base_bytes = GPU_RUNTIME_OVERHEAD_BYTES + embedding_bytes
  per_block_bytes = block_weight_bytes + kv_bytes_per_block
  gpu_blocks = min(block_count, max(0, (budget_bytes - base_bytes) // per_block_bytes))
  estimated_bytes = 0 if gpu_blocks == 0 else base_bytes + gpu_blocks * per_block_bytes
  return GPUPlan(budget_bytes, estimated_bytes, gpu_blocks, block_count, base_bytes, per_block_bytes)

def available_gpu_budget(gpus: list[dict[str, str | int]], worker_vram_bytes: int) -> int:
  if not gpus:
    return 0
  free_bytes = max(0, int(gpus[0]["free_bytes"])) + max(0, worker_vram_bytes)
  return max(0, free_bytes - GPU_SAFETY_RESERVE_BYTES)
