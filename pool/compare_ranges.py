"""Compare a two-range CPU forward pass with the full tinygrad model."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys

from scripts.check_model_manifest import check_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json"
DEFAULT_MODEL_CACHE = Path.home() / ".cache" / "tinygrad" / "downloads" / "9bcac924d50f72942037584b89923d33"
TINYGRAD_LOCK = ROOT / "tinygrad.lock"

def add_tinygrad_path(manifest_commit: str) -> None:
  values = dict(line.split("=", 1) for line in TINYGRAD_LOCK.read_text().splitlines() if line and not line.startswith("#"))
  if manifest_commit != values["commit"]:
    raise ValueError("the manifest and tinygrad.lock pin different commits")
  path = ROOT.parent / "tinygrad"
  result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
  if result.returncode or result.stdout.strip() != values["commit"]:
    raise RuntimeError(f"tinygrad checkout must be at pinned commit {values['commit'][:12]}")
  sys.path.insert(0, str(path))

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE, help="local pinned SmolLM2 GGUF file")
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--prompt", help="text to tokenize for prefill (defaults to a fixed token sequence)")
  parser.add_argument("--steps", type=int, default=5, help="prefill plus decode steps to compare")
  parser.add_argument("--rtol", type=float, default=1e-3, help="relative logits tolerance")
  parser.add_argument("--atol", type=float, default=1e-3, help="absolute logits tolerance")
  args = parser.parse_args()
  if args.steps < 2:
    parser.error("--steps must include prefill and at least one decode step")
  if any(not isfinite(tol) or tol < 0 for tol in (args.rtol, args.atol)):
    parser.error("logits tolerances must be finite and nonnegative")
  try:
    os.environ["DEV"] = "CPU"
    manifest_digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text())
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.model_ranges import load_ranges, load_reference
    from tinygrad import Tensor, dtypes
    from tinygrad.llm.gguf import gguf_parse
    from tinygrad.llm.tokenizer import SimpleTokenizer

    ranges = tuple((stage["start_block"], stage["end_block_exclusive"]) for stage in manifest["proof"]["ranges"])
    if len(ranges) != 2:
      raise ValueError("the Stage 3 comparison requires exactly two manifest ranges")
    boundary = (ranges[0][0], ranges[0][1], ranges[1][1])
    prompt = (1, 4, 9)
    if args.prompt is not None:
      kv = gguf_parse(args.gguf)[0]
      prompt = tuple(SimpleTokenizer.from_gguf_kv(kv).encode(args.prompt))
    max_context = manifest["proof"]["max_context"]
    if not prompt or len(prompt) + args.steps - 1 > max_context:
      raise ValueError(f"prompt and decode inputs must fit the {max_context}-token context")
    model_ranges = load_ranges(args.gguf, boundary, max_context)
    reference = load_reference(args.gguf, max_context)
    print(f"CPU split comparison | manifest {manifest_digest[:12]} | ranges {ranges[0]} + {ranges[1]}")
    print(f"stored weights: first={model_ranges[0].stored_weight_bytes:,} bytes, "
          f"final={model_ranges[1].stored_weight_bytes:,} bytes (shared embedding/output tensor counted twice)")
    print(f"prefill tokens: {len(prompt)}; later steps use greedy full-model tokens")
    print(f"logits tolerance: rtol={args.rtol:g}, atol={args.atol:g}")
    position, next_token = 0, None
    for step in range(args.steps):
      token_ids = prompt if step == 0 else (next_token,)
      stage_value = Tensor(list(token_ids), dtype=dtypes.int32).reshape(1, -1)
      full_logits = reference(stage_value, position)
      for model_range in model_ranges:
        stage_value = model_range(stage_value, position)
      delta = (full_logits - stage_value).abs()
      max_diff = float(delta.max().item())
      full_token = int(full_logits.argmax(-1).item())
      split_token = int(stage_value.argmax(-1).item())
      print(f"step {step}: pos={position} tokens={len(token_ids)} max_abs_diff={max_diff:.6g} "
            f"greedy full={full_token} split={split_token}")
      if not bool((delta <= args.atol + args.rtol * full_logits.abs()).all().item()):
        raise RuntimeError(f"logits mismatch at step {step}")
      if full_token != split_token:
        raise RuntimeError(f"greedy token mismatch at step {step}")
      next_token, position = full_token, position + len(token_ids)
    print("PASS | split logits and greedy tokens match the full model")
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as exc:
    print(f"comparison failed: {exc}", file=sys.stderr)
    return 1

if __name__ == "__main__":
  raise SystemExit(main())
