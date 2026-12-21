"""Pin model artifacts and compare the split route with tinygrad's full model."""

import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json"
DEFAULT_MODEL_CACHE = Path.home() / ".cache" / "tinygrad" / "downloads" / "9bcac924d50f72942037584b89923d33"
TINYGRAD_LOCK = ROOT / "tinygrad.lock"
MANIFEST_VERSION = 1
WORKER_PROTOCOL_VERSION = 1

def check_manifest(path: Path, gguf: Path) -> str:
  manifest_bytes = path.read_bytes()
  manifest = json.loads(manifest_bytes)
  if not isinstance(manifest, dict):
    raise ValueError("manifest must be a JSON object")
  if type(manifest.get("manifest_version")) is not int or manifest["manifest_version"] != MANIFEST_VERSION:
    raise ValueError(f"unsupported manifest version: {manifest.get('manifest_version')!r}")
  if type(manifest.get("worker_protocol_version")) is not int or manifest["worker_protocol_version"] != WORKER_PROTOCOL_VERSION:
    raise ValueError(f"unsupported worker protocol version: {manifest.get('worker_protocol_version')!r}")

  block_count = manifest["architecture"]["block_count"]
  if type(block_count) is not int or block_count < 1:
    raise ValueError("block count must be a positive integer")
  proof, arch = manifest["proof"], manifest["architecture"]
  max_context, batch_size = proof["max_context"], proof["batch_size"]
  if type(max_context) is not int or max_context < 1 or type(batch_size) is not int or batch_size < 1:
    raise ValueError("proof context and batch size must be positive integers")
  position = 0
  for stage in proof["ranges"]:
    start, end = stage["start_block"], stage["end_block_exclusive"]
    if type(start) is not int or type(end) is not int or start != position or not start < end <= block_count:
      raise ValueError(f"invalid block range [{start}, {end}) at block {position}")
    expected_kv = (end - start) * max_context * batch_size * 2 * arch["kv_heads"] * arch["head_dim"] * 2
    if stage.get("fp16_kv_bytes") != expected_kv:
      raise ValueError(f"range [{start}, {end}) has an invalid fp16 KV byte count")
    position = end
  if position != block_count:
    raise ValueError(f"range coverage stops at block {position}; expected {block_count}")

  artifact = manifest["artifact"]
  expected_size, actual_size = artifact["file_bytes"], gguf.stat().st_size
  if actual_size != expected_size:
    raise ValueError(f"GGUF size mismatch: expected {expected_size} bytes, got {actual_size}")
  with gguf.open("rb") as weights:
    actual_hash = hashlib.file_digest(weights, "sha256").hexdigest()
  if actual_hash != artifact["sha256"]:
    raise ValueError(f"GGUF SHA-256 mismatch: expected {artifact['sha256']}, got {actual_hash}")
  return hashlib.sha256(manifest_bytes).hexdigest()

def add_tinygrad_path(manifest_commit: str) -> None:
  values = dict(line.split("=", 1) for line in TINYGRAD_LOCK.read_text().splitlines() if line and not line.startswith("#"))
  if manifest_commit != values["commit"]:
    raise ValueError("the manifest and tinygrad.lock pin different commits")
  path = ROOT.parent / "tinygrad"
  result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
  if result.returncode or result.stdout.strip() != values["commit"]:
    raise RuntimeError(f"tinygrad checkout must be at pinned commit {values['commit'][:12]}")
  sys.path.insert(0, str(path))

def _compare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
  if args.steps < 2:
    parser.error("--steps must include prefill and at least one decode step")
  if any(not isfinite(tol) or tol < 0 for tol in (args.rtol, args.atol)):
    parser.error("logits tolerances must be finite and nonnegative")
  try:
    os.environ["DEV"] = "CPU"
    manifest_digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text())
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.runtime import load_ranges, load_reference
    from tinygrad import Tensor, dtypes
    from tinygrad.llm.gguf import gguf_parse
    from tinygrad.llm.tokenizer import SimpleTokenizer

    ranges = tuple((stage["start_block"], stage["end_block_exclusive"]) for stage in manifest["proof"]["ranges"])
    if len(ranges) != 2:
      raise ValueError("the Stage 3 comparison requires exactly two manifest ranges")
    boundaries = (ranges[0][0], ranges[0][1], ranges[1][1])
    prompt = (1, 4, 9)
    if args.prompt is not None:
      prompt = tuple(SimpleTokenizer.from_gguf_kv(gguf_parse(args.gguf)[0]).encode(args.prompt))
    max_context = manifest["proof"]["max_context"]
    if not prompt or len(prompt) + args.steps - 1 > max_context:
      raise ValueError(f"prompt and decode inputs must fit the {max_context}-token context")
    model_ranges = load_ranges(args.gguf, boundaries, max_context)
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
      full_token, split_token = int(full_logits.argmax(-1).item()), int(stage_value.argmax(-1).item())
      print(f"step {step}: pos={position} tokens={len(token_ids)} max_abs_diff={max_diff:.6g} "
            f"greedy full={full_token} split={split_token}")
      if not bool((delta <= args.atol + args.rtol * full_logits.abs()).all().item()):
        raise RuntimeError(f"logits mismatch at step {step}")
      if full_token != split_token:
        raise RuntimeError(f"greedy token mismatch at step {step}")
      next_token, position = full_token, position + len(token_ids)
    print("PASS | split logits and greedy tokens match the full model")
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    print(f"comparison failed: {error}", file=sys.stderr)
    return 1

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  verify = commands.add_parser("verify", help="check a local GGUF against the pinned manifest")
  verify.add_argument("gguf", type=Path)
  verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  compare = commands.add_parser("compare", help="compare split range logits with tinygrad's full model")
  compare.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE)
  compare.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  compare.add_argument("--prompt")
  compare.add_argument("--steps", type=int, default=5)
  compare.add_argument("--rtol", type=float, default=1e-3)
  compare.add_argument("--atol", type=float, default=1e-3)
  args = parser.parse_args()
  if args.command == "compare":
    return _compare(args, compare)
  try:
    digest = check_manifest(args.manifest, args.gguf)
  except (OSError, ValueError, KeyError, TypeError) as error:
    verify.exit(1, f"{verify.prog}: {error}\n")
  print(f"Verified artifact; manifest SHA-256: {digest}")
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
