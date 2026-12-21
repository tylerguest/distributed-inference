#!/usr/bin/env python3
"""Verify a local GGUF against the Pool manifest before loading weights."""

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "smollm2-135m-instruct-q8_0.json"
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
  for stage in manifest["proof"]["ranges"]:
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

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", type=Path, help="path to the local GGUF")
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="manifest to verify (defaults to the pinned SmolLM2 manifest)")
  args = parser.parse_args()
  try:
    digest = check_manifest(args.manifest, args.gguf)
  except (OSError, ValueError, KeyError, TypeError) as exc:
    parser.exit(1, f"{parser.prog}: {exc}\n")
  print(f"Verified artifact; manifest SHA-256: {digest}")
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
