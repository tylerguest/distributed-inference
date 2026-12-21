"""Run a real two-range SmolLM2 generation through the in-process coordinator."""

import argparse
import json
import os
from pathlib import Path
import sys

from pool.compare_ranges import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path
from scripts.check_model_manifest import check_manifest

DEFAULT_PROMPT = "The capital of France is"

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE, help="local pinned SmolLM2 GGUF file")
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--prompt", default=DEFAULT_PROMPT)
  parser.add_argument("--max-new-tokens", type=int, default=5)
  args = parser.parse_args()
  if args.max_new_tokens < 1:
    parser.error("--max-new-tokens must be positive")
  try:
    os.environ["DEV"] = "CPU"
    manifest_digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text())
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.coordinator import load_cpu_route
    from tinygrad.llm.gguf import gguf_parse
    from tinygrad.llm.tokenizer import SimpleTokenizer

    kv = gguf_parse(args.gguf)[0]
    tokenizer = SimpleTokenizer.from_gguf_kv(kv)
    token_ids = tuple(tokenizer.encode(args.prompt))
    if not token_ids:
      raise ValueError("prompt must encode to at least one token")
    max_context = manifest["proof"]["max_context"]
    if len(token_ids) + args.max_new_tokens - 1 > max_context:
      raise ValueError(f"prompt and generation must fit the {max_context}-token context")
    print(f"Pool inference demo | {manifest['model_id']} | CPU | manifest {manifest_digest[:12]}")
    print(f"prompt: {args.prompt!r}")
    print(f"input token IDs: {list(token_ids)} | generating up to {args.max_new_tokens} tokens")
    route = load_cpu_route(args.gguf, manifest, manifest_digest)
    before = tuple(worker.health().reserved_kv_bytes for worker in route.workers)
    print(f"route ready | ranges={len(route.workers)} | KV reservations={list(before)} bytes")
    events = []

    def trace(event) -> None:
      events.append(event)
      shape = "x".join(str(size) for size in event.output_shape)
      print(f"  {event.operation:<6} step={event.step} range={event.range_id:<6} "
            f"position={event.position}->{event.next_position} output={shape} elapsed={event.elapsed_ms:.1f} ms")

    generated = tuple(route.generate(token_ids, args.max_new_tokens, on_event=trace, stop_token_id=tokenizer.eos_id))
    after = tuple(worker.health().reserved_kv_bytes for worker in route.workers)
    print(f"generated token IDs: {list(generated)}")
    print(f"decoded continuation: {tokenizer.decode(list(generated))!r}")
    print(f"full text: {tokenizer.decode([*token_ids, *generated])!r}")
    if after != before:
      raise RuntimeError(f"route did not release KV reservations: before={before}, after={after}")
    if not events:
      raise RuntimeError("the coordinator emitted no stage events")
    print(f"route closed | KV reservations restored to {list(after)} bytes")
    print(f"PASS | {len(generated)} generated tokens across {len(events)} stage events")

    cancelled = route.generate(token_ids, args.max_new_tokens, stop_token_id=tokenizer.eos_id)
    next(cancelled)
    active = tuple(worker.health().active_sessions for worker in route.workers)
    if active != (1, 1):
      raise RuntimeError(f"expected one live session per range before cancellation, got {active}")
    cancelled.close()
    active = tuple(worker.health().active_sessions for worker in route.workers)
    reserved = tuple(worker.health().reserved_kv_bytes for worker in route.workers)
    if active != (0, 0) or reserved != before:
      raise RuntimeError(f"early close retained sessions or KV: active={active}, reserved={reserved}")
    print("PASS | closing a partially consumed generation released both range sessions and KV reservations")
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as exc:
    print(f"coordinator demo failed: {exc}", file=sys.stderr)
    return 1

if __name__ == "__main__":
  raise SystemExit(main())
