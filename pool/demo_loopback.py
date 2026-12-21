"""Compare the in-process route with separate loopback workers."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
from struct import pack
import subprocess
import sys
from time import monotonic_ns
from uuid import uuid4

from pool.compare_ranges import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path
from scripts.check_model_manifest import check_manifest

def full_model_reference(gguf: Path, prompt: str, steps: int) -> None:
  from pool.model_ranges import load_reference
  from tinygrad import Tensor, dtypes
  from tinygrad.llm.gguf import gguf_parse
  from tinygrad.llm.tokenizer import SimpleTokenizer

  tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(gguf)[0])
  inputs = tokenizer.encode(prompt)
  model = load_reference(gguf, 1024)
  position = 0
  for _ in range(steps):
    output = model(Tensor(inputs, dtype=dtypes.int32).reshape(1, -1), position)
    position += len(inputs)
    inputs = [int(output.argmax(-1).item())]
  print(f"full-model process peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss:,} KiB", flush=True)

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE)
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--prompt", default="The capital of France is")
  parser.add_argument("--max-new-tokens", type=int, default=5)
  parser.add_argument("--verify-failures", action="store_true", help="stop a worker mid-request, then rerun on a replacement")
  parser.add_argument("--full-model-reference", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.max_new_tokens < 1:
    parser.error("--max-new-tokens must be positive")
  os.environ["DEV"] = "CPU"
  digest = check_manifest(args.manifest, args.gguf)
  manifest = json.loads(args.manifest.read_text())
  add_tinygrad_path(manifest["tinygrad_commit"])
  if args.full_model_reference:
    full_model_reference(args.gguf, args.prompt, args.max_new_tokens)
    return 0

  from pool.coordinator import InProcessCoordinator, cpu_specs, load_cpu_route
  from pool.loopback import start_worker
  from pool.stage_protocol import OpenSession, Payload, SessionRef, Step
  from tinygrad.llm.gguf import gguf_parse
  from tinygrad.llm.tokenizer import SimpleTokenizer

  tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(args.gguf)[0])
  prompt = tuple(tokenizer.encode(args.prompt))
  print(f"Stage 5 | CPU | prompt: {args.prompt!r}", flush=True)
  baseline = load_cpu_route(args.gguf, manifest, digest)
  expected = list(baseline.generate(prompt, args.max_new_tokens, stop_token_id=tokenizer.eos_id))
  print(f"stage 4 tokens: {expected}", flush=True)
  del baseline
  with ExitStack() as stack:
    workers = []
    for spec in cpu_specs(manifest, digest):
      worker = start_worker(args.gguf, spec)
      stack.callback(worker.shutdown)
      workers.append(worker)
      print(f"worker {spec.address.range_id} PID={worker.pid} ready | {worker.memory_usage()}", flush=True)
    route = InProcessCoordinator(tuple(workers))

    def trace(event) -> None:
      print(f"  {event.operation:<7} step={event.step} {event.range_id:<6} pos={event.position}->{event.next_position} "
            f"shape={event.output_shape} elapsed={event.elapsed_ms:.1f}ms", flush=True)

    output = list(route.generate(prompt, args.max_new_tokens, on_event=trace, stop_token_id=tokenizer.eos_id))
    print(f"stage 5 tokens: {output}", flush=True)
    print(f"continuation: {tokenizer.decode(output)!r}", flush=True)
    if output != expected:
      raise RuntimeError("loopback tokens differ from stage 4")
    for worker in workers:
      health = worker.health()
      if health.active_sessions or health.reserved_kv_bytes:
        raise RuntimeError("worker retained KV capacity after generation")
      print(f"worker {worker.spec.address.range_id} PID={worker.pid} memory: {worker.memory_usage()} | sessions=0 KV reserved=0", flush=True)
    if args.verify_failures:
      worker = workers[0]
      ref = SessionRef(worker.spec.address, worker.health().worker_instance, uuid4().hex, uuid4().hex, 0)
      expires_ns = monotonic_ns() + 30_000_000_000
      opened = OpenSession(ref, 1, 1, expires_ns)
      worker.open_session(opened)
      request = Step(ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", prompt[0])), expires_ns)
      worker.timeout = 0.05
      timed_out = False
      try:
        worker.step(request)
      except TimeoutError:
        timed_out = True
      finally:
        worker.timeout = 60.0
      replay = worker.step(request)
      if not replay.replayed:
        raise RuntimeError("loopback retry did not return the cached result after a socket timeout")
      worker.cancel_session(ref)
      health = worker.health()
      if health.active_sessions or health.reserved_kv_bytes:
        raise RuntimeError("loopback cancellation retained KV capacity")
      print(f"loopback RPC: 50ms socket timeout fired={timed_out}; same step replayed from cache; cancel released KV", flush=True)

      cancel_ref = SessionRef(worker.spec.address, worker.health().worker_instance, uuid4().hex, uuid4().hex, 0)
      cancel_expiry = monotonic_ns() + 30_000_000_000
      worker.open_session(OpenSession(cancel_ref, 1, 1, cancel_expiry))
      cancel_request = Step(cancel_ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", prompt[0])), cancel_expiry)
      worker.timeout = 0.05
      inflight_timeout = False
      try:
        worker.step(cancel_request)
      except TimeoutError:
        inflight_timeout = True
      finally:
        worker.timeout = 60.0
      worker.cancel_session(cancel_ref)
      health = worker.health()
      if health.active_sessions or health.reserved_kv_bytes:
        raise RuntimeError("cancellation during a stage call retained KV capacity")
      print(f"loopback cancel: timed out in flight={inflight_timeout}; cancellation drained and released KV", flush=True)

      stream = route.generate(prompt, args.max_new_tokens, on_event=trace, stop_token_id=tokenizer.eos_id)
      committed = next(stream)
      failed_worker = workers[1]
      failed_worker._process.terminate()
      failed_worker._process.join(timeout=5)
      print(f"fault injection: stopped final worker after committed token {committed}", flush=True)
      try:
        next(stream)
      except ConnectionError as error:
        print(f"route detected worker exit: {error}", flush=True)
      else:
        raise RuntimeError("the route continued after its final worker stopped")
      finally:
        stream.close()
      survivor_health = workers[0].health()
      if failed_worker._process.is_alive() or survivor_health.active_sessions or survivor_health.reserved_kv_bytes:
        raise RuntimeError("worker failure did not release the surviving range session")
      replacement = start_worker(args.gguf, failed_worker.spec)
      stack.callback(replacement.shutdown)
      resumed = InProcessCoordinator((workers[0], replacement))
      recovered = list(resumed.generate(prompt, args.max_new_tokens, stop_token_id=tokenizer.eos_id))
      if recovered != expected:
        raise RuntimeError("fresh route after worker restart differs from stage 4")
      replacement_health = replacement.health()
      if replacement_health.active_sessions or replacement_health.reserved_kv_bytes:
        raise RuntimeError("replacement worker retained KV capacity after recovery")
      print(f"replacement worker PID={replacement.pid} | rerun tokens={recovered}", flush=True)
      print("PASS | failed route released the surviving session; replacement route matches stage 4", flush=True)
  print("workers stopped | PASS: loopback matches stage 4", flush=True)
  cmd = [sys.executable, "-u", "-m", "pool.demo_loopback", str(args.gguf), "--manifest", str(args.manifest), "--prompt",
         args.prompt, "--max-new-tokens", str(args.max_new_tokens), "--full-model-reference"]
  subprocess.run(cmd, check=True)
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
