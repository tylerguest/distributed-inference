"""Compare the in-process route with separate loopback workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from struct import pack
import subprocess
import sys
from threading import Event, Thread
from time import monotonic_ns, sleep
from uuid import uuid4

from pool.compare_ranges import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path
from pool.stage_protocol import OpenSession, Payload, SessionRef, Step
from scripts.check_model_manifest import check_manifest

def verify_backpressure(worker, prompt: tuple[int, ...]) -> None:
  from pool.loopback import MAX_PENDING_CONNECTIONS, LoopbackWorkerClient

  ref = SessionRef(worker.spec.address, worker.health().worker_instance, uuid4().hex, uuid4().hex, 0)
  expires_ns = monotonic_ns() + 30_000_000_000
  worker.open_session(OpenSession(ref, 1, len(prompt), expires_ns))
  request = Step(ref, 0, 0, "prefill", Payload("int32", (1, len(prompt)), pack(f"<{len(prompt)}i", *prompt)), expires_ns)
  step_client = LoopbackWorkerClient(worker.spec, worker._process, worker._port, timeout=10.0)
  started = Event()

  def run_prefill():
    started.set()
    return step_client.step(request)

  def health_result(client: LoopbackWorkerClient) -> str:
    try:
      client.health()
      return "response"
    except TimeoutError:
      return "timeout"
    except ConnectionError:
      return "connection error"

  with ThreadPoolExecutor(max_workers=13) as executor:
    prefill = executor.submit(run_prefill)
    started.wait()
    sleep(0.02)
    clients = [LoopbackWorkerClient(worker.spec, worker._process, worker._port, timeout=0.05) for _ in range(12)]
    health = [executor.submit(health_result, client) for client in clients]
    outcomes = [future.result(timeout=2) for future in health]
    result = prefill.result(timeout=10)
  if result.next_position != len(prompt):
    raise RuntimeError("backpressure probe prefill returned the wrong position")
  worker.cancel_session(ref)
  state = worker.health()
  if state.active_sessions or state.reserved_kv_bytes:
    raise RuntimeError("backpressure probe retained a worker session")
  print(f"queue probe: 12 health RPCs during prefill, backlog={MAX_PENDING_CONNECTIONS}, "
        f"responses={outcomes.count('response')} timeouts={outcomes.count('timeout')} "
        f"connection errors={outcomes.count('connection error')}; worker recovered", flush=True)

class ProcessMemorySampler:
  def __init__(self, pids: list[int], interval: float = 0.02):
    self.pids, self.interval = pids, interval
    self.samples: list[tuple[dict[str, int | None], ...]] = []
    self._stop = Event()
    self._thread: Thread | None = None

  def _capture(self) -> None:
    from pool.loopback import process_memory_usage
    self.samples.append(tuple(process_memory_usage(pid) for pid in self.pids))

  def _sample(self) -> None:
    while not self._stop.wait(self.interval):
      self._capture()

  def __enter__(self) -> "ProcessMemorySampler":
    self._capture()
    self._thread = Thread(target=self._sample, daemon=True)
    self._thread.start()
    return self

  def __exit__(self, exc_type, exc_value, traceback) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join()
    self._capture()

  def peak_sum(self, field: str) -> int | None:
    totals = [sum(value[field] for value in sample if value[field] is not None) for sample in self.samples
              if all(value[field] is not None for value in sample)]
    return max(totals, default=None)

  def sum_at(self, index: int, field: str) -> int | None:
    if not self.samples or any(value[field] is None for value in self.samples[index]):
      return None
    return sum(value[field] for value in self.samples[index])

def full_model_reference(gguf: Path, prompt: str, steps: int) -> None:
  from pool.loopback import process_memory_usage
  from pool.model_ranges import load_reference
  from tinygrad import Tensor, dtypes
  from tinygrad.llm.gguf import gguf_parse
  from tinygrad.llm.tokenizer import SimpleTokenizer

  tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(gguf)[0])
  inputs = tokenizer.encode(prompt)
  model = load_reference(gguf, 1024)
  position = 0
  with ProcessMemorySampler([os.getpid()]) as memory_samples:
    ready_pss = memory_samples.sum_at(0, "pss_bytes")
    for _ in range(steps):
      output = model(Tensor(inputs, dtype=dtypes.int32).reshape(1, -1), position)
      position += len(inputs)
      inputs = [int(output.argmax(-1).item())]
  memory = process_memory_usage(os.getpid())
  print(f"full-model process memory: ready PSS={ready_pss} bytes, peak PSS={memory_samples.peak_sum('pss_bytes')} bytes, "
        f"after PSS={memory_samples.sum_at(-1, 'pss_bytes')} bytes, RSS={memory['rss_bytes']} bytes, "
        f"peak RSS={memory['peak_rss_bytes']} bytes across {len(memory_samples.samples)} snapshots", flush=True)

def stage4_reference(gguf: Path, manifest: dict, digest: str, prompt: str, steps: int) -> None:
  from pool.coordinator import load_cpu_route
  from tinygrad.llm.gguf import gguf_parse
  from tinygrad.llm.tokenizer import SimpleTokenizer

  tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(gguf)[0])
  tokens = tuple(tokenizer.encode(prompt))
  route = load_cpu_route(gguf, manifest, digest)
  generated = list(route.generate(tokens, steps, stop_token_id=tokenizer.eos_id))
  print(f"STAGE4_RESULT:{json.dumps(generated)}", flush=True)

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE)
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--prompt", default="The capital of France is")
  parser.add_argument("--max-new-tokens", type=int, default=5)
  parser.add_argument("--shards", type=int, default=2, help="number of contiguous worker ranges (up to one per block)")
  parser.add_argument("--gpu-workers", type=int, default=0, help="put this many leading worker ranges on the GPU")
  parser.add_argument("--gpu-device", default="CUDA:PTX", help="tinygrad GPU device setting (default: CUDA:PTX)")
  parser.add_argument("--verify-failures", action="store_true", help="stop a worker mid-request, then rerun on a replacement")
  parser.add_argument("--full-model-reference", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--stage4-reference", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.max_new_tokens < 1:
    parser.error("--max-new-tokens must be positive")
  block_count = json.loads(args.manifest.read_text())["architecture"]["block_count"]
  if not 1 <= args.shards <= block_count:
    parser.error(f"--shards must be between 1 and the model's {block_count} blocks")
  if not 0 <= args.gpu_workers <= args.shards:
    parser.error("--gpu-workers must be between zero and --shards")
  os.environ["DEV"] = "CPU"
  digest = check_manifest(args.manifest, args.gguf)
  manifest = json.loads(args.manifest.read_text())
  add_tinygrad_path(manifest["tinygrad_commit"])
  if args.full_model_reference:
    full_model_reference(args.gguf, args.prompt, args.max_new_tokens)
    return 0
  if args.stage4_reference:
    stage4_reference(args.gguf, manifest, digest, args.prompt, args.max_new_tokens)
    return 0

  from pool.coordinator import InProcessCoordinator, cpu_specs
  from pool.loopback import process_memory_usage, start_worker
  from tinygrad.llm.gguf import gguf_parse
  from tinygrad.llm.tokenizer import SimpleTokenizer

  tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(args.gguf)[0])
  prompt = tuple(tokenizer.encode(args.prompt))
  device_summary = f"{args.gpu_workers} GPU + {args.shards - args.gpu_workers} CPU"
  print(f"Stage 5 | {device_summary} | prompt: {args.prompt!r}", flush=True)
  command = [sys.executable, "-u", "-m", "pool.demo_loopback", str(args.gguf), "--manifest", str(args.manifest),
             "--prompt", args.prompt, "--max-new-tokens", str(args.max_new_tokens), "--stage4-reference"]
  baseline_result = subprocess.run(command, capture_output=True, text=True, check=True)
  baseline_line = next((line for line in baseline_result.stdout.splitlines() if line.startswith("STAGE4_RESULT:")), None)
  if baseline_line is None:
    raise RuntimeError(f"Stage 4 reference did not return tokens: {baseline_result.stdout}")
  expected = json.loads(baseline_line.removeprefix("STAGE4_RESULT:"))
  print(f"stage 4 tokens: {expected}", flush=True)
  print(f"gateway PID={os.getpid()} after stage 4 reference | {process_memory_usage(os.getpid())}", flush=True)
  with ExitStack() as stack:
    workers = []
    specs = cpu_specs(manifest, digest, args.shards)
    print(f"starting {len(specs)} worker processes for {block_count} transformer blocks", flush=True)
    for index, spec in enumerate(specs):
      device = args.gpu_device if index < args.gpu_workers else "CPU"
      kv_budget = spec.kv_bytes_per_token * spec.max_context
      expected_kv_budget = (spec.end_block - spec.start_block) * 2 * manifest["architecture"]["kv_heads"] * \
        manifest["architecture"]["head_dim"] * 2 * spec.max_context
      if kv_budget != expected_kv_budget:
        raise RuntimeError(f"{spec.address.range_id} KV budget disagrees with the model architecture")
      print(f"range {spec.address.range_id}: blocks=[{spec.start_block},{spec.end_block}), "
            f"device={device} full-context KV bytes={kv_budget:,}", flush=True)
      worker = start_worker(args.gguf, spec, device=device)
      stack.callback(worker.shutdown)
      workers.append(worker)
      print(f"worker {spec.address.range_id} PID={worker.pid} ready | {worker.hardware['label']} | {worker.memory_usage()}", flush=True)
    route = InProcessCoordinator(tuple(workers))

    def trace(event) -> None:
      print(f"  {event.operation:<7} step={event.step} {event.range_id:<6} pos={event.position}->{event.next_position} "
            f"shape={event.output_shape} elapsed={event.elapsed_ms:.1f}ms", flush=True)

    sample_interval = 0.1 if len(workers) > 8 else 0.02
    with ProcessMemorySampler([os.getpid(), *(worker.pid for worker in workers)], sample_interval) as memory_samples:
      ready_pss = memory_samples.sum_at(0, "pss_bytes")
      output = list(route.generate(prompt, args.max_new_tokens, on_event=trace, stop_token_id=tokenizer.eos_id))
    print(f"stage 5 tokens: {output}", flush=True)
    print(f"continuation: {tokenizer.decode(output)!r}", flush=True)
    print(f"gateway + workers PSS: ready={ready_pss} bytes, peak={memory_samples.peak_sum('pss_bytes')} bytes, "
          f"after={memory_samples.sum_at(-1, 'pss_bytes')} bytes across {len(memory_samples.samples)} snapshots", flush=True)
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
      verify_backpressure(worker, prompt)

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
      failed_worker = workers[-1]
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
      replacement = start_worker(args.gguf, failed_worker.spec, device=failed_worker.device)
      stack.callback(replacement.shutdown)
      replacement_workers = (*workers[:-1], replacement)
      resumed = InProcessCoordinator(replacement_workers)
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
