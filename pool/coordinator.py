"""Run one SmolLM2 session over local workers via the stage protocol."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from struct import pack
from sys import byteorder
from time import monotonic_ns
from uuid import uuid4

from tinygrad import Tensor, dtypes

from pool.model_ranges import ModelRange, load_ranges
from pool.stage_protocol import (
  OpenSession, Payload, SessionRef, StageAddress, StageError, StageSpec, StageWorker, Step, reserve_route,
)

@dataclass(frozen=True)
class StageEvent:
  operation: str
  range_id: str
  step: int
  position: int
  next_position: int
  output_shape: tuple[int, ...]
  elapsed_ms: float

def _tensor(payload: Payload, device: str = "CPU") -> Tensor:
  dtype = {"int32": dtypes.int32, "float32": dtypes.float32}[payload.dtype]
  return Tensor(payload.data, dtype=dtype, device=device).reshape(payload.shape)

def _stage_worker(model: ModelRange, spec: StageSpec) -> StageWorker:
  def open_runner(opened: OpenSession) -> Callable[[Step], Payload]:
    session = model.new_session(opened.max_context)

    def run(step: Step) -> Payload:
      output = session(_tensor(step.payload, model.device), step.position).cast(dtypes.float32)
      return Payload("float32", output.shape, output.data().tobytes())

    return run

  worker = StageWorker(spec, spec.max_context * spec.kv_bytes_per_token, open_runner)
  worker.load_range(spec.address)
  return worker

class InProcessCoordinator:
  def __init__(self, workers: tuple[StageWorker, ...]):
    if not workers or workers[0].spec.input_kind != "tokens" or workers[-1].spec.output_kind != "logits":
      raise ValueError("a route must start with token input and end with logits output")
    for left, right in zip(workers, workers[1:]):
      if left.spec.end_block != right.spec.start_block or left.spec.output_kind != right.spec.input_kind:
        raise ValueError("route stages must be adjacent and have matching payload types")
    self.workers = workers
    self.max_context = min(worker.spec.max_context for worker in workers)

  def generate(self, token_ids: tuple[int, ...], max_new_tokens: int, *, on_event: Callable[[StageEvent], None] | None = None,
               stop_token_id: int | None = None, request_id: str | None = None) -> Iterator[int]:
    """Yield committed greedy tokens. Close a partially consumed iterator to cancel."""
    if not token_ids or max_new_tokens < 1:
      raise ValueError("generation requires a prompt and a positive output budget")
    context = len(token_ids) + max_new_tokens - 1
    if context > self.max_context:
      raise ValueError(f"request needs {context} KV positions, above the {self.max_context}-token limit")
    vocab_size = self.workers[0].spec.vocab_size
    if any(type(token) is not int or not 0 <= token < vocab_size for token in token_ids):
      raise ValueError("prompt token ID outside the vocabulary")

    deadline = monotonic_ns() + 240_000_000_000
    request_id, session_id = request_id or uuid4().hex, uuid4().hex
    refs = [SessionRef(worker.spec.address, worker.health().worker_instance, request_id, session_id, 0) for worker in self.workers]
    route = [(worker, OpenSession(ref, 1, context, deadline)) for worker, ref in zip(self.workers, refs)]
    history = list(token_ids)
    position = 0
    with reserve_route(route):
      for index in range(max_new_tokens):
        operation = "prefill" if index == 0 else "decode"
        incoming = history[position:]
        expected_position = position + len(incoming)
        payload = Payload("int32", (1, len(incoming)), pack(f"<{len(incoming)}i", *incoming))
        for worker, ref in zip(self.workers, refs):
          start = monotonic_ns()
          result = worker.step(Step(ref, index, position, operation, payload, deadline))
          elapsed_ms = (monotonic_ns() - start) / 1_000_000
          if (result.ref, result.index, result.next_position) != (ref, index, expected_position):
            raise StageError("INVALID_STEP_RESULT", "worker returned a result for a different session or position")
          payload = result.payload
          if on_event is not None:
            on_event(StageEvent(operation, ref.stage.range_id, index, position, expected_position, payload.shape, elapsed_ms))
        position = expected_position
        token = int(_tensor(payload).argmax(-1).item())
        history.append(token)
        yield token
        if token == stop_token_id:
          return

def cpu_specs(manifest: dict, manifest_digest: str, shard_count: int | None = None,
              boundaries: tuple[int, ...] | None = None) -> tuple[StageSpec, ...]:
  """Build contiguous stage ranges from the verified model profile."""
  if byteorder != "little":
    raise RuntimeError("the local CPU tensor adapter requires little-endian encoding")
  arch, proof = manifest["architecture"], manifest["proof"]
  stages = proof["ranges"]
  block_count = arch["block_count"]
  if boundaries is not None and shard_count is not None:
    raise ValueError("pass either a shard count or explicit stage boundaries")
  if boundaries is not None:
    if len(boundaries) < 2 or any(type(boundary) is not int for boundary in boundaries):
      raise ValueError("explicit stage boundaries must contain at least two integer block positions")
    ranges = [(start, end, f"range-{index:02d}") for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]))]
  elif shard_count is not None and (type(shard_count) is not int or not 1 <= shard_count <= block_count):
    raise ValueError(f"shard count must be between 1 and {block_count}")
  elif shard_count is None or shard_count == len(stages):
    ranges = [(stage["start_block"], stage["end_block_exclusive"], stage["id"]) for stage in stages]
  else:
    boundaries = tuple(index * block_count // shard_count for index in range(shard_count + 1))
    ranges = [(start, end, f"layer-{index:02d}") for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]))]
  if not ranges or ranges[0][0] != 0 or ranges[-1][1] != block_count:
    raise ValueError("worker ranges must cover every model block")
  if any(start >= end or end != following_start for (start, end, _), (following_start, _, _) in zip(ranges, ranges[1:])):
    raise ValueError("worker ranges must be adjacent and nonempty")

  def spec(index: int) -> StageSpec:
    start, end, range_id = ranges[index]
    kv_bytes_per_token = 2 * arch["kv_heads"] * arch["head_dim"] * 2  # FP16 key and value tensors
    return StageSpec(
      StageAddress(manifest["worker_protocol_version"], manifest_digest, range_id), start, end,
      "tokens" if index == 0 else "hidden", "logits" if index == len(ranges) - 1 else "hidden", arch["hidden_size"],
      manifest["tokenizer"]["vocab_size"], proof["max_context"], (end - start) * kv_bytes_per_token, "float32",
    )

  return tuple(spec(index) for index in range(len(ranges)))

def load_cpu_route(gguf: Path, manifest: dict, manifest_digest: str) -> InProcessCoordinator:
  """Load the manifest's CPU ranges from an artifact already verified by the caller."""
  specs = cpu_specs(manifest, manifest_digest)
  boundaries = (specs[0].start_block, *(spec.end_block for spec in specs))
  model_ranges = load_ranges(gguf, boundaries, specs[0].max_context)
  workers = tuple(_stage_worker(model_range, spec) for model_range, spec in zip(model_ranges, specs))
  return InProcessCoordinator(workers)
