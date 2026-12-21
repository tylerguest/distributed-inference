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

def _tensor(payload: Payload) -> Tensor:
  dtype = {"int32": dtypes.int32, "float32": dtypes.float32}[payload.dtype]
  return Tensor(payload.data, dtype=dtype, device="CPU").reshape(payload.shape)

def _cpu_worker(model: ModelRange, spec: StageSpec) -> StageWorker:
  def open_runner(opened: OpenSession) -> Callable[[Step], Payload]:
    session = model.new_session(opened.max_context)

    def run(step: Step) -> Payload:
      output = session(_tensor(step.payload), step.position).cast(dtypes.float32)
      return Payload("float32", output.shape, output.data().tobytes())

    return run

  worker = StageWorker(spec, spec.max_context * spec.kv_bytes_per_token, open_runner)
  worker.load_range(spec.address)
  return worker

class InProcessCoordinator:
  def __init__(self, workers: tuple[StageWorker, StageWorker]):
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

def cpu_specs(manifest: dict, manifest_digest: str) -> tuple[StageSpec, StageSpec]:
  """Build the fixed two-range route from the verified manifest."""
  if byteorder != "little":
    raise RuntimeError("the local CPU tensor adapter requires little-endian encoding")
  arch, proof = manifest["architecture"], manifest["proof"]
  stages = proof["ranges"]
  if len(stages) != 2 or stages[0]["end_block_exclusive"] != stages[1]["start_block"]:
    raise ValueError("the coordinator requires two adjacent ranges")
  boundaries = (stages[0]["start_block"], stages[1]["start_block"], stages[1]["end_block_exclusive"])
  def spec(index: int) -> StageSpec:
    start, end = boundaries[index:index + 2]
    kv_bytes_per_token = 2 * arch["kv_heads"] * arch["head_dim"] * 2  # FP16 key and value tensors
    return StageSpec(
      StageAddress(manifest["worker_protocol_version"], manifest_digest, stages[index]["id"]), start, end,
      "tokens" if index == 0 else "hidden", "hidden" if index == 0 else "logits", arch["hidden_size"],
      manifest["tokenizer"]["vocab_size"], proof["max_context"], (end - start) * kv_bytes_per_token, "float32",
    )

  return spec(0), spec(1)

def load_cpu_route(gguf: Path, manifest: dict, manifest_digest: str) -> InProcessCoordinator:
  """Load both ranges from a manifest and artifact already verified by the caller."""
  first_spec, final_spec = cpu_specs(manifest, manifest_digest)
  first, final = load_ranges(gguf, (first_spec.start_block, first_spec.end_block, final_spec.end_block), first_spec.max_context)
  return InProcessCoordinator((_cpu_worker(first, first_spec), _cpu_worker(final, final_spec)))
