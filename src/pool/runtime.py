"""Load SmolLM2 ranges and run sessions through the stage protocol."""

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from struct import pack
from sys import byteorder
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from tinygrad import Tensor, TinyJit, UOp, dtypes, nn
from tinygrad.helpers import getenv
from tinygrad.llm.gguf import gguf_parse, gguf_shard
from tinygrad.llm.model import Linear, Transformer, TransformerBlock, TransformerConfig

from pool.protocol import (
  ITEM_BYTES, OpenSession, Payload, SessionRef, StageAddress, StageError, StageSpec, StageTiming, StageWorker, Step,
  StepCall, reserve_route,
)

WeightEntry = tuple[Tensor, tuple[int, ...], int]

class ModelRange:
  """One contiguous range with its own weights and one session's KV state."""

  def __init__(self, config: TransformerConfig, entries: dict[str, WeightEntry], start: int, end: int, device: str = "CPU"):
    self.block_range = (start, end)
    self.config = config
    self.device = device
    self.blk = [TransformerBlock(config) for _ in range(start, end)]
    if start == 0:
      self.token_embd = nn.Embedding(config.vocab_size, config.dim)
    if end == config.num_blocks:
      self.output_norm = nn.RMSNorm(config.dim, config.norm_eps)
      self.output = Linear(config.dim, config.vocab_size, bias=False)

    # Resolve the tied head before selecting packed bytes. Both endpoints load the shared tensor for their own operation.
    sources = {name: name for name in nn.state.get_state_dict(self)}
    for name in sources:
      if name.startswith("blk."):
        _, index, suffix = name.split(".", 2)
        sources[name] = f"blk.{start + int(index)}.{suffix}"
      elif name == "output.weight" and name not in entries:
        sources[name] = "token_embd.weight"
    selected = {name: entries[name] for name in sources.values()}
    self.stored_weight_bytes = sum(entry[0].shape[0] for entry in selected.values())
    decoded = gguf_shard(selected, ("CPU",))
    decoded = {name: (weight.cast(dtypes.half) if getenv("HALF", 1) else weight).to(device)
               for name, weight in decoded.items()}
    nn.state.load_state_dict(self, {name: decoded[source] for name, source in sources.items()}, verbose=False, realize=False)
    self.position = 0
    self.batch_size = None
    self.prefill_jit = TinyJit(self._forward)
    self.decode_jit = TinyJit(self._forward)

  def _forward(self, stage_input: Tensor, start_pos: UOp) -> Tensor:
    first = self.block_range[0] == 0
    x = self.token_embd(stage_input).float() if first else stage_input
    for block in self.blk:
      x, _, _ = block(x, (start_pos,))
    if self.block_range[1] == self.config.num_blocks:
      x = self.output(self.output_norm(x[:, -1:]))[:, -1]
    return x

  def new_session(self, max_context: int) -> "ModelRange":
    """Clone the pristine block objects and share their read-only weight modules."""
    if self.position or not 0 < max_context <= self.config.max_context:
      raise ValueError("a new session requires a pristine range and a supported context")
    session = copy(self)
    session.config = replace(self.config, max_context=max_context)
    session.blk = [copy(block) for block in self.blk]
    for block in session.blk:
      block.config = session.config
    # TinyJit captures each session's KV buffers, so its wrappers cannot be shared between sessions.
    session.prefill_jit = TinyJit(session._forward)
    session.decode_jit = TinyJit(session._forward)
    return session

  def reset_for_reuse(self) -> None:
    """Start a fresh sequence while keeping this range's captured decode graph and KV buffers."""
    self.position = 0
    self.batch_size = None
    self.prefill_jit = TinyJit(self._forward)

  def __call__(self, stage_input: Tensor, start_pos: int) -> Tensor:
    first = self.block_range[0] == 0
    if stage_input.device != self.device or stage_input.ndim != (2 if first else 3):
      raise ValueError(f"expected {self.device} token IDs [B,T] or hidden states [B,T,D] for this range")
    if first and stage_input.dtype != dtypes.int32:
      raise ValueError("the embedding range requires int32 token IDs")
    if not first and (stage_input.shape[-1] != self.config.dim or stage_input.dtype != dtypes.float32):
      raise ValueError("this range requires float32 hidden states with the model's hidden width")
    batch, length = stage_input.shape[:2]
    if not batch or (self.batch_size is not None and self.batch_size != batch):
      raise ValueError("the range uses a fixed nonempty batch for its session")
    if start_pos != self.position or not 0 < length <= self.config.max_context - start_pos:
      raise ValueError(f"expected position {self.position} and input within the context limit")
    position = UOp.variable("start_pos_0", 0, self.config.max_context - 1).bind(start_pos)
    runner = self.prefill_jit if length != 1 else self.decode_jit
    x = runner(stage_input.contiguous(), position).cast(dtypes.float32)
    x.realize()  # Apply this range's cache writes before handing off its output.
    self.position += length
    self.batch_size = batch
    return x

def _checkpoint(gguf: Path, max_context: int) -> tuple[TransformerConfig, dict[str, WeightEntry]]:
  kv, entries = gguf_parse(gguf)
  if kv.get("general.architecture") != "llama" or kv.get("general.basename") != "smollm2":
    raise ValueError("the selective loader supports the pinned SmolLM2 architecture")
  if not 0 < max_context <= kv["llama.context_length"]:
    raise ValueError("max context must fit the model context limit")
  dim, heads = kv["llama.embedding_length"], kv["llama.attention.head_count"]
  head_dim = dim // heads
  config = TransformerConfig(
    num_blocks=kv["llama.block_count"], dim=dim, hidden_dim=kv["llama.feed_forward_length"], n_heads=heads,
    n_kv_heads=kv["llama.attention.head_count_kv"], norm_eps=kv["llama.attention.layer_norm_rms_epsilon"],
    vocab_size=len(kv["tokenizer.ggml.tokens"]), head_dim=head_dim, v_head_dim=head_dim, rope_theta=kv["llama.rope.freq_base"],
    rope_dim=kv["llama.rope.dimension_count"], rope_interleave=True, max_context=max_context,
  )
  return config, entries

def load_range(gguf: Path, start: int, end: int, max_context: int, device: str = "CPU") -> ModelRange:
  config, entries = _checkpoint(gguf, max_context)
  if not 0 <= start < end <= config.num_blocks:
    raise ValueError("invalid block range")
  return ModelRange(config, entries, start, end, device)

def load_ranges(gguf: Path, boundaries: tuple[int, ...], max_context: int, device: str = "CPU") -> list[ModelRange]:
  config, entries = _checkpoint(gguf, max_context)
  if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != config.num_blocks:
    raise ValueError("range boundaries must cover the whole model")
  if any(start >= end for start, end in zip(boundaries, boundaries[1:])):
    raise ValueError("range boundaries must be strictly increasing")
  return [ModelRange(config, entries, start, end, device) for start, end in zip(boundaries, boundaries[1:])]

def load_reference(gguf: Path, max_context: int) -> Callable[[Tensor, int], Tensor]:
  model, _ = Transformer.from_gguf(gguf, max_context=max_context, realize=False)

  def logits(tokens: Tensor, start_pos: int) -> Tensor:
    # Match the stock full-model symbolic position path, stopping before temperature and sampling.
    position = UOp.variable("start_pos_0", 0, model.max_context - 1).bind(start_pos)
    hidden = model.token_embd(tokens).float()
    for block in model.blk:
      hidden, _, _ = block(hidden, (position,), tokens=tokens)
    return model.output(model.output_norm(hidden[:, -1:]))[:, -1].realize()

  return logits

@dataclass(frozen=True)
class StageEvent:
  operation: str
  range_id: str
  step: int
  position: int
  next_position: int
  output_shape: tuple[int, ...]
  elapsed_ms: float
  scope: str = "stage"
  stage_timings: tuple[StageTiming, ...] = ()

def _tensor(payload: Payload, device: str = "CPU") -> Tensor:
  dtype = {"int32": dtypes.int32, "float16": dtypes.half, "float32": dtypes.float32}[payload.dtype]
  return Tensor(payload.data, dtype=dtype, device=device).reshape(payload.shape)

class _RangeRunner:
  def __init__(self, session: ModelRange, key: tuple[int, int]):
    self.session, self.key = session, key

  def __call__(self, step: Step) -> Payload:
    output = self.session(_tensor(step.payload, self.session.device), step.position).cast(dtypes.float32)
    return Payload("float32", output.shape, output.data().tobytes())

def _stage_worker(model: ModelRange, spec: StageSpec) -> StageWorker:
  idle_lock = Lock()
  idle: tuple[tuple[int, int], ModelRange] | None = None

  def open_runner(opened: OpenSession) -> Callable[[Step], Payload]:
    nonlocal idle
    key = (opened.batch_size, opened.max_context)
    with idle_lock:
      if idle is not None and idle[0] == key:
        session = idle[1]
        idle = None
      else:
        idle = None
        session = model.new_session(opened.max_context)
    return _RangeRunner(session, key)

  def release_runner(runner: Callable[[Step], Payload], reusable: bool) -> None:
    nonlocal idle
    if not reusable or not isinstance(runner, _RangeRunner):
      return
    runner.session.reset_for_reuse()
    with idle_lock:
      if idle is None or idle[0] != runner.key:
        idle = (runner.key, runner.session)

  worker = StageWorker(spec, spec.max_context * spec.kv_bytes_per_token, open_runner,
                       release_runner=release_runner)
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
    refs = []
    for worker in self.workers:
      session_instance = getattr(worker, "session_instance", None)
      instance = session_instance() if callable(session_instance) else worker.health().worker_instance
      refs.append(SessionRef(worker.spec.address, instance, request_id, session_id, 0))
    route = [(worker, OpenSession(ref, 1, context, deadline)) for worker, ref in zip(self.workers, refs)]
    history = list(token_ids)
    position = 0
    direct_pipeline = all(callable(getattr(worker, "forward_step", None)) for worker in self.workers)
    with reserve_route(route):
      for index in range(max_new_tokens):
        operation = "prefill" if index == 0 else "decode"
        incoming = history[position:]
        expected_position = position + len(incoming)
        payload = Payload("int32", (1, len(incoming)), pack(f"<{len(incoming)}i", *incoming))
        if direct_pipeline:
          start = monotonic_ns()
          hops = tuple((worker.endpoint, StepCall(ref, index, position, operation, deadline))
                       for worker, ref in zip(self.workers[1:], refs[1:]))
          result = self.workers[0].forward_step(Step(refs[0], index, position, operation, payload, deadline), hops)
          elapsed_ms = (monotonic_ns() - start) / 1_000_000
          if (result.ref, result.index, result.next_position) != (refs[-1], index, expected_position):
            raise StageError("INVALID_STEP_RESULT", "worker returned a result for a different session or position")
          payload = result.payload
          if on_event is not None:
            on_event(StageEvent(operation, refs[-1].stage.range_id, index, position, expected_position,
                                payload.shape, elapsed_ms, "route", result.stage_timings))
        else:
          for worker, ref in zip(self.workers, refs):
            start = monotonic_ns()
            result = worker.step(Step(ref, index, position, operation, payload, deadline))
            elapsed_ms = (monotonic_ns() - start) / 1_000_000
            if (result.ref, result.index, result.next_position) != (ref, index, expected_position):
              raise StageError("INVALID_STEP_RESULT", "worker returned a result for a different session or position")
            payload = result.payload
            if on_event is not None:
              on_event(StageEvent(operation, ref.stage.range_id, index, position, expected_position, payload.shape, elapsed_ms))
        final_spec = self.workers[-1].spec
        item_bytes = ITEM_BYTES.get(payload.dtype) if isinstance(payload, Payload) and isinstance(payload.dtype, str) else None
        if (not isinstance(payload, Payload) or payload.dtype != final_spec.activation_dtype or not isinstance(payload.shape, tuple)
            or payload.shape != (1, final_spec.vocab_size) or item_bytes is None or not isinstance(payload.data, bytes)
            or len(payload.data) != final_spec.vocab_size * item_bytes):
          raise StageError("INVALID_STEP_RESULT", "final worker returned logits with an invalid dtype, shape, or byte count")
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
  else:
    if shard_count is not None and (type(shard_count) is not int or not 1 <= shard_count <= block_count):
      raise ValueError(f"shard count must be between 1 and {block_count}")
    if shard_count is None or shard_count == len(stages):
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
