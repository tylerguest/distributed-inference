"""Version 1 message types and the local stage session state machine."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod
from struct import iter_unpack, pack
from threading import Lock
from time import monotonic_ns
from typing import Literal
from uuid import uuid4

PROTOCOL_VERSION = 1
ITEM_BYTES = {"int32": 4, "float16": 2, "float32": 4}
MAX_SESSION_NS = 300_000_000_000

class StageError(Exception):
  def __init__(self, code: str, message: str):
    super().__init__(message)
    self.code = code

@dataclass(frozen=True)
class StageAddress:
  version: int
  manifest_digest: str
  range_id: str

@dataclass(frozen=True)
class NodeEndpoint:
  host: str
  port: int
  node_id: str

  def __post_init__(self) -> None:
    if (not isinstance(self.host, str) or not self.host or type(self.port) is not int or not 0 < self.port < 65536 or
        not isinstance(self.node_id, str) or not self.node_id):
      raise ValueError("a node endpoint needs a host, valid port, and node ID")

@dataclass(frozen=True)
class StageSpec:
  address: StageAddress
  start_block: int
  end_block: int
  input_kind: Literal["tokens", "hidden"]
  output_kind: Literal["hidden", "logits"]
  hidden_size: int
  vocab_size: int
  max_context: int
  kv_bytes_per_token: int  # per sequence in the batch, for this range
  activation_dtype: Literal["float16", "float32"] = "float16"

@dataclass(frozen=True)
class SessionRef:
  stage: StageAddress
  worker_instance: str
  request_id: str
  session_id: str
  route_epoch: int

@dataclass(frozen=True)
class OpenSession:
  ref: SessionRef
  batch_size: int
  max_context: int
  expires_ns: int

@dataclass(frozen=True)
class Payload:
  dtype: Literal["int32", "float16", "float32"]
  shape: tuple[int, ...]
  data: bytes  # contiguous row-major, little-endian

@dataclass(frozen=True)
class Step:
  ref: SessionRef
  index: int
  position: int
  operation: Literal["prefill", "decode"]
  payload: Payload
  deadline_ns: int

@dataclass(frozen=True)
class StepCall:
  ref: SessionRef
  index: int
  position: int
  operation: Literal["prefill", "decode"]
  deadline_ns: int

@dataclass(frozen=True)
class StageTiming:
  node_id: str
  range_id: str
  service_ms: float
  downstream_rtt_ms: float
  input_bytes: int
  output_bytes: int
  downstream_connect_ms: float = 0.0
  downstream_send_ms: float = 0.0
  downstream_receive_ms: float = 0.0

@dataclass(frozen=True)
class StepResult:
  ref: SessionRef
  index: int
  next_position: int
  payload: Payload
  replayed: bool = False
  stage_timings: tuple[StageTiming, ...] = ()

@dataclass(frozen=True)
class WorkerHealth:
  worker_instance: str
  loaded: bool
  reserved_kv_bytes: int
  free_kv_bytes: int
  active_sessions: int

@dataclass
class _Session:
  opened: OpenSession
  reserved: int
  runner: Callable[[Step], Payload] | None
  closed: bool = False
  last: tuple[Step, StepResult] | None = None

class StageWorker:
  """Keep protocol ordering and replay state separate from the range executor."""

  def __init__(self, spec: StageSpec, kv_capacity: int, make_runner: Callable[[OpenSession], Callable[[Step], Payload]],
               clock_ns: Callable[[], int] = monotonic_ns,
               release_runner: Callable[[Callable[[Step], Payload], bool], None] | None = None):
    self.spec, self.kv_capacity, self._clock = spec, kv_capacity, clock_ns
    self._make_runner = make_runner
    self._release_runner = release_runner
    self._instance = uuid4().hex
    self._loaded = False
    self._reserved = 0
    self._sessions: dict[str, _Session] = {}
    self._lock = Lock()

  def _check_address(self, address: StageAddress) -> None:
    if address.version != PROTOCOL_VERSION:
      raise StageError("INCOMPATIBLE_VERSION", f"expected protocol {PROTOCOL_VERSION}")
    if address != self.spec.address:
      raise StageError("WRONG_STAGE", "manifest or range differs")

  def _check_ref(self, ref: SessionRef) -> _Session | None:
    self._check_address(ref.stage)
    if ref.worker_instance != self._instance:
      raise StageError("WORKER_CHANGED", "open a fresh session against the current worker")
    session = self._sessions.get(ref.session_id)
    if session is not None and session.opened.ref != ref:
      raise StageError("STALE_SESSION", "request ID or route epoch differs")
    return session

  def _expire(self, now: int) -> None:
    for key in [key for key, session in self._sessions.items() if session.opened.expires_ns <= now]:
      session = self._sessions.pop(key)
      if not session.closed:
        self._release(session, reusable=True)

  def health(self) -> WorkerHealth:
    with self._lock:
      self._expire(self._clock())
      return WorkerHealth(self._instance, self._loaded, self._reserved, self.kv_capacity - self._reserved,
                          sum(not session.closed for session in self._sessions.values()))

  def load_range(self, address: StageAddress) -> None:
    with self._lock:
      self._check_address(address)
      self._loaded = True

  def open_session(self, opened: OpenSession) -> bool:
    with self._lock:
      now = self._clock()
      self._expire(now)
      session = self._check_ref(opened.ref)
      if not self._loaded:
        raise StageError("RANGE_NOT_LOADED", "load the range before opening a session")
      if not now < opened.expires_ns <= now + MAX_SESSION_NS:
        raise StageError("INVALID_DEADLINE", "session must expire within the next five minutes")
      if session is not None:
        if session.closed:
          raise StageError("SESSION_CLOSED", "use a fresh session ID")
        if session.opened != opened:
          raise StageError("CONFLICTING_OPEN", "session already has different parameters")
        return False
      if not opened.ref.request_id or not opened.ref.session_id or opened.ref.route_epoch < 0:
        raise StageError("INVALID_SESSION", "request ID, session ID, and nonnegative route epoch are required")
      if opened.batch_size <= 0 or not 0 < opened.max_context <= self.spec.max_context:
        raise StageError("INVALID_RESERVATION", "invalid batch size or context")
      reserved = opened.batch_size * opened.max_context * self.spec.kv_bytes_per_token
      if reserved > self.kv_capacity - self._reserved:
        raise StageError("NO_CAPACITY", f"need {reserved} bytes of KV space; {self.kv_capacity - self._reserved} available")
      self._sessions[opened.ref.session_id] = _Session(opened, reserved, self._make_runner(opened))
      self._reserved += reserved
      return True

  def _check_payload(self, opened: OpenSession, request: Step) -> int:
    payload = request.payload
    shape = payload.shape
    if len(shape) < 2 or not 0 < shape[1] <= opened.max_context - request.position:
      raise StageError("INVALID_PAYLOAD", "invalid token count or context limit exceeded")
    tokens = shape[1]
    expected_shape = (opened.batch_size, tokens)
    expected_dtype = "int32"
    if self.spec.input_kind == "hidden":
      expected_shape += (self.spec.hidden_size,)
      expected_dtype = self.spec.activation_dtype
    if payload.dtype != expected_dtype or shape != expected_shape or len(payload.data) != prod(shape) * ITEM_BYTES[expected_dtype]:
      raise StageError("INVALID_PAYLOAD", f"expected {expected_dtype} with shape {expected_shape} and a matching byte count")
    if expected_dtype == "int32" and any(not 0 <= token < self.spec.vocab_size for token, in iter_unpack("<i", payload.data)):
      raise StageError("INVALID_PAYLOAD", "token ID outside the vocabulary")
    if request.operation == "decode" and tokens != 1:
      raise StageError("INVALID_PAYLOAD", "decode consumes exactly one token per sequence")
    return tokens

  def step(self, request: Step) -> StepResult:
    # Serialize executor calls and reply-cache writes. A failed executor loses its KV state.
    with self._lock:
      now = self._clock()
      self._expire(now)
      session = self._check_ref(request.ref)
      if session is None or session.closed:
        raise StageError("SESSION_UNAVAILABLE", "worker has no active KV state for this session")
      if not now < request.deadline_ns <= session.opened.expires_ns:
        raise StageError("INVALID_DEADLINE", "step deadline must be in the active lease")
      latest = session.last
      next_index, position = (0, 0) if latest is None else (latest[1].index + 1, latest[1].next_position)
      if request.index < 0:
        raise StageError("STEP_OUT_OF_ORDER", f"expected step {next_index}")
      if request.index < next_index:
        if latest is None or request.index != latest[1].index:
          raise StageError("REPLAY_EXPIRED", "only the latest result is retained")
        prior_request, prior_result = latest
        if replace(request, deadline_ns=prior_request.deadline_ns) != prior_request:
          raise StageError("CONFLICTING_RETRY", "step ID was already applied with different input")
        return replace(prior_result, replayed=True)
      if request.index != next_index:
        raise StageError("STEP_OUT_OF_ORDER", f"expected step {next_index}")
      if request.position != position:
        raise StageError("POSITION_MISMATCH", f"expected position {position}")
      expected_operation = "prefill" if next_index == 0 else "decode"
      if request.operation != expected_operation:
        raise StageError("WRONG_OPERATION", f"expected {expected_operation}")
      tokens = self._check_payload(session.opened, request)
      batch = session.opened.batch_size
      shape = (batch, self.spec.vocab_size) if self.spec.output_kind == "logits" else (batch, tokens, self.spec.hidden_size)
      end = position + tokens
      assert session.runner is not None
      try:
        payload = session.runner(request)
        dtype = self.spec.activation_dtype
        if payload.dtype != dtype or payload.shape != shape or len(payload.data) != prod(shape) * ITEM_BYTES[dtype]:
          raise StageError("INVALID_OUTPUT", "executor output does not match the stage spec")
      except BaseException:
        self._release(session, reusable=False)
        raise
      result = StepResult(request.ref, request.index, end, payload)
      session.last = (request, result)
      return result

  def _release(self, session: _Session, reusable: bool = True) -> None:
    runner = session.runner
    self._reserved -= session.reserved
    session.closed = True
    session.last = session.runner = None
    if runner is not None and self._release_runner is not None:
      self._release_runner(runner, reusable)

  def close_session(self, ref: SessionRef) -> None:
    with self._lock:
      self._expire(self._clock())
      session = self._check_ref(ref)
      if session is None or session.closed:
        return
      self._release(session)

  def cancel_session(self, ref: SessionRef) -> None:
    self.close_session(ref)

class FakeWorker(StageWorker):
  """Exercise the protocol without loading model weights."""

  def __init__(self, spec: StageSpec, kv_capacity: int, clock_ns: Callable[[], int] = monotonic_ns):
    def make_runner(opened: OpenSession) -> Callable[[Step], Payload]:
      def run(request: Step) -> Payload:
        batch, tokens = request.payload.shape[:2]
        shape = (batch, spec.vocab_size) if spec.output_kind == "logits" else (batch, tokens, spec.hidden_size)
        dtype = spec.activation_dtype
        value = pack("<e" if dtype == "float16" else "<f", (request.position + tokens) % 256)
        return Payload(dtype, shape, value * prod(shape))
      return run
    super().__init__(spec, kv_capacity, make_runner, clock_ns)

@contextmanager
def reserve_route(route: Iterable[tuple[StageWorker, OpenSession]]) -> Iterator[None]:
  """Release reservations on partial failure and when the route exits."""
  opened = []

  def release_all() -> list[Exception]:
    errors = []
    for worker, ref in reversed(opened):
      try:
        worker.close_session(ref)
      except Exception as error:
        errors.append(error)
    return errors

  try:
    for worker, request in route:
      if not worker.open_session(request):
        raise StageError("SESSION_ALREADY_OPEN", "route reservation is owned by another context")
      opened.append((worker, request.ref))
    yield
  except BaseException:
    release_all()
    raise
  else:
    errors = release_all()
    if errors:
      raise StageError("SESSION_CLEANUP_FAILED", f"could not close {len(errors)} route worker session(s)") from errors[0]
