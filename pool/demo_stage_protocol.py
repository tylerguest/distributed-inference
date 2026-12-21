"""Trace the two-range protocol with fake workers and a simulated lost reply."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from struct import pack, unpack_from
from time import monotonic_ns

from pool.stage_protocol import (
  PROTOCOL_VERSION, FakeWorker, OpenSession, Payload, SessionRef, StageAddress, StageError, StageSpec, Step, StepResult, reserve_route,
)

MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "smollm2-135m-instruct-q8_0.json"

def expect_error(label: str, code: str, run: Callable[[], object]) -> None:
  try:
    run()
  except StageError as exc:
    if exc.code != code:
      raise
    print(f"{label:<25} rejected [{exc.code}] {exc}")
    return
  raise RuntimeError(f"{label}: expected {code}")

def tokens(*ids: int) -> Payload:
  return Payload("int32", (1, len(ids)), pack(f"<{len(ids)}i", *ids))

def show_result(label: str, result: StepResult, previous_position: int) -> None:
  state = "cached reply" if result.replayed else "applied"
  example = unpack_from("<e", result.payload.data)[0]
  print(f"{label:<25} {state}, step={result.index}, position={previous_position}->{result.next_position}")
  print(f"{'':25} {result.payload.dtype} {result.payload.shape} ({len(result.payload.data)} bytes), first value={example:g}")

def nested_reservation(worker: FakeWorker, opened: OpenSession) -> None:
  with reserve_route([(worker, opened)]):
    pass

def main() -> int:
  manifest_bytes = MANIFEST.read_bytes()
  manifest = json.loads(manifest_bytes)
  digest = hashlib.sha256(manifest_bytes).hexdigest()
  version = manifest["worker_protocol_version"]
  arch, proof = manifest["architecture"], manifest["proof"]
  specs = []
  for stage in proof["ranges"]:
    start, end = stage["start_block"], stage["end_block_exclusive"]
    specs.append(StageSpec(StageAddress(version, digest, stage["id"]), start, end, "tokens" if start == 0 else "hidden",
                           "logits" if end == arch["block_count"] else "hidden", arch["hidden_size"],
                           manifest["tokenizer"]["vocab_size"], proof["max_context"], (end - start) * 2 * arch["kv_heads"] * arch["head_dim"] * 2))
  first_spec, final_spec = specs
  first, final = (FakeWorker(spec, kv_capacity=proof["max_context"] * spec.kv_bytes_per_token) for spec in specs)
  print(f"Pool stage protocol v{version} | {manifest['model_id']} | fake workers")
  print(f"Manifest {digest[:12]} | ranges [{first_spec.start_block}, {first_spec.end_block}) and [{final_spec.start_block}, {final_spec.end_block})")
  print("Workers emit synthetic values. A position advances only when a step is applied.\n")

  expect_error("wrong protocol", "INCOMPATIBLE_VERSION", lambda: first.load_range(replace(first_spec.address, version=PROTOCOL_VERSION + 1)))
  first.load_range(first_spec.address)
  final.load_range(final_spec.address)
  deadline = monotonic_ns() + 30_000_000_000
  first_ref = SessionRef(first_spec.address, first.health().worker_instance, "request-1", "session-1", 1)
  final_ref = replace(first_ref, stage=final_spec.address, worker_instance=final.health().worker_instance)
  first_open, final_open = OpenSession(first_ref, 1, 8, deadline), OpenSession(final_ref, 1, 8, deadline)

  def fail_route() -> None:
    with reserve_route([(first, first_open), (final, replace(final_open, batch_size=129))]):
      raise RuntimeError("route unexpectedly opened")

  expect_error("partial route setup", "NO_CAPACITY", fail_route)
  if first.health().reserved_kv_bytes != 0:
    raise RuntimeError("partial route retained a KV reservation")
  print("                          first range reservation rolled back")
  first_open = replace(first_open, ref=replace(first_ref, session_id="session-2"))
  final_open = replace(final_open, ref=replace(final_ref, session_id="session-2"))

  with reserve_route([(first, first_open), (final, final_open)]):
    first_ref, final_ref = first_open.ref, final_open.ref
    first.open_session(first_open)
    if first.health().active_sessions != 1 or first.health().reserved_kv_bytes != 8 * first_spec.kv_bytes_per_token:
      raise RuntimeError("opening the same session again reserved extra capacity")
    print(f"{'open route and retry':25} one session per range, {first.health().reserved_kv_bytes:,} KV bytes reserved on first")
    expect_error("overlapping route", "SESSION_ALREADY_OPEN", lambda: nested_reservation(first, first_open))
    if first.health().reserved_kv_bytes == 0 or final.health().reserved_kv_bytes == 0:
      raise RuntimeError("overlapping route released a session owned by the active route")
    print(f"{'original route remains open':25} {first.health().active_sessions} active session")
    prefill = Step(first_ref, 0, 0, "prefill", tokens(1, 4, 9), deadline)
    expect_error("skip step zero", "STEP_OUT_OF_ORDER", lambda: first.step(replace(prefill, index=1)))
    expect_error("decode before prefill", "WRONG_OPERATION", lambda: first.step(replace(prefill, operation="decode")))
    activation = first.step(prefill)
    show_result("first range prefill", activation, 0)
    show_result("final range prefill", final.step(replace(prefill, ref=final_ref, payload=activation.payload)), 0)

    decode = Step(first_ref, 1, 3, "decode", tokens(7), deadline)
    expect_error("wrong position", "POSITION_MISMATCH", lambda: first.step(replace(decode, position=2)))
    expect_error("old route epoch", "STALE_SESSION", lambda: first.step(replace(decode, ref=replace(first_ref, route_epoch=0))))
    expect_error("expired step", "INVALID_DEADLINE", lambda: first.step(replace(decode, deadline_ns=0)))
    expect_error("bad tensor byte count", "INVALID_PAYLOAD", lambda: first.step(replace(decode, payload=Payload("int32", (1, 1), b""))))
    expected = first.step(decode)
    print(f"{'first range decode':25} applied step=1, position=3->{expected.next_position}, simulated reply loss")
    retry = first.step(replace(decode, deadline_ns=deadline - 1))
    if not retry.replayed or replace(retry, replayed=False) != expected:
      raise RuntimeError("retry did not return the original result")
    show_result("retry same step", retry, retry.next_position)
    expect_error("retry changed token", "CONFLICTING_RETRY", lambda: first.step(replace(decode, payload=tokens(8))))
    expect_error("retry older step", "REPLAY_EXPIRED", lambda: first.step(prefill))
    show_result("final range decode", final.step(replace(decode, ref=final_ref, payload=retry.payload)), 3)
    show_result("next decode", first.step(replace(decode, index=2, position=4, payload=tokens(6))), 4)

    first.cancel_session(first_ref)
    expect_error("retry after cancel", "SESSION_UNAVAILABLE", lambda: first.step(decode))
  if first.health().reserved_kv_bytes or final.health().reserved_kv_bytes:
    raise RuntimeError("route exit retained a KV reservation")
  print(f"{'close route':25} 0 KV bytes reserved on both workers")

  now = 0
  restarted = FakeWorker(first_spec, first_spec.kv_bytes_per_token, clock_ns=lambda: now)
  restarted.load_range(first_spec.address)
  expect_error("retry after restart", "WORKER_CHANGED", lambda: restarted.step(decode))
  new_ref = replace(first_ref, worker_instance=restarted.health().worker_instance, session_id="session-3", route_epoch=2)
  restarted.open_session(OpenSession(new_ref, batch_size=1, max_context=1, expires_ns=10))
  now = 10
  if restarted.health().reserved_kv_bytes != 0:
    raise RuntimeError("lease expiry retained KV capacity")
  print(f"{'session lease expired':25} 0 KV bytes reserved")
  print("\nPASS | retry returned the cached reply and advanced position only once")
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
