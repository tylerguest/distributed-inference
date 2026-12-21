import unittest
from struct import pack

from pool.protocol import (
  MAX_SESSION_NS, FakeWorker, OpenSession, Payload, SessionRef, StageAddress, StageError, StageSpec, StageWorker, Step,
  reserve_route,
)

class TestStageProtocol(unittest.TestCase):
  def setUp(self):
    self.now = 1_000_000
    self.spec = StageSpec(StageAddress(1, "manifest", "range-00"), 0, 1, "tokens", "logits", 2, 8, 8, 2, "float32")
    self.worker = FakeWorker(self.spec, 16, lambda: self.now)
    self.worker.load_range(self.spec.address)
    self.ref = self.make_ref()
    self.opened = OpenSession(self.ref, 1, 8, self.now + MAX_SESSION_NS)

  def make_ref(self, request_id="request-00", session_id="session-00"):
    return SessionRef(self.spec.address, self.worker.health().worker_instance, request_id, session_id, 0)

  def make_step(self, ref=None, index=0, position=0, operation="prefill", ids=(1, 2)):
    payload = Payload("int32", (1, len(ids)), pack(f"<{len(ids)}i", *ids))
    return Step(ref or self.ref, index, position, operation, payload, self.opened.expires_ns)

  def open(self):
    self.assertTrue(self.worker.open_session(self.opened))

  def test_open_reserves_capacity_and_is_idempotent(self):
    self.assertTrue(self.worker.open_session(self.opened))
    self.assertFalse(self.worker.open_session(self.opened))
    health = self.worker.health()
    self.assertEqual(health.reserved_kv_bytes, 16)
    self.assertEqual(health.free_kv_bytes, 0)
    self.assertEqual(health.active_sessions, 1)

  def test_prefill_retry_replays_the_committed_result(self):
    self.open()
    step = self.make_step()
    result = self.worker.step(step)
    replay = self.worker.step(step)
    self.assertEqual(result.index, 0)
    self.assertEqual(result.next_position, 2)
    self.assertFalse(result.replayed)
    self.assertTrue(replay.replayed)
    self.assertEqual(replay.payload, result.payload)

  def test_retry_with_different_input_is_rejected(self):
    self.open()
    self.worker.step(self.make_step())
    with self.assertRaises(StageError) as error:
      self.worker.step(self.make_step(ids=(2, 3)))
    self.assertEqual(error.exception.code, "CONFLICTING_RETRY")

  def test_future_step_is_rejected_before_execution(self):
    self.open()
    with self.assertRaises(StageError) as error:
      self.worker.step(self.make_step(index=1, operation="decode", position=2, ids=(3,)))
    self.assertEqual(error.exception.code, "STEP_OUT_OF_ORDER")

  def test_second_session_cannot_overcommit_kv_capacity(self):
    self.open()
    second = OpenSession(self.make_ref("request-01", "session-01"), 1, 8, self.opened.expires_ns)
    with self.assertRaises(StageError) as error:
      self.worker.open_session(second)
    self.assertEqual(error.exception.code, "NO_CAPACITY")
    self.assertEqual(self.worker.health().reserved_kv_bytes, 16)

  def test_close_releases_capacity(self):
    self.open()
    self.worker.close_session(self.ref)
    self.worker.close_session(self.ref)
    health = self.worker.health()
    self.assertEqual(health.reserved_kv_bytes, 0)
    self.assertEqual(health.active_sessions, 0)

  def test_runner_release_marks_clean_close_as_reusable(self):
    released = []
    worker = StageWorker(self.spec, 16, lambda opened: lambda step: self.worker.step(step).payload,
                         lambda: self.now, lambda runner, reusable: released.append(reusable))
    worker.load_range(self.spec.address)
    ref = SessionRef(self.spec.address, worker.health().worker_instance, "reuse", "reuse", 0)
    opened = OpenSession(ref, 1, 8, self.now + MAX_SESSION_NS)
    worker.open_session(opened)
    worker.close_session(ref)
    self.assertEqual(released, [True])

  def test_runner_release_discards_a_failed_executor(self):
    released = []
    worker = StageWorker(self.spec, 16, lambda opened: lambda step: (_ for _ in ()).throw(RuntimeError("failed")),
                         lambda: self.now, lambda runner, reusable: released.append(reusable))
    worker.load_range(self.spec.address)
    ref = SessionRef(self.spec.address, worker.health().worker_instance, "failed", "failed", 0)
    opened = OpenSession(ref, 1, 8, self.now + MAX_SESSION_NS)
    worker.open_session(opened)
    with self.assertRaisesRegex(RuntimeError, "failed"):
      worker.step(Step(ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", 1)), opened.expires_ns))
    self.assertEqual(released, [False])

  def test_expired_session_releases_capacity(self):
    self.open()
    self.now = self.opened.expires_ns
    health = self.worker.health()
    self.assertEqual(health.reserved_kv_bytes, 0)
    self.assertEqual(health.active_sessions, 0)
    with self.assertRaises(StageError) as error:
      self.worker.step(self.make_step())
    self.assertEqual(error.exception.code, "SESSION_UNAVAILABLE")

  def test_bad_executor_output_closes_session_and_releases_capacity(self):
    def make_runner(opened):
      return lambda step: Payload("float32", (1, 1), pack("<f", 0.0))

    worker = StageWorker(self.spec, 16, make_runner, lambda: self.now)
    worker.load_range(self.spec.address)
    ref = SessionRef(self.spec.address, worker.health().worker_instance, "bad-output", "bad-output", 0)
    opened = OpenSession(ref, 1, 8, self.now + MAX_SESSION_NS)
    worker.open_session(opened)
    step = Step(ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", 1)), opened.expires_ns)
    with self.assertRaises(StageError) as error:
      worker.step(step)
    self.assertEqual(error.exception.code, "INVALID_OUTPUT")
    self.assertEqual(worker.health().reserved_kv_bytes, 0)

  def test_route_reservation_rolls_back_when_a_later_stage_is_full(self):
    second_worker = FakeWorker(self.spec, 15, lambda: self.now)
    second_worker.load_range(self.spec.address)
    second_ref = SessionRef(self.spec.address, second_worker.health().worker_instance, "request-01", "session-01", 0)
    second_opened = OpenSession(second_ref, 1, 8, self.opened.expires_ns)
    with self.assertRaises(StageError) as error:
      with reserve_route(((self.worker, self.opened), (second_worker, second_opened))):
        self.fail("the second stage should not reserve")
    self.assertEqual(error.exception.code, "NO_CAPACITY")
    self.assertEqual(self.worker.health().reserved_kv_bytes, 0)

if __name__ == "__main__":
  unittest.main()
