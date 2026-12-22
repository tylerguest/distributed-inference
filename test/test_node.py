import json
import socket
import unittest
from argparse import ArgumentParser, Namespace
from pathlib import Path
from struct import pack, unpack
from threading import Barrier, Event, Thread
from time import monotonic, monotonic_ns, sleep
from unittest.mock import Mock, patch

from pool.node import (
  NodeClient,
  NodeServer,
  _decode_call,
  _decode_open,
  _decode_step,
  _encode_call,
  _encode_open,
  _encode_step,
  _stage_timings,
)
from pool.protocol import (
  MAX_SESSION_NS,
  NodeEndpoint,
  OpenSession,
  Payload,
  SessionRef,
  StageAddress,
  StageError,
  StageSpec,
  StageWorker,
  Step,
  StepCall,
  reserve_route,
)


class TestNodeClientServer(unittest.TestCase):
  def setUp(self):
    self.spec = StageSpec(StageAddress(1, "manifest", "range-00"), 0, 1, "tokens", "logits", 2, 8, 8, 4, "float32")
    self.worker = self.make_worker(self.spec, "single")
    hardware = {"kind": "GPU", "name": "Test GPU", "capacity_bytes": 4 * 1024 ** 3}
    self.server = self.start_node(self.worker, "single-node", self.spec, hardware, 768 * 1024 ** 2, "CUDA:PTX")
    self.client = NodeClient(self.spec, self.server.endpoint)

  def tearDown(self):
    self.server.shutdown()

  @staticmethod
  def make_worker(spec, name, calls=None):
    def make_runner(opened):
      def run(step):
        if calls is not None:
          calls.append((name, step.index, step.position, step.operation, step.payload.dtype, step.payload.shape))
        return Payload("float32", (1, 8), pack("<8f", *range(8)))

      return run

    worker = StageWorker(spec, 64, make_runner)
    worker.load_range(spec.address)
    return worker

  @staticmethod
  def start_node(worker, node_id, spec, hardware=None, gpu_contribution_bytes=None, device="CPU"):
    server = NodeServer(("127.0.0.1", 0), worker, node_id=node_id, device=device, hardware=hardware,
                        gpu_contribution_bytes=gpu_contribution_bytes)
    server.start()
    return server

  def test_health_exposes_node_metadata_and_session_rpc_opens_and_closes(self):
    health = self.client.health()
    self.assertEqual(self.client.node_id, "single-node")
    self.assertEqual(self.client.spec, self.spec)
    self.assertEqual(self.client.device, "CUDA:PTX")
    self.assertEqual(self.client.hardware, {"kind": "GPU", "name": "Test GPU", "capacity_bytes": 4 * 1024 ** 3})
    self.assertEqual(self.client.gpu_contribution_bytes, 768 * 1024 ** 2)
    self.assertTrue(health.loaded)
    self.assertEqual(health.worker_instance, self.worker.health().worker_instance)

    ref = SessionRef(self.spec.address, health.worker_instance, "request-00", "session-00", 0)
    opened = OpenSession(ref, 1, 8, monotonic_ns() + MAX_SESSION_NS)
    self.assertTrue(self.client.open_session(opened))
    self.assertFalse(self.client.open_session(opened))
    self.assertEqual(self.worker.health().active_sessions, 1)
    self.client.close_session(ref)
    self.assertEqual(self.worker.health().active_sessions, 0)

  def test_session_identity_probe_skips_expensive_gpu_status_discovery(self):
    expected = self.worker.health().worker_instance
    with patch("pool.node.nvidia_memory_usage", side_effect=AssertionError("GPU status should not be read")):
      self.assertEqual(self.client.session_instance(), expected)

  def test_session_identity_probe_falls_back_for_an_older_node(self):
    health = self.worker.health()
    with patch.object(self.client, "_rpc", side_effect=StageError("UNKNOWN_OPERATION", "unsupported")), \
        patch.object(self.client, "health", return_value=health) as full_health:
      self.assertEqual(self.client.session_instance(), health.worker_instance)
      self.assertEqual(self.client.session_instance(), health.worker_instance)
    self.assertEqual(full_health.call_count, 2)

  def test_dashboard_gpu_status_is_cached_briefly(self):
    with patch("pool.node.nvidia_memory_usage", return_value=({}, [])) as gpu_status:
      self.client.health()
      self.client.health()
    gpu_status.assert_called_once()

  def test_dashboard_gpu_status_does_not_hold_the_worker_lock(self):
    status_started, finish_status = Event(), Event()

    def slow_gpu_status():
      status_started.set()
      finish_status.wait(2)
      return {}, []

    result = []
    with patch("pool.node.nvidia_memory_usage", side_effect=slow_gpu_status):
      thread = Thread(target=lambda: result.append(self.client.health()), daemon=True)
      thread.start()
      self.assertTrue(status_started.wait(1))
      acquired = self.server._worker_lock.acquire(timeout=0.1)
      if acquired:
        self.server._worker_lock.release()
      finish_status.set()
      thread.join(timeout=2)
    self.assertTrue(acquired)
    self.assertFalse(thread.is_alive())
    self.assertEqual(len(result), 1)

  def test_dashboard_configuration_can_switch_node_hardware_and_budget(self):
    hardware = {"kind": "GPU", "name": "Test GPU", "device_id": "gpu-0", "capacity_bytes": 4 * 1024 ** 3}
    devices = ({"device": "CPU", "hardware": {"kind": "CPU", "name": "Test CPU"},
                "minimum_contribution_bytes": 0},
               {"device": "CUDA:0", "hardware": hardware, "minimum_contribution_bytes": 256 * 1024 ** 2})
    created = []

    def make_worker(device):
      worker = self.make_worker(self.spec, device)
      worker.device = device
      worker.hardware = {"kind": "CPU", "name": "Test CPU"} if device == "CPU" else hardware
      worker.pid = 800 + len(created)
      worker.shutdown = lambda: None
      created.append(worker)
      return worker

    initial = make_worker("CPU")
    saved_configuration = []
    server = NodeServer(("127.0.0.1", 0), initial, node_id="config-node", device="CPU",
                        hardware=initial.hardware, device_options=devices, worker_factory=make_worker,
                        configuration_callback=lambda device, budget: saved_configuration.append((device, budget)))
    server.start()
    client = NodeClient(self.spec, server.endpoint)
    gpu_status = [{"index": 0, "device_id": "gpu-0", "name": "Test GPU", "free_bytes": 3 * 1024 ** 3}]
    try:
      with patch("pool.node.nvidia_memory_usage", return_value=({}, gpu_status)):
        client.health()
        self.assertTrue(client.supports_configuration)
        configured = client.configure("CUDA:0", 1024 * 1024 ** 2)
        self.assertEqual(configured["device"], "CUDA:0")
        self.assertEqual(client.device, "CUDA:0")
        self.assertEqual(client.gpu_contribution_bytes, 1024 * 1024 ** 2)
        self.assertEqual(len(created), 2)
        self.assertEqual(created[0].health().active_sessions, 0)
        self.assertEqual(saved_configuration, [("CUDA:0", 1024 * 1024 ** 2)])
    finally:
      server.shutdown()

  def test_dashboard_configuration_rejects_active_node_sessions(self):
    hardware = {"kind": "GPU", "name": "Test GPU", "device_id": "gpu-0", "capacity_bytes": 4 * 1024 ** 3}
    configured_worker = self.make_worker(self.spec, "config")
    configured_worker.device = "CUDA:0"
    configured_worker.hardware = hardware
    configured_worker.pid = 812
    configured_worker.shutdown = lambda: None
    server = NodeServer(("127.0.0.1", 0), configured_worker, node_id="busy-config-node", device="CUDA:0",
      hardware=hardware, gpu_contribution_bytes=512 * 1024 ** 2,
      device_options=({"device": "CPU", "hardware": {"kind": "CPU", "name": "Test CPU"}},
                      {"device": "CUDA:0", "hardware": hardware, "minimum_contribution_bytes": 256 * 1024 ** 2}),
      worker_factory=lambda device: configured_worker)
    server.start()
    client = NodeClient(self.spec, server.endpoint)
    try:
      with patch("pool.node.nvidia_memory_usage", return_value=({812: 400 * 1024 ** 2}, [
        {"index": 0, "device_id": "gpu-0", "name": "Test GPU", "free_bytes": 3 * 1024 ** 3}])):
        health = client.health()
        ref = SessionRef(self.spec.address, health.worker_instance, "busy-config", "busy-config", 0)
        self.assertTrue(client.open_session(OpenSession(ref, 1, 4, monotonic_ns() + MAX_SESSION_NS)))
        with self.assertRaisesRegex(StageError, "active inference"):
          client.configure("CPU", 0)
        client.close_session(ref)
    finally:
      server.shutdown()

  def test_non_loopback_client_requires_tls(self):
    endpoint = NodeEndpoint("192.0.2.10", 24120, "remote-node")
    with self.assertRaisesRegex(ValueError, "TLS"):
      NodeClient(self.spec, endpoint)

  def test_non_loopback_server_requires_tls(self):
    with self.assertRaisesRegex(ValueError, "TLS"):
      NodeServer(("0.0.0.0", 0), self.worker, node_id="public-node")

  def test_insecure_lan_mode_allows_non_loopback_node_links(self):
    server = NodeServer(("0.0.0.0", 0), self.worker, node_id="lan-node", allow_insecure_lan=True)
    try:
      client = NodeClient(self.spec, NodeEndpoint("192.168.1.10", 24120, "lan-node"), allow_insecure_lan=True)
      self.assertTrue(client.allow_insecure_lan)
      self.assertTrue(server.allow_insecure_lan)
    finally:
      server.shutdown()

  def test_insecure_lan_mode_rejects_public_peer_addresses(self):
    with self.assertRaisesRegex(ValueError, "development LAN"):
      NodeClient(self.spec, NodeEndpoint("8.8.8.8", 24120, "public-node"), allow_insecure_lan=True)

  def test_start_shutdown_races_finish_without_a_listening_socket(self):
    for iteration in range(5):
      worker = self.make_worker(self.spec, f"lifecycle-{iteration}")
      server = NodeServer(("127.0.0.1", 0), worker, node_id=f"lifecycle-{iteration}", timeout=1.0)
      barrier = Barrier(3)
      outcomes = []

      def start_server():
        barrier.wait(timeout=2)
        try:
          server.start()
        except RuntimeError as error:
          outcomes.append(("start_rejected", error))
        except BaseException as error:
          outcomes.append(("start_failed", error))
        else:
          outcomes.append(("started", None))

      def stop_server():
        barrier.wait(timeout=2)
        try:
          server.shutdown()
        except BaseException as error:
          outcomes.append(("stop_failed", error))
        else:
          outcomes.append(("stopped", None))

      starter = Thread(target=start_server, daemon=True)
      stopper = Thread(target=stop_server, daemon=True)
      starter.start()
      stopper.start()
      barrier.wait(timeout=2)
      starter.join(timeout=3)
      stopper.join(timeout=3)

      self.assertFalse(starter.is_alive(), f"start hung during race {iteration}")
      self.assertFalse(stopper.is_alive(), f"shutdown hung during race {iteration}")
      self.assertFalse(any(name.endswith("_failed") for name, _ in outcomes), outcomes)
      self.assertIn([name for name, _ in outcomes if name.startswith("start")][0], {"started", "start_rejected"})
      self.assertEqual([name for name, _ in outcomes].count("stopped"), 1)
      if server._serve_thread is not None:
        self.assertFalse(server._serve_thread.is_alive())
      with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.1)
        with self.assertRaises(OSError):
          probe.connect(server.address)

  def test_deadline_wire_budgets_translate_between_monotonic_origins(self):
    sender_now, receiver_now, budget = 8_000_000_000, 3_000_000_000_000, 120_000_000
    sender_deadline = sender_now + budget
    ref = SessionRef(self.spec.address, "remote-worker", "request-clock", "session-clock", 0)
    opened = OpenSession(ref, 1, 8, sender_deadline)
    step = Step(ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", 2)), sender_deadline)
    call = StepCall(ref, 0, 0, "prefill", sender_deadline)

    open_wire = _encode_open(opened, now_ns=sender_now)
    step_wire = _encode_step(step, now_ns=sender_now)
    call_wire = _encode_call(NodeEndpoint("127.0.0.1", 9000, "remote-node"), call, now_ns=sender_now)
    self.assertEqual(open_wire["remaining_ns"], budget)
    self.assertNotIn("expires_ns", open_wire)
    self.assertEqual(step_wire["remaining_ns"], budget)
    self.assertNotIn("deadline_ns", step_wire)
    self.assertEqual(call_wire["call"]["remaining_ns"], budget)
    self.assertNotIn("deadline_ns", call_wire["call"])

    remote_open = _decode_open(open_wire, now_ns=receiver_now)
    remote_step = _decode_step(step_wire, step.payload.data, now_ns=receiver_now)
    remote_endpoint, remote_call = _decode_call(call_wire, now_ns=receiver_now)
    expected_deadline = receiver_now + budget
    self.assertEqual(remote_open.expires_ns, expected_deadline)
    self.assertEqual(remote_step.deadline_ns, expected_deadline)
    self.assertEqual(remote_call.deadline_ns, expected_deadline)
    self.assertNotEqual(expected_deadline, sender_deadline)
    self.assertEqual(remote_endpoint, NodeEndpoint("127.0.0.1", 9000, "remote-node"))


class TestPeerForwarding(unittest.TestCase):
  def setUp(self):
    self.events = []
    self.inputs = []
    self.specs = (
      StageSpec(StageAddress(1, "manifest", "first"), 0, 1, "tokens", "hidden", 2, 8, 8, 4, "float32"),
      StageSpec(StageAddress(1, "manifest", "final"), 1, 2, "hidden", "logits", 2, 8, 8, 4, "float32"),
    )
    self.workers = tuple(self.make_worker(spec, index) for index, spec in enumerate(self.specs))
    self.servers = (
      NodeServer(("127.0.0.1", 0), self.workers[0], node_id="node-a", device="CPU"),
      NodeServer(("127.0.0.1", 0), self.workers[1], node_id="node-b", device="CPU"),
    )
    for server in self.servers:
      server.start()
    self.addCleanup(self.stop_servers)
    self.clients = tuple(NodeClient(spec, server.endpoint) for spec, server in zip(self.specs, self.servers))
    self.deadline_ns = monotonic_ns() + MAX_SESSION_NS
    self.refs = tuple(
      SessionRef(spec.address, worker.health().worker_instance, "request-01", "session-01", 0) for spec, worker in zip(self.specs, self.workers)
    )
    self.opened = tuple(OpenSession(ref, 1, 8, self.deadline_ns) for ref in self.refs)
    for client, opened in zip(self.clients, self.opened):
      self.assertTrue(client.open_session(opened))

  def stop_servers(self):
    for client in getattr(self, "clients", ()):
      client.shutdown()
    for server in self.servers:
      server.shutdown()

  @staticmethod
  def drop_reply_once(server, matches):
    original = server._respond
    state = {"dropped": False}

    def respond(connection, metadata, data=b"", error=None):
      if not state["dropped"] and matches(metadata, error):
        state["dropped"] = True
        try:
          connection.shutdown(socket.SHUT_RDWR)
        except OSError:
          pass
        connection.close()
        return
      original(connection, metadata, data, error)

    server._respond = respond
    return state

  @staticmethod
  def restore_responder(server):
    del server._respond

  def make_worker(self, spec, index):
    name = "a" if index == 0 else "b"

    def make_runner(opened):
      def run(step):
        self.events.append((name, step.index, step.position, step.operation))
        if name == "a":
          tokens = unpack(f"<{step.payload.shape[1]}i", step.payload.data)
          hidden = tuple(value for token in tokens for value in (float(token), float(token) + 0.5))
          payload = Payload("float32", (1, len(tokens), 2), pack(f"<{len(hidden)}f", *hidden))
        else:
          self.inputs.append(step.payload)
          values = unpack(f"<{len(step.payload.data) // 4}f", step.payload.data)
          total = sum(values[-2:])
          logits = tuple(total + value for value in range(spec.vocab_size))
          payload = Payload("float32", (1, spec.vocab_size), pack(f"<{spec.vocab_size}f", *logits))
        return payload

      return run

    worker = StageWorker(spec, 64, make_runner)
    worker.load_range(spec.address)
    return worker

  def test_gateway_input_goes_to_first_node_and_hidden_flows_peer_to_peer(self):
    first_ref, final_ref = self.refs
    first_call = Step(first_ref, 0, 0, "prefill", Payload("int32", (1, 2), pack("<2i", 2, 3)), self.deadline_ns)
    final_call = StepCall(final_ref, 0, 0, "prefill", self.deadline_ns)
    first_result = self.clients[0].forward_step(first_call, ((self.servers[1].endpoint, final_call),))

    self.assertEqual(first_result.ref, final_ref)
    self.assertEqual(first_result.index, 0)
    self.assertEqual(first_result.next_position, 2)
    self.assertEqual(first_result.payload, Payload("float32", (1, 8), pack("<8f", *[6.5 + i for i in range(8)])))
    self.assertEqual([timing.range_id for timing in first_result.stage_timings], ["first", "final"])
    self.assertEqual([(timing.input_bytes, timing.output_bytes) for timing in first_result.stage_timings], [(8, 16), (16, 32)])
    self.assertTrue(all(timing.service_ms >= 0 for timing in first_result.stage_timings))
    first_timing = first_result.stage_timings[0]
    self.assertGreaterEqual(first_timing.downstream_rtt_ms, first_result.stage_timings[1].service_ms)
    self.assertGreaterEqual(first_timing.downstream_connect_ms, 0)
    self.assertGreaterEqual(first_timing.downstream_send_ms, 0)
    self.assertGreaterEqual(first_timing.downstream_receive_ms, 0)
    self.assertLessEqual(first_timing.downstream_connect_ms + first_timing.downstream_send_ms +
                         first_timing.downstream_receive_ms, first_timing.downstream_rtt_ms + 1.0)
    self.assertEqual(self.inputs, [Payload("float32", (1, 2, 2), pack("<4f", 2.0, 2.5, 3.0, 3.5))])
    self.assertEqual(self.events, [("a", 0, 0, "prefill"), ("b", 0, 0, "prefill")])

    replay = self.clients[0].forward_step(first_call, ((self.servers[1].endpoint, final_call),))
    self.assertTrue(replay.replayed)
    self.assertEqual(replay.payload, first_result.payload)
    self.assertEqual(self.events, [("a", 0, 0, "prefill"), ("b", 0, 0, "prefill")])

    decode = Step(first_ref, 1, 2, "decode", Payload("int32", (1, 1), pack("<i", 4)), self.deadline_ns)
    decode_call = StepCall(final_ref, 1, 2, "decode", self.deadline_ns)
    decode_result = self.clients[0].forward_step(decode, ((self.servers[1].endpoint, decode_call),))
    self.assertEqual(decode_result.ref, final_ref)
    self.assertEqual(decode_result.index, 1)
    self.assertEqual(decode_result.next_position, 3)
    self.assertEqual(decode_result.payload, Payload("float32", (1, 8), pack("<8f", *[8.5 + i for i in range(8)])))
    self.assertEqual(self.inputs[1], Payload("float32", (1, 1, 2), pack("<2f", 4.0, 4.5)))
    self.assertEqual(
      self.events,
      [
        ("a", 0, 0, "prefill"),
        ("b", 0, 0, "prefill"),
        ("a", 1, 2, "decode"),
        ("b", 1, 2, "decode"),
      ],
    )

  def test_invalid_optional_stage_timing_metadata_is_ignored(self):
    timing = {"node_id": "node-a", "range_id": "first", "service_ms": float("nan"), "downstream_rtt_ms": 1.0,
      "input_bytes": 8, "output_bytes": 16}
    self.assertEqual(_stage_timings([timing]), ())
    self.assertEqual(_stage_timings([timing, None]), ())
    valid = {**timing, "service_ms": 1.0, "downstream_send_ms": float("nan")}
    self.assertEqual(_stage_timings([valid]), ())

  def test_gateway_and_peer_connections_are_reused_across_decode_steps(self):
    from pool.node import _connect

    first_ref, final_ref = self.refs
    first = Step(first_ref, 0, 0, "prefill", Payload("int32", (1, 1), pack("<i", 2)), self.deadline_ns)
    final = StepCall(final_ref, 0, 0, "prefill", self.deadline_ns)
    self.clients[0].shutdown()
    with patch("pool.node._connect", wraps=_connect) as connect:
      self.clients[0].forward_step(first, ((self.servers[1].endpoint, final),))
      decode = Step(first_ref, 1, 1, "decode", Payload("int32", (1, 1), pack("<i", 3)), self.deadline_ns)
      next_call = StepCall(final_ref, 1, 1, "decode", self.deadline_ns)
      self.clients[0].forward_step(decode, ((self.servers[1].endpoint, next_call),))
      self.assertEqual(connect.call_count, 2)

  def test_inprocess_coordinator_uses_node_clients_and_closes_sessions(self):
    for client, ref in zip(self.clients, self.refs):
      client.close_session(ref)
    self.events.clear()
    self.inputs.clear()

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "manifests" / "smollm2-135m-instruct-q8_0.json").read_text())
    from pool.model import add_tinygrad_path

    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.runtime import InProcessCoordinator

    coordinator = InProcessCoordinator(self.clients)
    stages = []
    with patch("pool.node.nvidia_memory_usage", side_effect=AssertionError("route setup queried dashboard GPU status")):
      tokens = list(coordinator.generate((2, 3), 2, on_event=stages.append, request_id="coordinator-request"))

    self.assertEqual(tokens, [7, 7])
    self.assertEqual(
      self.events,
      [
        ("a", 0, 0, "prefill"),
        ("b", 0, 0, "prefill"),
        ("a", 1, 2, "decode"),
        ("b", 1, 2, "decode"),
      ],
    )
    self.assertEqual([(event.operation, event.step, event.position) for event in stages], [("prefill", 0, 0), ("decode", 1, 2)])
    self.assertEqual([event.scope for event in stages], ["route", "route"])
    self.assertEqual([len(event.stage_timings) for event in stages], [2, 2])
    self.assertEqual([worker.health().active_sessions for worker in self.workers], [0, 0])
    self.assertTrue(all(not client._session_connections for client in self.clients))
    self.assertFalse(self.servers[0]._downstream)

  def test_ambiguous_open_reply_is_reconciled_and_route_cleanup_owns_session(self):
    for client, ref in zip(self.clients, self.refs):
      client.close_session(ref)
    deadline = monotonic_ns() + MAX_SESSION_NS
    refs = tuple(
      SessionRef(spec.address, worker.health().worker_instance, "retry-open", "retry-open", 0) for spec, worker in zip(self.specs, self.workers)
    )
    opened = tuple(OpenSession(ref, 1, 8, deadline) for ref in refs)
    dropped = self.drop_reply_once(self.servers[0], lambda metadata, error: metadata.get("opened") is True)
    try:
      with reserve_route(tuple(zip(self.clients, opened))):
        self.assertTrue(dropped["dropped"])
        self.assertEqual([worker.health().active_sessions for worker in self.workers], [1, 1])
    finally:
      self.restore_responder(self.servers[0])
    self.assertEqual([worker.health().active_sessions for worker in self.workers], [0, 0])

  def test_lost_forward_reply_is_retried_in_the_same_call(self):
    first_ref, final_ref = self.refs
    request = Step(first_ref, 0, 0, "prefill", Payload("int32", (1, 2), pack("<2i", 2, 3)), self.deadline_ns)
    call = StepCall(final_ref, 0, 0, "prefill", self.deadline_ns)
    dropped = self.drop_reply_once(self.servers[0], lambda metadata, error: "result" in metadata)
    try:
      result = self.clients[0].forward_step(request, ((self.servers[1].endpoint, call),))
      self.assertTrue(dropped["dropped"])
      self.assertTrue(result.replayed)
      self.assertEqual(result.payload, Payload("float32", (1, 8), pack("<8f", *[6.5 + i for i in range(8)])))
      self.assertEqual(self.events, [("a", 0, 0, "prefill"), ("b", 0, 0, "prefill")])
    finally:
      self.restore_responder(self.servers[0])

  def test_lost_close_ack_is_retried_idempotently(self):
    dropped = self.drop_reply_once(self.servers[0], lambda metadata, error: not metadata and error is None)
    try:
      self.clients[0].close_session(self.refs[0])
      self.assertTrue(dropped["dropped"])
      self.assertEqual(self.workers[0].health().active_sessions, 0)
      self.clients[1].close_session(self.refs[1])
    finally:
      self.restore_responder(self.servers[0])
    self.assertEqual([worker.health().active_sessions for worker in self.workers], [0, 0])

  def test_health_rpc_obeys_client_timeout(self):
    original = self.servers[0]._respond

    def delayed_health(connection, metadata, data=b"", error=None):
      if "health" in metadata:
        sleep(0.3)
      original(connection, metadata, data, error)

    self.servers[0]._respond = delayed_health
    client = NodeClient(self.specs[0], self.servers[0].endpoint, timeout=0.05)
    try:
      started = monotonic()
      with self.assertRaises(StageError) as failure:
        client.health()
      elapsed = monotonic() - started
      self.assertEqual(failure.exception.code, "PEER_UNAVAILABLE")
      self.assertLess(elapsed, 0.25)
    finally:
      self.restore_responder(self.servers[0])

class TestNodeModelSeeding(unittest.TestCase):
  def test_node_fetches_missing_model_from_seed_instead_of_hugging_face(self):
    from pool.model import DEFAULT_MANIFEST

    digest = "a" * 64
    spec = StageSpec(StageAddress(1, digest, "first"), 0, 15, "tokens", "activations", 4, 8, 8, 4, "float32")
    worker = Mock(hardware={"kind": "CPU", "name": "Test CPU"}, pid=901)
    node = Mock(node_id="seeded-node", address=("127.0.0.1", 8765))
    node.serve_forever.side_effect = KeyboardInterrupt
    args = Namespace(gpu_contribution_bytes=None, gpu_contribution_mib=None, device="CPU", manifest=None,
                     gguf=Path("seeded.gguf"), seed_from="127.0.0.1:8766", tls_ca=None, tls_cert=None, tls_key=None,
                     allow_insecure_lan=False, range_index=0, settings_path=None, host="127.0.0.1", port=8765,
                     node_id="seeded-node")
    with patch("pool.model.add_tinygrad_path"), patch("pool.model.check_manifest", return_value=digest), \
        patch("pool.model.ensure_model") as ensure_model, patch("pool.seed.fetch_model_from_seed") as fetch, \
        patch("pool.runtime.cpu_specs", return_value=(spec,)), patch("pool.worker.start_worker", return_value=worker), \
        patch("pool.node.nvidia_memory_usage", return_value=({}, [])), patch("pool.node.NodeServer", return_value=node):
      from pool.node import _serve
      self.assertEqual(_serve(args, ArgumentParser()), 0)
    fetch.assert_called_once()
    self.assertEqual(fetch.call_args.args[:3], (DEFAULT_MANIFEST, Path("seeded.gguf"), "127.0.0.1:8766"))
    ensure_model.assert_not_called()
    worker.shutdown.assert_not_called()
    node.shutdown.assert_called_once()


if __name__ == "__main__":
  unittest.main()
