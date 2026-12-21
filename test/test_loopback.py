import socket
import struct
import unittest

from pool.loopback import _MAX_FRAME, _FRAME, _recv, _reply, _send, worker_hardware
from pool.stage_protocol import StageError

class TestLoopbackFrames(unittest.TestCase):
  def setUp(self):
    self.client, self.server = socket.socketpair()
    self.addCleanup(self.client.close)
    self.addCleanup(self.server.close)

  def test_round_trip_preserves_metadata_and_binary_payload(self):
    _send(self.client, {"op": "step", "index": 3}, b"\x00\x01hidden-state")
    metadata, payload = _recv(self.server)
    self.assertEqual(metadata, {"op": "step", "index": 3})
    self.assertEqual(payload, b"\x00\x01hidden-state")

  def test_partial_frame_is_rejected(self):
    self.client.sendall(_FRAME.pack(8) + b"short")
    self.client.shutdown(socket.SHUT_WR)
    with self.assertRaisesRegex(ConnectionError, "partial frame"):
      _recv(self.server)

  def test_invalid_json_header_length_is_rejected(self):
    body = struct.pack("!I", 9) + b"{}"
    self.client.sendall(_FRAME.pack(len(body)) + body)
    with self.assertRaisesRegex(ValueError, "JSON header length"):
      _recv(self.server)

  def test_oversized_frame_is_rejected_before_send(self):
    with self.assertRaisesRegex(ValueError, "64 MiB"):
      _send(self.client, {"op": "step"}, b"x" * _MAX_FRAME)

  def test_stage_error_keeps_its_code_across_the_rpc_reply(self):
    def fail():
      raise StageError("NO_CAPACITY", "KV budget is full")

    _reply(self.server, fail)
    metadata, payload = _recv(self.client)
    self.assertFalse(metadata["ok"])
    self.assertEqual(metadata["error"]["code"], "NO_CAPACITY")
    self.assertEqual(metadata["error"]["message"], "KV budget is full")
    self.assertEqual(payload, b"")

  def test_cpu_worker_hardware_has_a_readable_label(self):
    hardware = worker_hardware("CPU")
    self.assertEqual(hardware["kind"], "CPU")
    self.assertIn("CPU ·", hardware["label"])
    self.assertIn("threads", hardware["capacity"])

if __name__ == "__main__":
  unittest.main()
