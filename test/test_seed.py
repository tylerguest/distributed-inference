import hashlib
import json
from pathlib import Path
import socket
import tempfile
from threading import Event, Lock, Thread
import unittest
from unittest.mock import patch

from pool.seed import PieceSeedServer, _UploadLimiter, fetch_model_from_seed, parse_seed_address
from pool.worker import _recv, _send

class TestModelPieceSeeding(unittest.TestCase):
  def test_upload_limiter_applies_one_aggregate_rate_schedule(self):
    with patch("pool.seed.monotonic", side_effect=(0.0, 0.0, 0.1)), patch("pool.seed.sleep") as sleep:
      limiter = _UploadLimiter(1)
      limiter.wait(512 * 1024)
      limiter.wait(512 * 1024)
    sleep.assert_called_once_with(0.4)

  @staticmethod
  def fixture(root: Path) -> tuple[Path, Path, bytes]:
    data = bytes(range(256)) * 80 + b"tail!"
    piece_size = 1024
    pieces = [data[index:index + piece_size] for index in range(0, len(data), piece_size)]
    manifest = {
      "manifest_version": 1,
      "worker_protocol_version": 1,
      "model_id": "seed-test-model",
      "artifact": {
        "url": "https://models.test/seed-test.gguf",
        "sha256": hashlib.sha256(data).hexdigest(),
        "file_bytes": len(data),
        "piece_size_bytes": piece_size,
        "piece_sha256": [hashlib.sha256(piece).hexdigest() for piece in pieces],
      },
      "architecture": {"block_count": 1, "kv_heads": 1, "head_dim": 1},
      "proof": {
        "max_context": 4,
        "batch_size": 1,
        "ranges": [{"start_block": 0, "end_block_exclusive": 1, "fp16_kv_bytes": 16}],
      },
    }
    manifest_path, source_path = root / "manifest.json", root / "source.gguf"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    source_path.write_bytes(data)
    return manifest_path, source_path, data

  def start_server(self, manifest: Path, source: Path, max_connections: int = 4) -> tuple[PieceSeedServer, Thread]:
    server = PieceSeedServer(("127.0.0.1", 0), manifest, source, max_upload_mibps=0,
                             max_connections=max_connections)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    self.addCleanup(thread.join, 2)
    self.addCleanup(server.shutdown)
    return server, thread

  def test_peer_fetch_verifies_pieces_and_publishes_the_complete_model(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      server, _ = self.start_server(manifest, source)
      output = root / "cache" / "model.gguf"
      progress = []
      digest = fetch_model_from_seed(manifest, output, f"127.0.0.1:{server.address[1]}",
                                     max_model_bytes=len(expected), progress=lambda done, total: progress.append((done, total)))
      self.assertEqual(output.read_bytes(), expected)
      self.assertEqual(progress[-1], (21, 21))
      self.assertEqual(len(progress), 21)
      self.assertEqual(len(expected) % 1024, 5)
      self.assertEqual(digest, hashlib.sha256(manifest.read_bytes()).hexdigest())
      self.assertFalse(list(output.parent.glob("*.part")))

  def test_corrupt_piece_never_becomes_a_model_cache_entry(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      server, _ = self.start_server(manifest, source)
      server._piece = lambda _index: b"bad"
      output = root / "cache" / "model.gguf"
      with self.assertRaisesRegex(RuntimeError, r"piece \d+ failed"):
        fetch_model_from_seed(manifest, output, f"127.0.0.1:{server.address[1]}", max_model_bytes=len(expected))
      self.assertFalse(output.exists())
      self.assertFalse(list(output.parent.glob("*.part")))

  def test_multiple_seed_peers_share_piece_download_and_bad_peer_falls_back(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      bad, _ = self.start_server(manifest, source)
      good, _ = self.start_server(manifest, source)
      bad_pieces, good_pieces = set(), set()
      good_piece = good._piece

      def corrupt_piece(index):
        bad_pieces.add(index)
        return b"corrupt"

      def valid_piece(index):
        good_pieces.add(index)
        return good_piece(index)

      bad._piece, good._piece = corrupt_piece, valid_piece
      output = root / "cache" / "model.gguf"
      fetch_model_from_seed(manifest, output, f"127.0.0.1:{bad.address[1]},127.0.0.1:{good.address[1]}",
                            max_model_bytes=len(expected))
      self.assertEqual(output.read_bytes(), expected)
      self.assertTrue(bad_pieces)
      self.assertTrue(good_pieces)

  def test_unreachable_seed_falls_back_to_a_live_peer(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      server, _ = self.start_server(manifest, source)
      with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        missing_port = probe.getsockname()[1]
      output = root / "cache" / "model.gguf"
      fetch_model_from_seed(manifest, output, f"127.0.0.1:{missing_port},127.0.0.1:{server.address[1]}",
                            max_model_bytes=len(expected))
      self.assertEqual(output.read_bytes(), expected)

  def test_non_loopback_seed_requires_tls_or_explicit_lan_mode(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, _, expected = self.fixture(root)
      output = root / "cache" / "model.gguf"
      with self.assertRaisesRegex(ValueError, "TLS is required"):
        fetch_model_from_seed(manifest, output, "8.8.8.8:8766", max_model_bytes=len(expected))
      with self.assertRaisesRegex(ValueError, "development LAN"):
        fetch_model_from_seed(manifest, output, "8.8.8.8:8766", allow_insecure_lan=True,
                              max_model_bytes=len(expected))
      self.assertFalse(output.parent.exists())

  def test_seed_server_queues_piece_requests_over_its_limit(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, _ = self.fixture(root)
      server, _ = self.start_server(manifest, source, max_connections=1)
      entered, release = Event(), Event()
      read_piece = server._piece

      def blocked_piece(index):
        entered.set()
        release.wait(2)
        return read_piece(index)

      server._piece = blocked_piece
      request = {"op": "piece", "model_id": server.model_id, "manifest_digest": server.manifest_digest,
                 "artifact_sha256": server.artifact["sha256"], "index": 0}
      try:
        with socket.create_connection(server.address, timeout=2) as first, \
            socket.create_connection(server.address, timeout=2) as second:
          _send(first, request)
          self.assertTrue(entered.wait(1))
          _send(second, request)
          second.settimeout(0.05)
          with self.assertRaises(socket.timeout):
            _recv(second)
          release.set()
          first.settimeout(2)
          first_response, _ = _recv(first)
          second.settimeout(2)
          second_response, _ = _recv(second)
        self.assertTrue(first_response["ok"])
        self.assertTrue(second_response["ok"])
      finally:
        release.set()

  def test_slow_tls_handshake_does_not_block_accepting_another_peer(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, _ = self.fixture(root)
      handshakes, release = Event(), Event()
      lock, count = Lock(), [0]

      class SlowTLS:
        def wrap_socket(self, connection, server_side):
          with lock:
            count[0] += 1
            if count[0] == 2:
              handshakes.set()
          release.wait(2)
          return connection

      server = PieceSeedServer(("127.0.0.1", 0), manifest, source, tls_context=SlowTLS(), max_upload_mibps=0)
      thread = Thread(target=server.serve_forever, daemon=True)
      thread.start()
      self.addCleanup(thread.join, 2)
      self.addCleanup(server.shutdown)
      try:
        with socket.create_connection(server.address, timeout=2), socket.create_connection(server.address, timeout=2):
          self.assertTrue(handshakes.wait(1))
      finally:
        release.set()

  def test_seed_server_rejects_a_request_for_another_model(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, _ = self.fixture(root)
      server, _ = self.start_server(manifest, source)
      with socket.create_connection(server.address, timeout=2) as connection:
        _send(connection, {"op": "piece", "model_id": "other", "manifest_digest": server.manifest_digest,
                           "artifact_sha256": server.artifact["sha256"], "index": 0})
        response, payload = _recv(connection)
      self.assertFalse(response["ok"])
      self.assertEqual(payload, b"")

  def test_existing_verified_file_does_not_need_a_live_seed(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      output = root / "cached.gguf"
      output.write_bytes(expected)
      digest = fetch_model_from_seed(manifest, output, "192.0.2.1:8766", max_model_bytes=len(expected))
      self.assertEqual(digest, hashlib.sha256(manifest.read_bytes()).hexdigest())

  def test_bad_existing_cache_is_replaced_by_the_verified_download(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, source, expected = self.fixture(root)
      server, _ = self.start_server(manifest, source)
      output = root / "cache" / "model.gguf"
      output.parent.mkdir()
      output.write_bytes(b"stale cache")
      fetch_model_from_seed(manifest, output, f"127.0.0.1:{server.address[1]}", max_model_bytes=len(expected))
      self.assertEqual(output.read_bytes(), expected)

  def test_download_size_limit_is_checked_before_connecting(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, _, expected = self.fixture(root)
      output = root / "cache" / "model.gguf"
      with self.assertRaisesRegex(ValueError, "storage limit"):
        fetch_model_from_seed(manifest, output, "192.0.2.1:8766", max_model_bytes=len(expected) - 1)
      self.assertFalse(output.exists())

  def test_empty_artifact_is_rejected_before_connecting(self):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      manifest, _, expected = self.fixture(root)
      value = json.loads(manifest.read_text(encoding="utf-8"))
      value["artifact"]["file_bytes"] = 0
      value["artifact"]["piece_sha256"] = []
      manifest.write_text(json.dumps(value), encoding="utf-8")
      output = root / "cache" / "model.gguf"
      with self.assertRaisesRegex(ValueError, "positive integer"):
        fetch_model_from_seed(manifest, output, "127.0.0.1:8766", max_model_bytes=len(expected))
      self.assertFalse(output.exists())

  def test_seed_addresses_parse_ipv4_and_bracketed_ipv6(self):
    self.assertEqual(parse_seed_address("192.168.1.5:8766").port, 8766)
    self.assertEqual(parse_seed_address("[::1]:8766").host, "::1")
    with self.assertRaisesRegex(ValueError, "host:port"):
      parse_seed_address("192.168.1.5")

if __name__ == "__main__":
  unittest.main()
