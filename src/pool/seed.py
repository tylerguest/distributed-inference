"""Serve and fetch verified immutable model pieces between Pool peers."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import ssl
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep
from typing import Callable

from pool.model import check_manifest, _piece_definition
from pool.node import _check_tls
from pool.worker import _recv, _send

DEFAULT_SEED_HOST = "127.0.0.1"
DEFAULT_SEED_PORT = 8766
DEFAULT_UPLOAD_MIBPS = 20
DEFAULT_MAX_MODEL_BYTES = 8 * 1024 ** 3
DEFAULT_DOWNLOAD_CONNECTIONS = 4
DEFAULT_TIMEOUT = 60.0

@dataclass(frozen=True)
class SeedEndpoint:
  host: str
  port: int

def parse_seed_address(value: str) -> SeedEndpoint:
  if value.startswith("["):
    host, separator, port_text = value[1:].partition("]:")
    if not separator:
      raise ValueError("seed address must be host:port or [IPv6]:port")
  else:
    host, separator, port_text = value.rpartition(":")
    if not separator:
      raise ValueError("seed address must be host:port or [IPv6]:port")
  try:
    port = int(port_text)
  except ValueError as error:
    raise ValueError("seed port must be an integer") from error
  if not host or not 0 < port < 65536:
    raise ValueError("seed address needs a host and port between 1 and 65535")
  return SeedEndpoint(host, port)

class _UploadLimiter:
  def __init__(self, mib_per_second: int):
    if type(mib_per_second) is not int or mib_per_second < 0:
      raise ValueError("upload limit must be a nonnegative MiB per second")
    self.bytes_per_second = mib_per_second * 1024 ** 2
    self._next_send_at = monotonic()
    self._lock = Lock()

  def wait(self, payload_bytes: int) -> None:
    if not self.bytes_per_second or not payload_bytes:
      return
    with self._lock:
      now = monotonic()
      started_at = max(now, self._next_send_at)
      self._next_send_at = started_at + payload_bytes / self.bytes_per_second
    if started_at > now:
      sleep(started_at - now)

class PieceSeedServer:
  """Serve manifest-listed model pieces without exposing arbitrary filesystem paths."""

  def __init__(self, address: tuple[str, int], manifest_path: Path, gguf: Path,
               tls_context: ssl.SSLContext | None = None, allow_insecure_lan: bool = False,
               max_upload_mibps: int = DEFAULT_UPLOAD_MIBPS, max_connections: int = 4,
               timeout: float = DEFAULT_TIMEOUT):
    if type(max_connections) is not int or not 1 <= max_connections <= 64 or timeout <= 0:
      raise ValueError("seed server needs 1–64 connections and a positive timeout")
    self.manifest_path, self.gguf = manifest_path, gguf
    self.manifest_digest = check_manifest(manifest_path, gguf)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    self.model_id = manifest["model_id"]
    self.artifact = manifest["artifact"]
    definition = _piece_definition(self.artifact, self.artifact["file_bytes"])
    if definition is None:
      raise ValueError("manifest does not list verified model pieces")
    self.piece_size, self.piece_hashes = definition
    self._limit = _UploadLimiter(max_upload_mibps)
    self._connections = BoundedSemaphore(max_connections)
    self._client_connections = BoundedSemaphore(min(64, max(16, max_connections * 4)))
    self.timeout, self.allow_insecure_lan = timeout, allow_insecure_lan
    _check_tls(address[0], tls_context, "seed", allow_insecure_lan)
    owner = self

    class Handler(socketserver.BaseRequestHandler):
      def handle(inner_self) -> None:
        inner_self.request.settimeout(timeout)
        while True:
          try:
            request, data = _recv(inner_self.request)
          except (ConnectionError, OSError, ValueError, json.JSONDecodeError):
            return
          if not owner._connections.acquire(timeout=timeout):
            owner._reply(inner_self.request, {"ok": False, "error": {"code": "SEED_BUSY", "message": "seed capacity is full"}})
            continue
          try:
            owner._serve_piece(inner_self.request, request, data)
          finally:
            owner._connections.release()

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
      allow_reuse_address = True
      daemon_threads = True

      def process_request(inner_self, request: socket.socket, client: object) -> None:
        if not owner._client_connections.acquire(blocking=False):
          request.settimeout(timeout)
          owner._reply(request, {"ok": False, "error": {"code": "SEED_BUSY", "message": "seed capacity is full"}})
          inner_self.shutdown_request(request)
          return
        try:
          super().process_request(request, client)
        except BaseException:
          owner._client_connections.release()
          raise

      def process_request_thread(inner_self, request: socket.socket, client: object) -> None:
        if tls_context is not None:
          try:
            request = tls_context.wrap_socket(request, server_side=True)
          except (OSError, ssl.SSLError):
            request.close()
            owner._client_connections.release()
            return
        try:
          super().process_request_thread(request, client)
        finally:
          owner._client_connections.release()

      def get_request(inner_self) -> tuple[socket.socket, object]:
        connection, client = super().get_request()
        connection.settimeout(timeout)
        return connection, client

    self._server = Server(address, Handler)
    self.address = self._server.server_address[:2]

  def _piece(self, index: int) -> bytes:
    if type(index) is not int or not 0 <= index < len(self.piece_hashes):
      raise ValueError("piece index is outside this artifact")
    offset = index * self.piece_size
    size = min(self.piece_size, self.artifact["file_bytes"] - offset)
    with self.gguf.open("rb") as weights:
      weights.seek(offset)
      piece = weights.read(size)
    if len(piece) != size or hashlib.sha256(piece).hexdigest() != self.piece_hashes[index]:
      raise ValueError("seed artifact changed after it was verified")
    return piece

  @staticmethod
  def _reply(connection: socket.socket, response: dict, payload: bytes = b"") -> None:
    try:
      _send(connection, response, payload)
    except OSError:
      pass

  def _serve_piece(self, connection: socket.socket, request: dict, data: bytes) -> None:
    try:
      if data or request.get("op") != "piece" or request.get("model_id") != self.model_id or \
          request.get("manifest_digest") != self.manifest_digest or request.get("artifact_sha256") != self.artifact["sha256"]:
        raise ValueError("request does not match this pinned model")
      index = request.get("index")
      piece = self._piece(index)
      self._limit.wait(len(piece))
      self._reply(connection, {"ok": True, "index": index, "sha256": self.piece_hashes[index]}, piece)
    except (OSError, ValueError, TypeError) as error:
      self._reply(connection, {"ok": False, "error": {"code": "SEED_REQUEST_INVALID", "message": str(error)}})

  def serve_forever(self) -> None:
    self._server.serve_forever()

  def shutdown(self) -> None:
    self._server.shutdown()
    self._server.server_close()

  def close(self) -> None:
    """Close the listener after a foreground serve_forever call has already returned."""
    self._server.server_close()

def fetch_model_from_seed(manifest_path: Path, gguf: Path, address: str,
                          tls_context: ssl.SSLContext | None = None, allow_insecure_lan: bool = False,
                          timeout: float = DEFAULT_TIMEOUT, max_model_bytes: int = DEFAULT_MAX_MODEL_BYTES,
                          progress: Callable[[int, int], None] | None = None,
                          max_connections: int = DEFAULT_DOWNLOAD_CONNECTIONS) -> str:
  addresses = tuple(dict.fromkeys(parse_seed_address(item.strip()) for item in address.split(",") if item.strip()))
  if not addresses:
    raise ValueError("provide at least one seed peer as host:port")
  manifest_bytes = manifest_path.read_bytes()
  manifest = json.loads(manifest_bytes)
  if not isinstance(manifest, dict) or not isinstance(manifest.get("artifact"), dict):
    raise ValueError("manifest does not contain a model artifact")
  artifact = manifest["artifact"]
  file_bytes = artifact.get("file_bytes")
  definition = _piece_definition(artifact, file_bytes) if type(file_bytes) is int else None
  if definition is None:
    raise ValueError("manifest does not list valid model pieces")
  if type(max_model_bytes) is not int or max_model_bytes < 1 or file_bytes > max_model_bytes:
    raise ValueError("model exceeds the configured download storage limit")
  if timeout <= 0 or type(max_connections) is not int or not 1 <= max_connections <= 64:
    raise ValueError("seed timeout must be positive and download connections must be between 1 and 64")
  if gguf.is_file():
    try:
      return check_manifest(manifest_path, gguf)
    except (OSError, ValueError, KeyError, TypeError):
      pass
  for endpoint in addresses:
    _check_tls(endpoint.host, tls_context, "seed", allow_insecure_lan)
  gguf.parent.mkdir(parents=True, exist_ok=True)
  descriptor, temporary_name = tempfile.mkstemp(prefix=f".{gguf.name}.", suffix=".part", dir=gguf.parent)
  os.close(descriptor)
  temporary = Path(temporary_name)
  piece_size, piece_hashes = definition
  manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
  piece_count = len(piece_hashes)
  worker_count = min(max_connections, piece_count)
  progress_lock, completed = Lock(), 0

  def open_connection(endpoint: SeedEndpoint) -> socket.socket:
    connection = socket.create_connection((endpoint.host, endpoint.port), timeout=timeout)
    connection.settimeout(timeout)
    if tls_context is not None:
      try:
        connection = tls_context.wrap_socket(connection, server_hostname=endpoint.host)
      except BaseException:
        connection.close()
        raise
    return connection

  def read_piece(index: int, connections: dict[SeedEndpoint, socket.socket]) -> bytes:
    errors = []
    first_peer = index % len(addresses)
    for offset in range(len(addresses)):
      endpoint = addresses[(first_peer + offset) % len(addresses)]
      for attempt in range(4):
        try:
          connection = connections.get(endpoint)
          if connection is None:
            connection = open_connection(endpoint)
            connections[endpoint] = connection
          _send(connection, {"op": "piece", "model_id": manifest["model_id"], "manifest_digest": manifest_digest,
                             "artifact_sha256": artifact["sha256"], "index": index})
          response, piece = _recv(connection)
          if not response.get("ok"):
            error = response.get("error", {})
            if error.get("code") == "SEED_BUSY":
              raise BlockingIOError(error.get("message", "seed peer is at capacity"))
            raise RuntimeError(error.get("message", "seed peer rejected request"))
          expected_size = min(piece_size, file_bytes - index * piece_size)
          actual_hash = hashlib.sha256(piece).hexdigest()
          if response.get("index") != index or len(piece) != expected_size or actual_hash != expected_hashes[index] or \
              response.get("sha256") != expected_hashes[index]:
            raise ValueError(f"piece {index} failed its size or SHA-256 check")
          return piece
        except BlockingIOError as error:
          errors.append(error)
          connection = connections.pop(endpoint, None)
          if connection is not None:
            connection.close()
          if attempt < 3:
            sleep(0.05 * (attempt + 1))
        except (OSError, RuntimeError, ValueError, ssl.SSLError) as error:
          errors.append(error)
          connection = connections.pop(endpoint, None)
          if connection is not None:
            connection.close()
          break
    raise RuntimeError(f"no seed peer could provide piece {index}: {errors[-1]}")

  expected_hashes = piece_hashes

  def download_worker(worker_index: int) -> int:
    nonlocal completed
    connections: dict[SeedEndpoint, socket.socket] = {}
    count = 0
    try:
      with temporary.open("r+b") as output:
        for index in range(worker_index, piece_count, worker_count):
          piece = read_piece(index, connections)
          output.seek(index * piece_size)
          output.write(piece)
          count += 1
          with progress_lock:
            completed += 1
            if progress is not None:
              progress(completed, piece_count)
      return count
    finally:
      for connection in connections.values():
        connection.close()

  try:
    with temporary.open("wb") as output:
      output.truncate(file_bytes)
      output.flush()
      os.fsync(output.fileno())
    with ThreadPoolExecutor(max_workers=worker_count) as workers:
      futures = [workers.submit(download_worker, worker_index) for worker_index in range(worker_count)]
      for future in as_completed(futures):
        future.result()
    with temporary.open("rb") as downloaded:
      digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
    if digest != artifact["sha256"] or temporary.stat().st_size != file_bytes:
      raise ValueError("seeded model failed its full-file size or SHA-256 check")
    with temporary.open("rb+") as downloaded:
      os.fsync(downloaded.fileno())
    check_manifest(manifest_path, temporary)
    temporary.replace(gguf)
    return manifest_digest
  except BaseException:
    temporary.unlink(missing_ok=True)
    raise
