"""Run a user-owned inference stage and forward activations directly to peers."""

import argparse
from dataclasses import asdict, replace
import ipaddress
import json
from math import isfinite, prod
import os
from pathlib import Path
import socket
import socketserver
import ssl
import sys
from threading import Event, Lock, Thread, current_thread
from time import monotonic_ns
from typing import Any, Callable
from uuid import uuid4

from pool.protocol import (
  MAX_SESSION_NS, NodeEndpoint, OpenSession, Payload, SessionRef, StageError, StageSpec, StageTiming, StageWorker, Step,
  StepCall, StepResult, WorkerHealth,
)
from pool.worker import (
  _metadata_payload, _metadata_ref, _payload, _recv, _ref, _send, _spec, nvidia_memory_usage, process_memory_usage,
  worker_hardware,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_CHAIN_HOPS = 128
DEFAULT_TIMEOUT = 30.0
STATUS_TIMEOUT = 2.0
CONFIGURATION_TIMEOUT = 120.0
DEVICE_STATUS_CACHE_NS = 1_000_000_000
GPU_SAFETY_RESERVE_BYTES = 512 * 1024 ** 2

def client_context(cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
  """Create a client TLS context that verifies peers and presents this node's certificate."""
  context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca))
  context.minimum_version = ssl.TLSVersion.TLSv1_2
  context.load_cert_chain(str(cert), str(key))
  return context

def server_context(cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
  """Create a server TLS context that requires a certificate signed by the configured CA."""
  context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
  context.minimum_version = ssl.TLSVersion.TLSv1_2
  context.load_cert_chain(str(cert), str(key))
  context.load_verify_locations(cafile=str(ca))
  context.verify_mode = ssl.CERT_REQUIRED
  return context

def _is_loopback(host: str) -> bool:
  try:
    return ipaddress.ip_address(host.strip("[]")).is_loopback
  except ValueError:
    try:
      addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
      return False
    return bool(addresses) and all(ipaddress.ip_address(item[4][0]).is_loopback for item in addresses)

def _is_lan_address(host: str) -> bool:
  try:
    addresses = (ipaddress.ip_address(host.strip("[]")),)
  except ValueError:
    try:
      addresses = tuple(ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM))
    except OSError:
      return False
  return bool(addresses) and all(address.is_private or address.is_link_local or address.is_loopback or address.is_unspecified
                                 for address in addresses)

def _check_tls(host: str, context: ssl.SSLContext | None, role: str, allow_insecure_lan: bool = False) -> None:
  if context is not None or _is_loopback(host):
    return
  if allow_insecure_lan and _is_lan_address(host):
    return
  raise ValueError(f"TLS is required for non-loopback {role} links outside the development LAN")

def _remaining(deadline_ns: int, now_ns: int | None = None) -> int:
  remaining = deadline_ns - (monotonic_ns() if now_ns is None else now_ns)
  if remaining <= 0:
    raise StageError("INVALID_DEADLINE", "deadline has expired")
  return remaining

def _local_deadline(remaining_ns: int, now_ns: int | None = None) -> int:
  if type(remaining_ns) is not int or not 0 < remaining_ns <= MAX_SESSION_NS:
    raise StageError("INVALID_DEADLINE", "remaining time budget must be positive and at most five minutes")
  return (monotonic_ns() if now_ns is None else now_ns) + remaining_ns

def _encode_open(opened: OpenSession, now_ns: int | None = None) -> dict[str, Any]:
  return {"ref": _metadata_ref(opened.ref), "batch_size": opened.batch_size, "max_context": opened.max_context,
          "remaining_ns": _remaining(opened.expires_ns, now_ns)}

def _decode_open(value: dict[str, Any], now_ns: int | None = None) -> OpenSession:
  return OpenSession(_ref(value["ref"]), value["batch_size"], value["max_context"],
                     _local_deadline(value["remaining_ns"], now_ns))

def _encode_step(request: Step, now_ns: int | None = None) -> dict[str, Any]:
  return {
    "ref": _metadata_ref(request.ref),
    "index": request.index,
    "position": request.position,
    "operation": request.operation,
    "payload": _metadata_payload(request.payload),
    "remaining_ns": _remaining(request.deadline_ns, now_ns),
  }

def _decode_step(value: dict[str, Any], data: bytes, now_ns: int | None = None) -> Step:
  payload = _payload(value["payload"], data)
  return Step(_ref(value["ref"]), value["index"], value["position"], value["operation"], payload,
              _local_deadline(value["remaining_ns"], now_ns))

def _encode_call(endpoint: NodeEndpoint, call: StepCall, now_ns: int | None = None) -> dict[str, Any]:
  value = asdict(call)
  value.pop("deadline_ns")
  value["remaining_ns"] = _remaining(call.deadline_ns, now_ns)
  return {"endpoint": asdict(endpoint), "call": value}

def _decode_call(value: dict[str, Any], now_ns: int | None = None) -> tuple[NodeEndpoint, StepCall]:
  endpoint = NodeEndpoint(**value["endpoint"])
  call_value = value["call"]
  return endpoint, StepCall(_ref(call_value["ref"]), call_value["index"], call_value["position"],
                            call_value["operation"], _local_deadline(call_value["remaining_ns"], now_ns))

def _result_metadata(result: StepResult) -> dict[str, Any]:
  return {"ref": _metadata_ref(result.ref), "index": result.index, "next_position": result.next_position,
          "payload": _metadata_payload(result.payload), "replayed": result.replayed}

def _result(value: dict[str, Any], data: bytes) -> StepResult:
  return StepResult(_ref(value["ref"]), value["index"], value["next_position"], _payload(value["payload"], data),
                    value.get("replayed", False))

def _stage_timings(value: Any) -> tuple[StageTiming, ...]:
  if not isinstance(value, list):
    return ()
  try:
    if any(not isinstance(item, dict) for item in value):
      return ()
    timings = tuple(StageTiming(**item) for item in value)
    if any(not isinstance(item.node_id, str) or not isinstance(item.range_id, str) or
           type(item.service_ms) not in (int, float) or not isfinite(item.service_ms) or item.service_ms < 0 or
           type(item.downstream_rtt_ms) not in (int, float) or not isfinite(item.downstream_rtt_ms) or
           item.downstream_rtt_ms < 0 or
           type(item.input_bytes) is not int or item.input_bytes < 0 or
           type(item.output_bytes) is not int or item.output_bytes < 0 or
           any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in
               (item.downstream_connect_ms, item.downstream_send_ms, item.downstream_receive_ms)) for item in timings):
      return ()
    return timings
  except (TypeError, ValueError):
    return ()

def _stage_gpu_minimum(manifest: dict[str, Any], spec: StageSpec) -> int:
  architecture = manifest["architecture"]
  block_bytes = sum(prod(tensor["shape"]) * 2 for tensor in manifest["block_tensors"].values())
  embedding = manifest["global_tensors"]["token_embd.weight"]
  needs_embedding = spec.start_block == 0 or spec.end_block == architecture["block_count"]
  embedding_bytes = prod(embedding["shape"]) * 2 if needs_embedding else 0
  return 128 * 1024 ** 2 + (spec.end_block - spec.start_block) * block_bytes + embedding_bytes + \
    spec.max_context * spec.kv_bytes_per_token

def _node_device_options(current_device: str, current_hardware: dict[str, Any], minimum_bytes: int) -> tuple[dict[str, Any], ...]:
  options: list[dict[str, Any]] = [{"device": "CPU", "hardware": worker_hardware("CPU"), "minimum_contribution_bytes": 0}]
  _, gpus = nvidia_memory_usage()
  for gpu in gpus:
    index = int(gpu["index"])
    device = current_device if gpu["device_id"] == current_hardware.get("device_id") else "CUDA" if index == 0 else f"CUDA:{index}"
    if any(option["device"] == device for option in options):
      continue
    memory_gb = int(gpu["total_bytes"]) / (1024 ** 3)
    hardware = {"kind": "GPU", "name": gpu["name"], "index": index, "device_id": gpu["device_id"],
                "capacity_bytes": gpu["total_bytes"], "label": f"GPU {index} · {gpu['name']} · {memory_gb:.1f} GB VRAM"}
    options.append({"device": device, "hardware": hardware, "minimum_contribution_bytes": minimum_bytes})
  return tuple(options)

def _connect(endpoint: NodeEndpoint, tls_context: ssl.SSLContext | None, timeout: float,
             allow_insecure_lan: bool = False) -> socket.socket:
  _check_tls(endpoint.host, tls_context, "client", allow_insecure_lan)
  connection = socket.create_connection((endpoint.host, endpoint.port), timeout=timeout)
  connection.settimeout(timeout)
  if tls_context is not None:
    try:
      return tls_context.wrap_socket(connection, server_hostname=endpoint.host)
    except BaseException:
      connection.close()
      raise
  return connection

def _rpc(endpoint: NodeEndpoint, tls_context: ssl.SSLContext | None, timeout: float,
         metadata: dict[str, Any], data: bytes = b"", allow_insecure_lan: bool = False) -> tuple[dict[str, Any], bytes]:
  from pool.worker import _recv

  try:
    with _connect(endpoint, tls_context, timeout, allow_insecure_lan) as connection:
      _send(connection, metadata, data)
      response, payload = _recv(connection)
  except (OSError, TimeoutError, ssl.SSLError) as error:
    raise StageError("PEER_UNAVAILABLE", f"node {endpoint.node_id} at {endpoint.host}:{endpoint.port} failed: {error}") from error
  if not response.get("ok"):
    error = response.get("error", {})
    raise StageError(str(error.get("code", "REMOTE_ERROR")), str(error.get("message", "remote node failed")))
  return response, payload

class _RPCConnection:
  """Reuse one framed TCP/TLS stream while preserving one request and response per frame."""

  def __init__(self, endpoint: NodeEndpoint, tls_context: ssl.SSLContext | None, timeout: float,
               allow_insecure_lan: bool = False):
    self.endpoint, self.tls_context, self.timeout = endpoint, tls_context, timeout
    self.allow_insecure_lan = allow_insecure_lan
    self._connection: socket.socket | None = None
    self._lock = Lock()

  def _close(self) -> None:
    connection, self._connection = self._connection, None
    if connection is not None:
      try:
        connection.close()
      except OSError:
        pass

  def request(self, metadata: dict[str, Any], data: bytes = b"") -> tuple[dict[str, Any], bytes]:
    response, payload, _, _, _ = self.request_timed(metadata, data)
    return response, payload

  def request_timed(self, metadata: dict[str, Any], data: bytes = b"") \
      -> tuple[dict[str, Any], bytes, float, float, float]:
    with self._lock:
      connect_ms = 0.0
      try:
        if self._connection is None:
          started = monotonic_ns()
          self._connection = _connect(self.endpoint, self.tls_context, self.timeout, self.allow_insecure_lan)
          connect_ms = (monotonic_ns() - started) / 1_000_000
        self._connection.settimeout(self.timeout)
        started = monotonic_ns()
        _send(self._connection, metadata, data)
        send_ms = (monotonic_ns() - started) / 1_000_000
        started = monotonic_ns()
        response, payload = _recv(self._connection)
        receive_ms = (monotonic_ns() - started) / 1_000_000
      except (OSError, TimeoutError, ssl.SSLError) as error:
        self._close()
        raise StageError("PEER_UNAVAILABLE", f"node {self.endpoint.node_id} at {self.endpoint.host}:"
                         f"{self.endpoint.port} failed: {error}") from error
      if not response.get("ok"):
        error = response.get("error", {})
        raise StageError(str(error.get("code", "REMOTE_ERROR")), str(error.get("message", "remote node failed")))
      return response, payload, connect_ms, send_ms, receive_ms

  def close(self) -> None:
    with self._lock:
      self._close()

class NodeServer:
  """Serve one loaded range and forward each activation to its next peer over a direct connection."""

  def __init__(self, address: tuple[str, int], worker: StageWorker, node_id: str | None = None, device: str = "CPU",
               hardware: dict[str, Any] | None = None, server_context: ssl.SSLContext | None = None,
               client_context: ssl.SSLContext | None = None, timeout: float = DEFAULT_TIMEOUT,
               allow_insecure_lan: bool = False, gpu_contribution_bytes: int | None = None,
               device_options: tuple[dict[str, Any], ...] = (), worker_factory: Callable[[str], Any] | None = None,
               configuration_callback: Callable[[str, int | None], None] | None = None):
    host, port = address
    if not host or type(port) is not int or not 0 <= port < 65536 or timeout <= 0:
      raise ValueError("node server needs a host, valid port, and positive timeout")
    if gpu_contribution_bytes is not None and (type(gpu_contribution_bytes) is not int or gpu_contribution_bytes < 0):
      raise ValueError("GPU contribution must be a nonnegative byte count")
    _check_tls(host, server_context, "server", allow_insecure_lan)
    self.worker, self.device, self.hardware = worker, device, hardware or worker_hardware(device)
    self.gpu_contribution_bytes = gpu_contribution_bytes
    self.worker_factory = worker_factory
    self.configuration_callback = configuration_callback
    self._device_status_lock = Lock()
    self._device_status_cache: list[dict[str, Any]] = []
    self._device_status_at_ns = 0
    self._worker_lock = Lock()
    self.device_options = device_options or self._default_device_options()
    self.node_id = node_id or uuid4().hex
    if not self.node_id:
      raise ValueError("node ID must be nonempty")
    self.client_context, self.timeout, self.allow_insecure_lan = client_context, timeout, allow_insecure_lan
    self._deadline_lock = Lock()
    self._session_deadlines: dict[SessionRef, int] = {}
    self._downstream_lock = Lock()
    self._downstream: dict[tuple[str, str, int], tuple[NodeEndpoint, _RPCConnection]] = {}
    self._lifecycle_lock = Lock()
    self._ready = Event()
    self._closing = False
    self._closed = False
    self._serve_thread: Thread | None = None
    self._serving = False

    class Handler(socketserver.BaseRequestHandler):
      def handle(inner_self) -> None:
        inner_self.request.settimeout(timeout)
        while self._handle(inner_self.request):
          pass

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
      allow_reuse_address = True
      daemon_threads = True

      def get_request(inner_self) -> tuple[socket.socket, Any]:
        connection, client = super().get_request()
        connection.settimeout(timeout)
        if server_context is not None:
          try:
            connection = server_context.wrap_socket(connection, server_side=True)
          except BaseException:
            connection.close()
            raise
        return connection, client

    self._server = Server((host, port), Handler)
    self._server.timeout = timeout
    self._server.service_actions = self._ready.set
    bound_host, bound_port = self._server.server_address[:2]
    self.address = (bound_host, bound_port)
    self.endpoint = NodeEndpoint(bound_host, bound_port, self.node_id)

  def _forward(self, endpoint: NodeEndpoint, call: StepCall, payload: Payload,
               remaining: tuple[tuple[NodeEndpoint, StepCall], ...]) \
      -> tuple[StepResult, tuple[StageTiming, ...], tuple[float, float, float]]:
    step = Step(call.ref, call.index, call.position, call.operation, payload, call.deadline_ns)
    metadata = {"op": "chain", "step": _encode_step(step), "hops": [_encode_call(peer, next_call) for peer, next_call in remaining]}
    key = (call.ref.request_id, call.ref.session_id, call.ref.route_epoch)
    with self._downstream_lock:
      cached = self._downstream.get(key)
      if cached is None or cached[0] != endpoint:
        if cached is not None:
          cached[1].close()
        connection = _RPCConnection(endpoint, self.client_context, self.timeout, self.allow_insecure_lan)
        self._downstream[key] = (endpoint, connection)
      else:
        connection = cached[1]
    response, data, connect_ms, send_ms, receive_ms = connection.request_timed(metadata, payload.data)
    transport = (connect_ms, send_ms, receive_ms)
    return _result(response["result"], data), _stage_timings(response.get("stage_timings")), transport

  def _close_downstream(self, ref: SessionRef) -> None:
    key = (ref.request_id, ref.session_id, ref.route_epoch)
    with self._downstream_lock:
      cached = self._downstream.pop(key, None)
    if cached is not None:
      cached[1].close()

  def _default_device_options(self) -> tuple[dict[str, Any], ...]:
    options = [{"device": "CPU", "hardware": worker_hardware("CPU")}]
    if self.device.split(":", 1)[0].upper() == "CUDA":
      options.append({"device": self.device, "hardware": self.hardware})
    return tuple(options)

  def _device_status(self) -> list[dict[str, Any]]:
    with self._device_status_lock:
      now_ns = monotonic_ns()
      if now_ns - self._device_status_at_ns < DEVICE_STATUS_CACHE_NS:
        return [dict(option) for option in self._device_status_cache]
      processes, gpus = nvidia_memory_usage()
      worker_pid = getattr(self.worker, "pid", os.getpid())
      current_vram = processes.get(worker_pid, 0)
      status = []
      for option in self.device_options:
        device = option["device"]
        hardware = option["hardware"]
        gpu = next((item for item in gpus if item["device_id"] == hardware.get("device_id")), None)
        same_device = device == self.device
        max_bytes = 0 if gpu is None else max(0, int(gpu["free_bytes"]) + (current_vram if same_device else 0) -
                                                GPU_SAFETY_RESERVE_BYTES)
        status.append({**option, "max_contribution_bytes": max_bytes,
                       "current_vram_bytes": current_vram if same_device else 0})
      self._device_status_cache, self._device_status_at_ns = status, now_ns
      return [dict(option) for option in status]

  def _invalidate_device_status(self) -> None:
    with self._device_status_lock:
      self._device_status_at_ns = 0

  def _configure(self, device: str, budget_bytes: int) -> dict[str, Any]:
    if self.worker_factory is None:
      raise StageError("CONFIGURATION_UNAVAILABLE", "this node does not support dashboard configuration")
    if type(budget_bytes) is not int or budget_bytes < 0:
      raise StageError("INVALID_CONFIGURATION", "GPU contribution must be a nonnegative byte count")
    option = next((item for item in self.device_options if item["device"] == device), None)
    if option is None:
      raise StageError("INVALID_CONFIGURATION", "selected device is not available on this node")
    is_gpu = device.split(":", 1)[0].upper() == "CUDA"
    if budget_bytes and not is_gpu:
      raise StageError("INVALID_CONFIGURATION", "CPU nodes cannot declare a GPU contribution")
    if is_gpu and budget_bytes == 0:
      raise StageError("INVALID_CONFIGURATION", "GPU nodes need a positive contribution budget")

    with self._worker_lock:
      current_worker = self.worker
      current_health = current_worker.health()
      if current_health.active_sessions:
        raise StageError("NODE_BUSY", "finish active inference before changing node hardware")
      device_status = next(item for item in self._device_status() if item["device"] == device)
      maximum = device_status["max_contribution_bytes"]
      if is_gpu and budget_bytes > maximum:
        raise StageError("BUDGET_TOO_LARGE", f"selected budget exceeds the safe limit of {maximum // 1024 ** 2} MiB")
      minimum = int(option.get("minimum_contribution_bytes", 0))
      if is_gpu and budget_bytes < minimum:
        raise StageError("BUDGET_TOO_SMALL", f"this model range needs at least {minimum // 1024 ** 2} MiB")

      if device == self.device:
        current_vram = device_status["current_vram_bytes"]
        if is_gpu and budget_bytes < current_vram:
          raise StageError("BUDGET_TOO_SMALL", f"the loaded range currently uses {current_vram // 1024 ** 2} MiB")
        self.gpu_contribution_bytes = budget_bytes if is_gpu else None
        self._persist_configuration()
        return {"device": self.device, "hardware": self.hardware,
                "gpu_contribution_bytes": self.gpu_contribution_bytes}

      old_device, old_budget = self.device, self.gpu_contribution_bytes
      current_worker.shutdown()
      try:
        next_worker = self.worker_factory(device)
        processes, _ = nvidia_memory_usage()
        next_vram = processes.get(getattr(next_worker, "pid", -1), 0) if is_gpu else 0
        if is_gpu and next_vram > budget_bytes:
          next_worker.shutdown()
          raise StageError("BUDGET_TOO_SMALL", f"the loaded range needs about {next_vram // 1024 ** 2} MiB")
      except BaseException as error:
        try:
          restored_worker = self.worker_factory(old_device)
        except BaseException as restore_error:
          raise StageError("RECONFIGURE_FAILED", f"new worker failed and previous hardware could not be restored: {restore_error}") from error
        self.worker = restored_worker
        self.device, self.gpu_contribution_bytes = old_device, old_budget
        self.hardware = restored_worker.hardware
        if isinstance(error, StageError):
          raise error
        raise StageError("RECONFIGURE_FAILED", f"could not load the range on {device}: {error}") from error

      self.worker, self.device = next_worker, device
      self.hardware = next_worker.hardware
      self.gpu_contribution_bytes = budget_bytes if is_gpu else None
      self._invalidate_device_status()
      self._persist_configuration()
      return {"device": self.device, "hardware": self.hardware,
              "gpu_contribution_bytes": self.gpu_contribution_bytes}

  def _persist_configuration(self) -> None:
    if self.configuration_callback is None:
      return
    try:
      self.configuration_callback(self.device, self.gpu_contribution_bytes)
    except OSError as error:
      print(f"Could not save node configuration: {error}", file=sys.stderr, flush=True)

  def _handle(self, connection: socket.socket) -> bool:
    try:
      request, data = _recv(connection)
      self._prune_session_deadlines()
      operation = request.get("op")
      if operation == "configure":
        connection.settimeout(max(self.timeout, CONFIGURATION_TIMEOUT))
      if operation == "health":
        with self._worker_lock:
          worker, device, hardware = self.worker, self.device, self.hardware
          health, node_id, spec = asdict(worker.health()), self.node_id, asdict(worker.spec)
          budget, supports_configuration = self.gpu_contribution_bytes, self.worker_factory is not None
        self._respond(connection, {"health": health, "node_id": node_id, "spec": spec, "device": device,
                                   "hardware": hardware, "gpu_contribution_bytes": budget,
                                   "device_options": self._device_status(),
                                   "supports_configuration": supports_configuration,
                                   "session_health_supported": True})
        return True
      if operation == "session-health":
        with self._worker_lock:
          health, node_id, spec = asdict(self.worker.health()), self.node_id, asdict(self.worker.spec)
        self._respond(connection, {"health": health, "node_id": node_id, "spec": spec})
        return True
      if operation == "configure":
        configured = self._configure(request.get("device"), request.get("gpu_contribution_bytes"))
        self._respond(connection, configured)
        return True
      if operation == "open":
        opened = _decode_open(request["opened"])
        with self._deadline_lock:
          previous_expiry = self._session_deadlines.get(opened.ref)
        if previous_expiry is not None:
          if previous_expiry <= monotonic_ns():
            raise StageError("SESSION_UNAVAILABLE", "node session lease has expired")
          opened = replace(opened, expires_ns=previous_expiry)
        with self._worker_lock:
          created = self.worker.open_session(opened)
        with self._deadline_lock:
          self._session_deadlines.setdefault(opened.ref, opened.expires_ns)
        self._respond(connection, {"opened": created})
        return True
      if operation in ("step", "chain"):
        step = _decode_step(request["step"], data)
        with self._deadline_lock:
          session_expiry = self._session_deadlines.get(step.ref)
        if session_expiry is not None:
          if session_expiry <= monotonic_ns():
            raise StageError("SESSION_UNAVAILABLE", "node session lease has expired")
          step = replace(step, deadline_ns=min(step.deadline_ns, session_expiry))
        service_start = monotonic_ns()
        with self._worker_lock:
          result = self.worker.step(step)
        timing = StageTiming(self.node_id, self.worker.spec.address.range_id,
                             (monotonic_ns() - service_start) / 1_000_000, 0.0, len(step.payload.data),
                             len(result.payload.data))
        hops = request.get("hops", []) if operation == "chain" else []
        if not isinstance(hops, list) or len(hops) > MAX_CHAIN_HOPS:
          raise StageError("INVALID_ROUTE", f"route can contain at most {MAX_CHAIN_HOPS} downstream nodes")
        if hops:
          endpoint, call = _decode_call(hops[0])
          downstream_start = monotonic_ns()
          result, downstream_timings, transport = self._forward(endpoint, call, result.payload,
                                                                tuple(_decode_call(hop) for hop in hops[1:]))
          timing = replace(timing, downstream_rtt_ms=(monotonic_ns() - downstream_start) / 1_000_000,
                           downstream_connect_ms=transport[0], downstream_send_ms=transport[1],
                           downstream_receive_ms=transport[2])
        else:
          downstream_timings = ()
        timings = (timing, *downstream_timings)
        self._respond(connection, {"result": _result_metadata(result),
                                   "stage_timings": [asdict(item) for item in timings]}, result.payload.data)
        return True
      if operation in ("close", "cancel"):
        ref = _ref(request["ref"])
        with self._worker_lock:
          method = self.worker.close_session if operation == "close" else self.worker.cancel_session
          method(ref)
        with self._deadline_lock:
          self._session_deadlines.pop(ref, None)
        self._close_downstream(ref)
        self._respond(connection, {})
        return True
      if operation == "memory":
        with self._worker_lock:
          self._respond(connection, {"memory": self._memory_usage()})
        return True
      self._respond(connection, {}, error=StageError("UNKNOWN_OPERATION", "unknown node RPC operation"))
      return True
    except StageError as error:
      self._respond(connection, {}, error=error)
      return True
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
      self._respond(connection, {}, error=StageError("BAD_REQUEST", str(error)))
      return True
    except (OSError, TimeoutError, ssl.SSLError):
      return False
    except Exception as error:
      self._respond(connection, {}, error=StageError("NODE_ERROR", str(error)))
      return True

  @staticmethod
  def _respond(connection: socket.socket, metadata: dict[str, Any], data: bytes = b"", error: StageError | None = None) -> None:
    response = {"ok": False, "error": {"code": error.code, "message": str(error)}} if error else {"ok": True, **metadata}
    try:
      _send(connection, response, data)
    except OSError:
      pass

  def _prune_session_deadlines(self) -> None:
    now = monotonic_ns()
    with self._deadline_lock:
      expired = [ref for ref, deadline in self._session_deadlines.items() if deadline <= now]
      for ref in expired:
        self._session_deadlines.pop(ref, None)
    for ref in expired:
      self._close_downstream(ref)

  def _memory_usage(self) -> dict[str, Any]:
    worker_pid = getattr(self.worker, "pid", os.getpid())
    process = process_memory_usage(worker_pid)
    gpu_processes, devices = nvidia_memory_usage()
    return {"pid": worker_pid, **process, "gpu_vram_bytes": gpu_processes.get(worker_pid), "gpus": devices}

  def serve_forever(self) -> None:
    with self._lifecycle_lock:
      if self._closing or self._closed:
        self._ready.set()
        return
      self._serving = True
    try:
      self._server.serve_forever(poll_interval=0.1)
    finally:
      with self._lifecycle_lock:
        self._serving = False
        self._ready.set()

  def start(self) -> "NodeServer":
    with self._lifecycle_lock:
      if self._closing or self._closed:
        raise RuntimeError("node server is shutting down or closed")
      if not self._serving and (self._serve_thread is None or not self._serve_thread.is_alive()):
        self._ready.clear()
        self._serve_thread = Thread(target=self.serve_forever, name=f"pool-node-{self.node_id}", daemon=True)
        try:
          self._serve_thread.start()
        except BaseException:
          self._serve_thread = None
          self._ready.set()
          raise
      thread = self._serve_thread
    if not self._ready.wait(self.timeout):
      raise TimeoutError("node server did not enter its accept loop before the startup timeout")
    with self._lifecycle_lock:
      if self._closing or self._closed:
        raise RuntimeError("node server shut down while starting")
      if not self._serving or thread is not None and not thread.is_alive():
        raise RuntimeError("node server stopped before becoming ready")
    return self

  def shutdown(self) -> None:
    with self._lifecycle_lock:
      if self._closed:
        return
      self._closing = True
      thread = self._serve_thread
      was_started = self._serving or thread is not None
    if was_started:
      self._ready.wait(self.timeout)
      with self._lifecycle_lock:
        serving = self._serving
      if serving:
        self._server.shutdown()
    if thread is not None and thread is not current_thread() and thread.is_alive():
      thread.join(timeout=self.timeout)
    self._server.server_close()
    with self._downstream_lock:
      downstream, self._downstream = tuple(self._downstream.values()), {}
    for _, connection in downstream:
      connection.close()
    with self._worker_lock:
      shutdown = getattr(self.worker, "shutdown", None)
      if callable(shutdown):
        shutdown()
    with self._lifecycle_lock:
      self._closed = True

  close = shutdown

  def __enter__(self) -> "NodeServer":
    return self.start()

  def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
    self.shutdown()

class NodeClient:
  """Connect to one remote stage node using the same API as an in-process StageWorker."""

  is_node = True

  def __init__(self, spec: StageSpec, endpoint: NodeEndpoint, tls_context: ssl.SSLContext | None = None,
               timeout: float = DEFAULT_TIMEOUT, allow_insecure_lan: bool = False):
    if timeout <= 0:
      raise ValueError("node client timeout must be positive")
    _check_tls(endpoint.host, tls_context, "client", allow_insecure_lan)
    self.spec, self.endpoint, self.tls_context, self.timeout = spec, endpoint, tls_context, timeout
    self.allow_insecure_lan = allow_insecure_lan
    self.node_id, self.device, self.hardware = endpoint.node_id, "unknown", {}
    self.gpu_contribution_bytes: int | None = None
    self.device_options: list[dict[str, Any]] = []
    self.supports_configuration = False
    self._session_health_available: bool | None = None
    self._open_lock = Lock()
    self._opened: dict[SessionRef, tuple[OpenSession, dict[str, Any], bool | None]] = {}
    self._session_lock = Lock()
    self._session_connections: dict[SessionRef, _RPCConnection] = {}

  def _rpc(self, metadata: dict[str, Any], data: bytes = b"", timeout: float | None = None) -> tuple[dict[str, Any], bytes]:
    return _rpc(self.endpoint, self.tls_context, self.timeout if timeout is None else timeout, metadata, data,
                self.allow_insecure_lan)

  def _rpc_retry(self, metadata: dict[str, Any], data: bytes = b"", timeout: float | None = None) -> tuple[dict[str, Any], bytes]:
    try:
      return self._rpc(metadata, data, timeout)
    except StageError as error:
      if error.code != "PEER_UNAVAILABLE":
        raise
      try:
        return self._rpc(metadata, data, timeout)
      except StageError as retry_error:
        raise retry_error from error

  def _session_rpc(self, ref: SessionRef, metadata: dict[str, Any], data: bytes = b"") -> tuple[dict[str, Any], bytes]:
    with self._session_lock:
      connection = self._session_connections.get(ref)
      if connection is None:
        connection = _RPCConnection(self.endpoint, self.tls_context, self.timeout, self.allow_insecure_lan)
        self._session_connections[ref] = connection
    try:
      return connection.request(metadata, data)
    except StageError as error:
      if error.code != "PEER_UNAVAILABLE":
        raise
      try:
        return connection.request(metadata, data)
      except StageError as retry_error:
        raise retry_error from error

  def _drop_session_connection(self, ref: SessionRef) -> None:
    with self._session_lock:
      connection = self._session_connections.pop(ref, None)
    if connection is not None:
      connection.close()

  def health(self) -> WorkerHealth:
    response, _ = self._rpc({"op": "health"}, timeout=min(self.timeout, STATUS_TIMEOUT))
    if response.get("node_id") != self.endpoint.node_id:
      raise StageError("WRONG_NODE", f"expected node {self.endpoint.node_id}, received {response.get('node_id')}")
    if _spec(response["spec"]) != self.spec:
      raise StageError("WRONG_STAGE", "remote node serves a different model manifest or block range")
    if not isinstance(response.get("hardware"), dict) or not isinstance(response.get("device"), str):
      raise StageError("INVALID_HEALTH", "remote node did not report hardware and device information")
    gpu_contribution_bytes = response.get("gpu_contribution_bytes")
    if gpu_contribution_bytes is not None and (type(gpu_contribution_bytes) is not int or gpu_contribution_bytes < 0):
      raise StageError("INVALID_HEALTH", "remote node reported an invalid GPU contribution")
    self.node_id, self.device, self.hardware = response["node_id"], response["device"], response["hardware"]
    self.gpu_contribution_bytes = gpu_contribution_bytes
    options = response.get("device_options", [])
    if not isinstance(options, list) or any(not isinstance(item, dict) or not isinstance(item.get("device"), str)
                                            for item in options):
      raise StageError("INVALID_HEALTH", "remote node reported invalid device options")
    self.device_options = options
    self.supports_configuration = response.get("supports_configuration") is True
    self._session_health_available = response.get("session_health_supported") is True
    return WorkerHealth(**response["health"])

  def session_instance(self) -> str:
    if self._session_health_available is False:
      return self.health().worker_instance
    try:
      response, _ = self._rpc({"op": "session-health"}, timeout=min(self.timeout, STATUS_TIMEOUT))
    except StageError as error:
      if error.code != "UNKNOWN_OPERATION":
        raise
      self._session_health_available = False
      return self.health().worker_instance
    if response.get("node_id") != self.endpoint.node_id:
      raise StageError("WRONG_NODE", f"expected node {self.endpoint.node_id}, received {response.get('node_id')}")
    if _spec(response["spec"]) != self.spec:
      raise StageError("WRONG_STAGE", "remote node serves a different model manifest or block range")
    health = response.get("health", {})
    worker_instance = health.get("worker_instance") if isinstance(health, dict) else None
    if not isinstance(worker_instance, str) or not worker_instance:
      raise StageError("INVALID_HEALTH", "remote node did not report its worker instance")
    self._session_health_available = True
    return worker_instance

  def configure(self, device: str, gpu_contribution_bytes: int) -> dict[str, Any]:
    if not self.supports_configuration:
      raise StageError("CONFIGURATION_UNAVAILABLE", "remote node does not support dashboard configuration")
    response, _ = self._rpc({"op": "configure", "device": device,
                             "gpu_contribution_bytes": gpu_contribution_bytes},
                            timeout=max(self.timeout, CONFIGURATION_TIMEOUT))
    if response.get("device") != device or not isinstance(response.get("hardware"), dict):
      raise StageError("INVALID_CONFIGURATION", "remote node returned invalid configuration metadata")
    contribution = response.get("gpu_contribution_bytes")
    if contribution is not None and (type(contribution) is not int or contribution < 0):
      raise StageError("INVALID_CONFIGURATION", "remote node returned an invalid GPU contribution")
    self.device, self.hardware, self.gpu_contribution_bytes = device, response["hardware"], contribution
    return response

  def open_session(self, opened: OpenSession) -> bool:
    with self._open_lock:
      cached = self._opened.get(opened.ref)
      same_intent = cached is not None and cached[0] == opened
      wire = cached[1] if same_intent else _encode_open(opened)
      was_pending = same_intent and cached[2] is None
      new_intent = not same_intent
      if not same_intent:
        self._opened[opened.ref] = (opened, wire, None)
      metadata = {"op": "open", "opened": wire}
      try:
        response, _ = self._session_rpc(opened.ref, metadata)
      except StageError as error:
        if error.code != "PEER_UNAVAILABLE":
          if cached is None:
            self._opened.pop(opened.ref, None)
          else:
            self._opened[opened.ref] = cached
          raise
        try:
          self._rpc_retry({"op": "close", "ref": _metadata_ref(opened.ref)}, timeout=min(self.timeout, STATUS_TIMEOUT))
        except StageError:
          pass
        self._drop_session_connection(opened.ref)
        self._opened.pop(opened.ref, None)
        raise error
      owned = new_intent or was_pending or bool(response["opened"])
      self._opened[opened.ref] = (opened, wire, owned)
      return owned

  def step(self, request: Step) -> StepResult:
    response, data = self._session_rpc(request.ref, {"op": "step", "step": _encode_step(request)}, request.payload.data)
    return replace(_result(response["result"], data), stage_timings=_stage_timings(response.get("stage_timings")))

  def forward_step(self, request: Step, hops: tuple[tuple[NodeEndpoint, StepCall], ...]) -> StepResult:
    if len(hops) > MAX_CHAIN_HOPS:
      raise ValueError(f"route can contain at most {MAX_CHAIN_HOPS} downstream nodes")
    metadata = {"op": "chain", "step": _encode_step(request), "hops": [_encode_call(endpoint, call) for endpoint, call in hops]}
    response, data = self._session_rpc(request.ref, metadata, request.payload.data)
    return replace(_result(response["result"], data), stage_timings=_stage_timings(response.get("stage_timings")))

  def close_session(self, ref: SessionRef) -> None:
    try:
      self._session_rpc(ref, {"op": "close", "ref": _metadata_ref(ref)})
      with self._open_lock:
        self._opened.pop(ref, None)
    finally:
      self._drop_session_connection(ref)

  def cancel_session(self, ref: SessionRef) -> None:
    try:
      self._session_rpc(ref, {"op": "cancel", "ref": _metadata_ref(ref)})
      with self._open_lock:
        self._opened.pop(ref, None)
    finally:
      self._drop_session_connection(ref)

  def memory_usage(self) -> dict[str, Any]:
    response, _ = self._rpc({"op": "memory"}, timeout=min(self.timeout, STATUS_TIMEOUT))
    return response["memory"]

  def shutdown(self) -> None:
    """A gateway cannot stop a user-owned node process."""
    with self._session_lock:
      connections, self._session_connections = tuple(self._session_connections.values()), {}
    for connection in connections:
      connection.close()

def _serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
  if any(value is not None for value in (args.tls_ca, args.tls_cert, args.tls_key)) and not all(
    value is not None for value in (args.tls_ca, args.tls_cert, args.tls_key)
  ):
    parser.error("--tls-ca, --tls-cert, and --tls-key must be provided together")
  if args.allow_insecure_lan and args.tls_ca:
    parser.error("--allow-insecure-lan cannot be combined with TLS")
  try:
    if args.gpu_contribution_mib is not None and args.gpu_contribution_bytes is not None:
      parser.error("GPU contribution may be set in MiB or bytes, not both")
    if args.gpu_contribution_mib is not None or args.gpu_contribution_bytes is not None:
      if args.gpu_contribution_mib is not None and args.gpu_contribution_mib < 1:
        parser.error("--gpu-contribution-mib must be positive when set")
      if args.gpu_contribution_bytes is not None and args.gpu_contribution_bytes < 1:
        parser.error("saved GPU contribution must be positive when set")
      if not args.device.upper().startswith("CUDA"):
        parser.error("--gpu-contribution-mib requires a CUDA device")
    os.environ["DEV"] = args.device
    from pool.model import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path, check_manifest, ensure_model

    manifest_path = args.manifest or DEFAULT_MANIFEST
    model_path = args.gguf or DEFAULT_MODEL_CACHE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    add_tinygrad_path(manifest["tinygrad_commit"])
    if args.seed_from:
      from pool.seed import fetch_model_from_seed
      seed_tls = client_context(args.tls_cert, args.tls_key, args.tls_ca) if args.tls_ca else None
      print(f"Fetching the pinned model from seed peer {args.seed_from}...", flush=True)
      fetch_model_from_seed(manifest_path, model_path, args.seed_from, seed_tls, args.allow_insecure_lan,
                            progress=lambda done, total: print(f"verified piece {done}/{total}", flush=True)
                            if done == total or done % 16 == 0 else None)
    else:
      ensure_model(manifest_path, model_path)
    digest = check_manifest(manifest_path, model_path)
    from pool.runtime import cpu_specs
    from pool.worker import start_worker

    specs = cpu_specs(manifest, digest)
    if not 0 <= args.range_index < len(specs):
      raise ValueError(f"range index must be between 0 and {len(specs) - 1}")
    spec = specs[args.range_index]
    worker = start_worker(model_path, spec, device=args.device)
    hardware = worker.hardware
    gpu_contribution_bytes = None
    minimum_gpu_bytes = _stage_gpu_minimum(manifest, spec)
    if args.device.upper().startswith("CUDA"):
      processes, gpus = nvidia_memory_usage()
      current_vram = processes.get(worker.pid, minimum_gpu_bytes)
      gpu = next((item for item in gpus if item["device_id"] == hardware.get("device_id")), None)
      maximum = 0 if gpu is None else max(0, int(gpu["free_bytes"]) + current_vram - GPU_SAFETY_RESERVE_BYTES)
      requested_budget = args.gpu_contribution_bytes
      if requested_budget is None and args.gpu_contribution_mib is not None:
        requested_budget = args.gpu_contribution_mib * 1024 ** 2
      gpu_contribution_bytes = max(current_vram, minimum_gpu_bytes) if requested_budget is None else requested_budget
      if gpu_contribution_bytes < current_vram or gpu_contribution_bytes < minimum_gpu_bytes:
        worker.shutdown()
        parser.error(f"GPU contribution must be at least {max(current_vram, minimum_gpu_bytes) // 1024 ** 2} MiB for this range")
      if gpu_contribution_bytes > maximum:
        worker.shutdown()
        parser.error(f"GPU contribution exceeds the current safe limit of {maximum // 1024 ** 2} MiB")
    device_options = _node_device_options(args.device, hardware, minimum_gpu_bytes)
    def worker_factory(device):
      return start_worker(model_path, spec, device=device)
    def configuration_changed(device, budget_bytes):
      if args.settings_path is None:
        return
      from pool.cli import _save_runtime_settings
      _save_runtime_settings(args.settings_path, device, budget_bytes)

    local_server_context = server_context(args.tls_cert, args.tls_key, args.tls_ca) if args.tls_ca else None
    local_client_context = client_context(args.tls_cert, args.tls_key, args.tls_ca) if args.tls_ca else None
    node = NodeServer((args.host, args.port), worker, node_id=args.node_id, device=args.device,
                      hardware=hardware, server_context=local_server_context,
                      client_context=local_client_context, allow_insecure_lan=args.allow_insecure_lan,
                      gpu_contribution_bytes=gpu_contribution_bytes, device_options=device_options,
                      worker_factory=worker_factory, configuration_callback=configuration_changed)
    print(f"Pool node {node.node_id} serving {spec.address.range_id} ({spec.start_block}:{spec.end_block}) "
          f"at {node.address[0]}:{node.address[1]} on {args.device}", flush=True)
    try:
      node.serve_forever()
    except KeyboardInterrupt:
      pass
    finally:
      node.shutdown()
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    print(f"node startup failed: {error}", file=__import__("sys").stderr)
    return 1

def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  serve = commands.add_parser("serve", help="verify and serve one model range as a user-run P2P node")
  serve.add_argument("--gguf", type=Path, help="verified model artifact; defaults to the tinygrad download cache")
  serve.add_argument("--manifest", type=Path, help="model manifest; defaults to the pinned SmolLM2 profile")
  serve.add_argument("--range-index", type=int, required=True, help="zero-based manifest range hosted by this node")
  serve.add_argument("--host", default=DEFAULT_HOST, help="listen address (loopback by default)")
  serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="listen port")
  serve.add_argument("--node-id", default=None, help="stable node identity; defaults to a random ID for this process")
  serve.add_argument("--device", default="CPU", help="tinygrad device, such as CPU or CUDA:PTX")
  serve.add_argument("--gpu-contribution-mib", type=int, help="maximum VRAM contribution budget for this GPU node, in MiB")
  serve.add_argument("--gpu-contribution-bytes", type=int, help=argparse.SUPPRESS)
  serve.add_argument("--seed-from", help="comma-separated seed peers; fetch a missing pinned model")
  serve.add_argument("--settings-path", type=Path, help=argparse.SUPPRESS)
  serve.add_argument("--tls-ca", type=Path, help="CA certificate used to authenticate peers")
  serve.add_argument("--tls-cert", type=Path, help="this node's TLS certificate")
  serve.add_argument("--tls-key", type=Path, help="private key matching --tls-cert")
  serve.add_argument("--allow-insecure-lan", action="store_true", help="allow unencrypted node RPC on a trusted development LAN")
  args = parser.parse_args(argv)
  if args.command == "serve":
    return _serve(args, serve)
  return 2

if __name__ == "__main__":
  raise SystemExit(main())
