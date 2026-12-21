"""Spawned device stage workers with a bounded loopback-only transport."""

import json
import multiprocessing
import socket
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from pool.protocol import (
  OpenSession, Payload, SessionRef, StageAddress, StageError, StageSpec, Step, StepResult, WorkerHealth,
)

_MAX_FRAME = 64 * 1024 * 1024
MAX_PENDING_CONNECTIONS = 1
_FRAME = struct.Struct("!I")

def _address(value: dict[str, Any]) -> StageAddress:
  return StageAddress(**value)

def _spec(value: dict[str, Any]) -> StageSpec:
  return StageSpec(_address(value["address"]), **{key: item for key, item in value.items() if key != "address"})

def _ref(value: dict[str, Any]) -> SessionRef:
  return SessionRef(_address(value["stage"]), **{key: item for key, item in value.items() if key != "stage"})

def _opened(value: dict[str, Any]) -> OpenSession:
  return OpenSession(_ref(value["ref"]), value["batch_size"], value["max_context"], value["expires_ns"])

def _payload(value: dict[str, Any], data: bytes) -> Payload:
  return Payload(value["dtype"], tuple(value["shape"]), data)

def _step(value: dict[str, Any], data: bytes) -> Step:
  return Step(_ref(value["ref"]), value["index"], value["position"], value["operation"],
              _payload(value["payload"], data), value["deadline_ns"])

def _metadata_payload(payload: Payload) -> dict[str, Any]:
  return {"dtype": payload.dtype, "shape": payload.shape}

def _metadata_ref(ref: SessionRef) -> dict[str, Any]:
  return asdict(ref)

def process_memory_usage(pid: int) -> dict[str, int | None]:
  """Read current RSS, lifetime peak RSS, and proportional set size on Linux."""
  values: dict[str, int | None] = {"rss_bytes": None, "peak_rss_bytes": None, "pss_bytes": None}
  try:
    with open(f"/proc/{pid}/status", encoding="utf-8") as status:
      for line in status:
        if line.startswith("VmRSS:"):
          values["rss_bytes"] = int(line.split()[1]) * 1024
        elif line.startswith("VmHWM:"):
          values["peak_rss_bytes"] = int(line.split()[1]) * 1024
  except (FileNotFoundError, PermissionError, ValueError):
    pass
  try:
    with open(f"/proc/{pid}/smaps_rollup", encoding="utf-8") as rollup:
      for line in rollup:
        if line.startswith("Pss:"):
          values["pss_bytes"] = int(line.split()[1]) * 1024
          break
  except (FileNotFoundError, PermissionError, ValueError):
    pass
  return values

def nvidia_memory_usage() -> tuple[dict[int, int], list[dict[str, str | int]]]:
  try:
    gpu_result = subprocess.run(
      ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
       "--format=csv,noheader,nounits"],
      capture_output=True, text=True, check=True, timeout=5)
    app_result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=5)
  except (FileNotFoundError, subprocess.SubprocessError):
    return {}, []
  devices = []
  for line in gpu_result.stdout.splitlines():
    fields = [field.strip() for field in line.split(",")]
    if len(fields) == 6 and all(field.isdigit() for field in (fields[0], fields[3], fields[4], fields[5])):
      devices.append({"index": int(fields[0]), "device_id": fields[1], "name": fields[2],
                      "total_bytes": int(fields[3]) * 1024 ** 2, "used_bytes": int(fields[4]) * 1024 ** 2,
                      "free_bytes": int(fields[5]) * 1024 ** 2})
  processes = {}
  for line in app_result.stdout.splitlines():
    fields = [field.strip() for field in line.split(",")]
    if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit():
      processes[int(fields[0])] = int(fields[1]) * 1024 ** 2
  return processes, devices

def worker_hardware(device: str) -> dict[str, str | int | None]:
  kind = device.split(":", 1)[0].upper()
  if kind == "CPU":
    name = "Host CPU"
    try:
      with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
        name = next((line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name")), name)
    except (FileNotFoundError, PermissionError, StopIteration):
      pass
    threads = multiprocessing.cpu_count()
    return {"kind": kind, "name": name, "capacity": f"{threads} logical threads",
            "label": f"CPU · {name} · {threads} threads"}
  if kind == "CUDA":
    try:
      result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=5)
      device_index = device.partition(":")[2]
      wanted_index = int(device_index) if device_index.isdigit() else 0
      row = next(line for line in result.stdout.splitlines() if line.split(",", 1)[0].strip() == str(wanted_index))
      index, device_id, name, memory_mb = (part.strip() for part in row.split(",", 3))
      memory_bytes = int(memory_mb) * 1024 * 1024
      memory_gb = memory_bytes / (1024 ** 3)
      return {"kind": "GPU", "name": name, "index": int(index), "device_id": device_id,
              "capacity_bytes": memory_bytes,
              "label": f"GPU · {device} · {name} · {memory_gb:.1f} GB VRAM"}
    except (FileNotFoundError, IndexError, StopIteration, ValueError, subprocess.SubprocessError):
      return {"kind": "GPU", "name": "CUDA device", "label": f"GPU · {device} · CUDA device"}
  return {"kind": kind, "name": device, "label": f"{kind} · {device}"}

def _send(sock: socket.socket, metadata: dict[str, Any], data: bytes = b"") -> None:
  header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
  body = struct.pack("!I", len(header)) + header + data
  if len(body) > _MAX_FRAME:
    raise ValueError("loopback frame exceeds the 64 MiB limit")
  sock.sendall(_FRAME.pack(len(body)) + body)

def _recv_exact(sock: socket.socket, size: int) -> bytes:
  parts = bytearray()
  while len(parts) < size:
    chunk = sock.recv(size - len(parts))
    if not chunk:
      raise ConnectionError("loopback peer closed a partial frame")
    parts.extend(chunk)
  return bytes(parts)

def _recv(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
  size = _FRAME.unpack(_recv_exact(sock, _FRAME.size))[0]
  if not 4 <= size <= _MAX_FRAME:
    raise ValueError("invalid loopback frame length")
  body = _recv_exact(sock, size)
  header_size = struct.unpack("!I", body[:4])[0]
  if header_size > len(body) - 4:
    raise ValueError("invalid loopback JSON header length")
  metadata = json.loads(body[4:4 + header_size])
  if not isinstance(metadata, dict):
    raise ValueError("loopback message metadata must be an object")
  return metadata, body[4 + header_size:]

def _reply(sock: socket.socket, action: Any) -> None:
  try:
    metadata, data = action()
  except StageError as error:
    metadata, data = {"ok": False, "error": {"code": error.code, "message": str(error)}}, b""
  except Exception as error:
    metadata, data = {"ok": False, "error": {"code": "WORKER_ERROR", "message": str(error)}}, b""
  else:
    metadata = {"ok": True, **metadata}
  try:
    _send(sock, metadata, data)
  except OSError:
    pass

def _worker_main(gguf: str, encoded_spec: dict[str, Any], device: str, startup: Any) -> None:
  import os

  server: socket.socket | None = None
  try:
    os.environ["DEV"] = device
    from pool.runtime import _stage_worker, load_range
    from tinygrad import Device

    spec = _spec(encoded_spec)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(MAX_PENDING_CONNECTIONS)
    server.settimeout(0.25)
    model = load_range(Path(gguf), spec.start_block, spec.end_block, spec.max_context, Device.DEFAULT)
    worker = _stage_worker(model, spec)
    health = worker.health()
    startup.send({"ok": True, "port": server.getsockname()[1], "worker_instance": health.worker_instance,
                  "hardware": worker_hardware(device)})
    while True:
      try:
        conn, _ = server.accept()
      except socket.timeout:
        continue
      with conn:
        conn.settimeout(30.0)
        try:
          request, data = _recv(conn)
          operation = request.get("op")
          if operation == "shutdown":
            _send(conn, {"ok": True})
            return
          if operation == "health":
            _reply(conn, lambda: ({"health": asdict(worker.health())}, b""))
          elif operation == "open":
            opened = _opened(request["opened"])
            _reply(conn, lambda: ({"opened": worker.open_session(opened)}, b""))
          elif operation == "step":
            step = _step(request["step"], data)
            def do_step() -> tuple[dict[str, Any], bytes]:
              result = worker.step(step)
              return ({"result": {"ref": asdict(result.ref), "index": result.index,
                                   "next_position": result.next_position,
                                   "payload": _metadata_payload(result.payload), "replayed": result.replayed}},
                      result.payload.data)
            _reply(conn, do_step)
          elif operation in ("close", "cancel"):
            ref = _ref(request["ref"])
            method = worker.close_session if operation == "close" else worker.cancel_session
            _reply(conn, lambda: (method(ref) or {}, b""))
          else:
            _send(conn, {"ok": False, "error": {"code": "UNKNOWN_OPERATION", "message": "unknown RPC operation"}})
        except Exception as error:
          try:
            _send(conn, {"ok": False, "error": {"code": "BAD_REQUEST", "message": str(error)}})
          except OSError:
            pass
  except BaseException as error:
    try:
      startup.send({"ok": False, "error": f"{type(error).__name__}: {error}"})
    except (BrokenPipeError, EOFError, OSError):
      pass
    return
  finally:
    if server is not None:
      server.close()
    startup.close()

class LoopbackWorkerClient:
  """Synchronous RPC client for one spawned local stage worker."""

  def __init__(self, spec: StageSpec, process: multiprocessing.Process, port: int, device: str,
               hardware: dict[str, str | int | None], timeout: float):
    self.spec, self._process, self._port = spec, process, port
    self.device, self.hardware, self.timeout = device, hardware, timeout
    self.pid = process.pid
    self._lock = Lock()

  def _rpc(self, metadata: dict[str, Any], data: bytes = b"") -> tuple[dict[str, Any], bytes]:
    with self._lock:
      if not self._process.is_alive():
        raise ConnectionError("loopback worker process is not running")
      with socket.create_connection(("127.0.0.1", self._port), timeout=self.timeout) as conn:
        conn.settimeout(self.timeout)
        _send(conn, metadata, data)
        response, payload = _recv(conn)
      if not response.get("ok"):
        error = response.get("error", {})
        raise StageError(str(error.get("code", "REMOTE_ERROR")), str(error.get("message", "remote worker failed")))
      return response, payload

  def health(self) -> WorkerHealth:
    response, _ = self._rpc({"op": "health"})
    return WorkerHealth(**response["health"])

  def open_session(self, opened: OpenSession) -> bool:
    response, _ = self._rpc({"op": "open", "opened": asdict(opened)})
    return bool(response["opened"])

  def step(self, request: Step) -> StepResult:
    metadata = {"op": "step", "step": {"ref": _metadata_ref(request.ref), "index": request.index,
                "position": request.position, "operation": request.operation,
                "payload": _metadata_payload(request.payload), "deadline_ns": request.deadline_ns}}
    response, data = self._rpc(metadata, request.payload.data)
    result = response["result"]
    payload = _payload(result["payload"], data)
    return StepResult(_ref(result["ref"]), result["index"], result["next_position"], payload, result["replayed"])

  def close_session(self, ref: SessionRef) -> None:
    self._rpc({"op": "close", "ref": _metadata_ref(ref)})

  def cancel_session(self, ref: SessionRef) -> None:
    self._rpc({"op": "cancel", "ref": _metadata_ref(ref)})

  def memory_usage(self) -> dict[str, int | None]:
    return process_memory_usage(self.pid)

  def shutdown(self) -> None:
    if self._process.is_alive():
      try:
        self._rpc({"op": "shutdown"})
      except (OSError, StageError, TimeoutError, ConnectionError, ValueError):
        pass
      self._process.join(timeout=self.timeout)
      if self._process.is_alive():
        self._process.terminate()
        self._process.join(timeout=self.timeout)
    else:
      self._process.join(timeout=0)

def start_worker(gguf: str | Path, spec: StageSpec, device: str = "CPU", timeout: float = 60.0) -> LoopbackWorkerClient:
  """Start one range worker on CPU or a tinygrad accelerator and wait for model loading."""
  if timeout <= 0:
    raise ValueError("timeout must be positive")
  context = multiprocessing.get_context("spawn")
  parent, child = context.Pipe(duplex=False)
  process = context.Process(target=_worker_main, args=(str(gguf), asdict(spec), device, child), daemon=True)
  try:
    process.start()
    child.close()
    if not parent.poll(timeout):
      raise TimeoutError("loopback worker did not finish loading before the startup timeout")
    try:
      status = parent.recv()
    except EOFError as error:
      raise RuntimeError("loopback worker exited before reporting startup status") from error
  except BaseException:
    child.close()
    parent.close()
    if process.pid is not None and process.is_alive():
      process.terminate()
      process.join(timeout=timeout)
    raise
  parent.close()
  if not isinstance(status, dict) or not status.get("ok"):
    process.join(timeout=timeout)
    if process.is_alive():
      process.terminate()
      process.join(timeout=timeout)
    detail = status.get("error", "invalid startup response") if isinstance(status, dict) else "invalid startup response"
    raise RuntimeError(f"loopback worker startup failed: {detail}")
  port = status.get("port")
  if type(port) is not int or not 0 < port < 65536:
    process.terminate()
    process.join(timeout=timeout)
    raise RuntimeError("loopback worker returned an invalid TCP port")
  hardware = status.get("hardware")
  if not isinstance(hardware, dict):
    process.terminate()
    process.join(timeout=timeout)
    raise RuntimeError("loopback worker did not identify its hardware")
  return LoopbackWorkerClient(spec, process, port, device, hardware, timeout)
