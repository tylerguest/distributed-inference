"""Serve an OpenAI-compatible chat API over the local Pool worker route."""

import argparse
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import sys
from threading import BoundedSemaphore, Lock
import time
from typing import Any, Iterator
from uuid import uuid4

from pool.compare_ranges import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path
from pool.loopback import nvidia_memory_usage
from pool.resource_budget import GPU_SAFETY_RESERVE_BYTES, MIB, available_gpu_budget, gpu_plan
from pool.stage_protocol import StageError
from scripts.check_model_manifest import check_manifest

@dataclass(frozen=True)
class PreparedChat:
  prompt_ids: tuple[int, ...]
  max_tokens: int
  model: str
  stream: bool
  include_usage: bool

class GatewayError(Exception):
  def __init__(self, message: str, status: int = 400, code: str = "invalid_request", param: str | None = None):
    super().__init__(message)
    self.status, self.code, self.param = status, code, param

@dataclass
class IdempotencyRecord:
  fingerprint: str
  state: str
  value: Any = None
  updated: float = 0.0
  value_bytes: int = 0

class PoolGateway:
  idempotency_ttl = 600
  max_idempotency_entries = 128
  max_idempotency_bytes = 8 * 1024 * 1024

  def __init__(self, model_id: str, tokenizer: Any, template: Any, route: Any, *, max_active_requests: int = 1,
               max_request_bytes: int = 1_048_576, default_max_tokens: int = 32, manifest: dict | None = None,
               gpu_budget_bytes: int = 0, route_builder: Callable[[int], Any] | None = None):
    if max_active_requests < 1 or max_request_bytes < 1 or default_max_tokens < 1:
      raise ValueError("gateway limits must be positive")
    self.model_id, self.tokenizer, self.template, self.route = model_id, tokenizer, template, route
    self.manifest, self.gpu_budget_bytes, self.route_builder = manifest, gpu_budget_bytes, route_builder
    self.max_request_bytes, self.default_max_tokens = max_request_bytes, default_max_tokens
    self.admission = BoundedSemaphore(max_active_requests)
    self._idempotency: OrderedDict[str, IdempotencyRecord] = OrderedDict()
    self._idempotency_lock = Lock()
    self._idempotency_bytes = 0
    self._status_lock = Lock()
    self._route_lock = Lock()
    self._active_requests = 0
    self._last_stage_events: dict[str, dict[str, Any]] = {}

  def _messages(self, value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
      raise GatewayError("messages must be a nonempty array", param="messages")
    messages = []
    for index, item in enumerate(value):
      if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
        raise GatewayError(f"messages[{index}] must use system, user, or assistant role", param="messages")
      content = item.get("content", "")
      if content is None:
        content = ""
      elif isinstance(content, list):
        if not all(isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) for part in content):
          raise GatewayError("only text message content is supported", param="messages")
        content = "".join(part["text"] for part in content)
      if not isinstance(content, str):
        raise GatewayError(f"messages[{index}].content must be text", param="messages")
      if "tool_calls" in item or item.get("tool_call_id") is not None:
        raise GatewayError("tool messages are not supported yet", param="messages")
      messages.append({"role": item["role"], "content": content})
    return messages

  def prepare(self, body: Any) -> PreparedChat:
    if not isinstance(body, dict):
      raise GatewayError("request body must be a JSON object")
    model = body.get("model")
    if model != self.model_id:
      raise GatewayError(f"model '{model}' is unavailable", status=404, code="model_not_found", param="model")
    unsupported = ("tools", "tool_choice", "stop", "response_format", "logit_bias", "presence_penalty", "frequency_penalty",
                   "seed", "logprobs", "top_logprobs", "parallel_tool_calls")
    for key in unsupported:
      if key in body:
        raise GatewayError(f"'{key}' is not supported by this Pool gateway", code="unsupported_parameter", param=key)
    if type(body.get("stream", False)) is not bool:
      raise GatewayError("stream must be a boolean", param="stream")
    temperature = body.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature != 0:
      raise GatewayError("only greedy temperature=0 generation is supported", code="unsupported_parameter", param="temperature")
    top_p = body.get("top_p", 1.0)
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or top_p != 1:
      raise GatewayError("only top_p=1 is supported", code="unsupported_parameter", param="top_p")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
      raise GatewayError("only one completion is supported", code="unsupported_parameter", param="n")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", self.default_max_tokens))
    if type(max_tokens) is not int or not 1 <= max_tokens <= self.route.max_context:
      raise GatewayError("max_tokens must be a positive integer within the model context", param="max_tokens")
    stream_options = body.get("stream_options", {})
    if not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"}:
      raise GatewayError("stream_options only supports include_usage", param="stream_options")
    include_usage = stream_options.get("include_usage", False)
    if type(include_usage) is not bool:
      raise GatewayError("stream_options.include_usage must be a boolean", param="stream_options")
    messages = self._messages(body.get("messages"))
    try:
      rendered = self.template.render(messages=messages, tools=None, add_generation_prompt=True, preserve_thinking=True)
      prompt_ids = tuple(self.tokenizer.encode(rendered))
    except Exception as error:
      raise GatewayError(f"could not render or tokenize messages: {error}", code="invalid_messages", param="messages") from error
    if not prompt_ids or len(prompt_ids) + max_tokens - 1 > self.route.max_context:
      raise GatewayError("prompt and completion exceed the model context limit", code="context_length_exceeded", param="messages")
    return PreparedChat(prompt_ids, max_tokens, model, body.get("stream", False), include_usage)

  def generate(self, request: PreparedChat, request_id: str) -> Iterator[int]:
    for token in self.route.generate(request.prompt_ids, request.max_tokens, stop_token_id=self.tokenizer.eos_id, request_id=request_id,
                                     on_event=self.record_stage_event):
      if self.tokenizer.is_end(token):
        return
      yield token

  def record_stage_event(self, event: Any) -> None:
    with self._status_lock:
      self._last_stage_events[event.range_id] = {"operation": event.operation, "step": event.step, "position": event.position,
        "next_position": event.next_position, "output_shape": event.output_shape, "elapsed_ms": round(event.elapsed_ms, 2)}

  def admit_request(self) -> bool:
    if not self._route_lock.acquire(blocking=False):
      return False
    try:
      if not self.admission.acquire(blocking=False):
        return False
      with self._status_lock:
        self._active_requests += 1
      return True
    finally:
      self._route_lock.release()

  def request_finished(self) -> None:
    with self._status_lock:
      self._active_requests -= 1
    self.admission.release()

  @staticmethod
  def _shutdown_route(route: Any) -> None:
    for worker in route.workers:
      shutdown = getattr(worker, "shutdown", None)
      if callable(shutdown):
        shutdown()

  def apply_vram_budget(self, budget_mib: int) -> dict[str, Any]:
    if type(budget_mib) is not int or budget_mib < 0:
      raise GatewayError("budget_mib must be a nonnegative integer", param="budget_mib")
    if self.route_builder is None or self.manifest is None:
      raise GatewayError("live VRAM contribution changes are unavailable", status=503, code="configuration_unavailable")
    if not self._route_lock.acquire(blocking=False):
      raise GatewayError("the worker route is already being reconfigured", status=409, code="route_busy")
    try:
      with self._status_lock:
        if self._active_requests:
          raise GatewayError("finish the active request before changing VRAM contribution", status=409, code="route_busy")
      current_gpu_vram = 0
      gpu_processes, gpus = nvidia_memory_usage()
      for worker in self.route.workers:
        process = getattr(worker, "_process", None)
        if process is not None:
          current_gpu_vram += gpu_processes.get(process.pid, 0)
      current_budget_ceiling = ((self.gpu_budget_bytes + MIB - 1) // MIB) * MIB
      maximum = max(available_gpu_budget(gpus, current_gpu_vram), current_budget_ceiling)
      budget_bytes = budget_mib * MIB
      if budget_bytes > maximum:
        raise GatewayError(f"budget exceeds the current safe limit of {maximum // MIB} MiB", param="budget_mib")
      old_route, old_budget = self.route, self.gpu_budget_bytes
      self._shutdown_route(old_route)
      try:
        new_route = self.route_builder(budget_bytes)
      except Exception as error:
        try:
          self.route = self.route_builder(old_budget)
        except Exception as restore_error:
          self.route = old_route
          raise GatewayError(f"new route failed and the previous route could not be restored: {restore_error}",
                             status=503, code="route_reconfigure_failed") from error
        raise GatewayError(f"new route failed; previous contribution was restored: {error}",
                           status=503, code="route_reconfigure_failed") from error
      self.route, self.gpu_budget_bytes = new_route, budget_bytes
    finally:
      self._route_lock.release()
    return self.status()

  def status(self) -> dict[str, Any]:
    with self._route_lock:
      with self._status_lock:
        active_requests, last_events = self._active_requests, self._last_stage_events.copy()
      route = self.route
      gpu_processes, gpus = nvidia_memory_usage()
      workers = []
      devices = set()
      worker_gpu_vram = 0
      pool_gpu_vram_samples: list[int | None] = []
      pool_gpu_capacities: dict[str, int] = {}
      for worker in route.workers:
        spec = worker.spec
        device = getattr(worker, "device", "CPU")
        devices.add(device)
        process = getattr(worker, "_process", None)
        try:
          loaded = process.is_alive() if process is not None else worker.health().loaded
        except (ConnectionError, OSError, StageError, TimeoutError):
          loaded = False
        memory = worker.memory_usage() if callable(getattr(worker, "memory_usage", None)) else None
        if memory is not None and process is not None and device.split(":", 1)[0].upper() == "CUDA":
          memory["gpu_vram_bytes"] = gpu_processes.get(process.pid)
          if loaded:
            gpu_vram = memory["gpu_vram_bytes"]
            pool_gpu_vram_samples.append(gpu_vram)
            worker_gpu_vram += gpu_vram or 0
            hardware = getattr(worker, "hardware", {})
            capacity = hardware.get("capacity_bytes")
            if type(capacity) is int:
              identity = hardware.get("device_id") or f"{device}:{hardware.get('name')}:{capacity}"
              pool_gpu_capacities[identity] = capacity
        workers.append({"id": spec.address.range_id, "start_block": spec.start_block, "end_block": spec.end_block,
          "input_kind": spec.input_kind, "output_kind": spec.output_kind, "device": device,
          "hardware": getattr(worker, "hardware", {"label": device}),
          "status": "busy" if loaded and active_requests else
          "ready" if loaded else "offline", "memory": memory, "last_event": last_events.get(spec.address.range_id)})
      block_count = max((worker["end_block"] for worker in workers), default=0)
      route_status = "degraded" if any(worker["status"] == "offline" for worker in workers) else "busy" if active_requests else "ready"
      backend = " + ".join(sorted(devices)) if len(devices) > 1 else next(iter(devices), "CPU")
      if len(devices) > 1:
        backend = f"Mixed · {backend}"
      available_budget = available_gpu_budget(gpus, worker_gpu_vram)
      current_budget_ceiling = ((self.gpu_budget_bytes + MIB - 1) // MIB) * MIB
      maximum = max(available_budget, current_budget_ceiling)
      plan = gpu_plan(self.manifest, self.gpu_budget_bytes) if self.manifest is not None else None
      contribution = {"enabled": self.route_builder is not None and bool(gpus), "budget_bytes": self.gpu_budget_bytes,
        "max_budget_bytes": maximum, "available_budget_bytes": available_budget,
        "current_exceeds_available": self.gpu_budget_bytes > available_budget, "reserve_bytes": GPU_SAFETY_RESERVE_BYTES}
      if plan is not None:
        contribution.update({"gpu_blocks": plan.gpu_blocks, "block_count": plan.block_count,
          "estimated_bytes": plan.estimated_bytes, "base_bytes": plan.base_bytes, "per_block_bytes": plan.per_block_bytes})
      return {"status": route_status,
        "model": self.model_id, "backend": backend, "transport": "loopback TCP", "block_count": block_count,
        "max_context": route.max_context, "active_requests": active_requests, "worker_count": len(workers),
        "workers": workers, "gpus": gpus, "pool_gpu_worker_count": len(pool_gpu_vram_samples),
        "pool_gpu_vram_bytes": None if any(value is None for value in pool_gpu_vram_samples) else sum(pool_gpu_vram_samples),
        "pool_gpu_capacity_bytes": sum(pool_gpu_capacities.values()), "contribution": contribution}

  def claim_idempotency(self, key: str | None, fingerprint: str) -> Any:
    if key is None:
      return None
    if not key or len(key) > 128 or any(ord(char) < 33 or ord(char) > 126 for char in key):
      raise GatewayError("Idempotency-Key must be 1 to 128 visible ASCII characters", param="Idempotency-Key")
    now = time.monotonic()
    with self._idempotency_lock:
      for old_key, record in list(self._idempotency.items()):
        if record.state != "running" and now - record.updated > self.idempotency_ttl:
          self._remove_idempotency(old_key)
      record = self._idempotency.get(key)
      if record is not None:
        self._idempotency.move_to_end(key)
        record.updated = now
        if record.fingerprint != fingerprint:
          raise GatewayError("Idempotency-Key was already used for a different request", status=409, code="idempotency_conflict")
        if record.state == "complete":
          return record.value
        code = "idempotency_in_progress" if record.state == "running" else "idempotency_incomplete"
        raise GatewayError("request with this Idempotency-Key is not replayable yet", status=409, code=code)
      if len(self._idempotency) >= self.max_idempotency_entries:
        expired_key = next((old_key for old_key, old in self._idempotency.items() if old.state != "running"), None)
        if expired_key is None:
          raise GatewayError("Idempotency-Key cache is full", status=503, code="idempotency_cache_full")
        self._remove_idempotency(expired_key)
      self._idempotency[key] = IdempotencyRecord(fingerprint, "running", updated=now)
      return None

  def _remove_idempotency(self, key: str) -> None:
    record = self._idempotency.pop(key, None)
    if record is not None:
      self._idempotency_bytes -= record.value_bytes

  def unclaim_idempotency(self, key: str | None) -> None:
    if key is None:
      return
    with self._idempotency_lock:
      record = self._idempotency.get(key)
      if record is not None and record.state == "running":
        self._remove_idempotency(key)

  def complete_idempotency(self, key: str | None, value: Any) -> None:
    if key is None:
      return
    with self._idempotency_lock:
      record = self._idempotency.get(key)
      if record is not None and record.state == "running":
        value_bytes = sum(map(len, value["events"])) if value["stream"] else len(json.dumps(value).encode("utf-8"))
        if value_bytes > self.max_idempotency_bytes:
          record.state, record.updated = "aborted", time.monotonic()
          return
        for old_key, old in list(self._idempotency.items()):
          if self._idempotency_bytes + value_bytes <= self.max_idempotency_bytes:
            break
          if old_key != key and old.state != "running":
            self._remove_idempotency(old_key)
        if self._idempotency_bytes + value_bytes > self.max_idempotency_bytes:
          record.state, record.updated = "aborted", time.monotonic()
          return
        record.state, record.value, record.updated = "complete", value, time.monotonic()
        record.value_bytes = value_bytes
        self._idempotency_bytes += value_bytes

  def abort_idempotency(self, key: str | None) -> None:
    if key is None:
      return
    with self._idempotency_lock:
      record = self._idempotency.get(key)
      if record is not None and record.state == "running":
        record.state, record.value, record.updated = "aborted", None, time.monotonic()

  @staticmethod
  def request_id(key: str | None) -> str:
    return f"chatcmpl-{sha256(key.encode()).hexdigest()[:24]}" if key is not None else f"chatcmpl-{uuid4().hex[:24]}"

  @staticmethod
  def build_template(tokenizer: Any) -> Any:
    if not tokenizer.chat_template:
      raise RuntimeError("the model artifact has no chat template")
    try:
      import jinja2
    except ImportError as error:
      raise RuntimeError("install jinja2 to render this model's chat template") from error
    source = re.sub(r"(\{%-?\s*)(end)?generation\b", lambda match: match[1] + ("endif" if match[2] else "if true"),
                    tokenizer.chat_template)
    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    environment.filters["tojson"] = lambda obj, **kwargs: json.dumps(obj, **kwargs)
    environment.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(RuntimeError(message))
    environment.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    environment.globals["bos_token"] = tokenizer.decode([tokenizer.bos_id]) if tokenizer.bos_id is not None else ""
    environment.globals["eos_token"] = tokenizer.decode([tokenizer.eos_id])
    return environment.from_string(source)

class PoolRequestHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  server: "PoolHTTPServer"

  def log_message(self, format: str, *args: Any) -> None:
    return

  def _send_json(self, value: dict[str, Any], status: int = 200) -> None:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(encoded)))
    self.send_header("Connection", "close")
    self.end_headers()
    try:
      self.wfile.write(encoded)
    except OSError:
      pass

  def _send_error(self, error: GatewayError) -> None:
    value: dict[str, Any] = {"message": str(error), "type": "invalid_request_error", "code": error.code}
    if error.param is not None:
      value["param"] = error.param
    self._send_json({"error": value}, error.status)

  def do_GET(self) -> None:
    path = self.path.partition("?")[0]
    if path in ("/", "/dashboard"):
      encoded = Path(__file__).with_name("dashboard.html").read_bytes()
      self.send_response(200)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.send_header("Content-Length", str(len(encoded)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(encoded)
    elif path == "/api/status":
      self._send_json(self.server.service.status())
    elif path == "/v1/models":
      self._send_json({"object": "list", "data": [{"id": self.server.service.model_id, "object": "model"}]})
    elif path == "/health":
      self._send_json({"status": "ok", "model": self.server.service.model_id})
    else:
      self._send_error(GatewayError("endpoint not found", status=404, code="not_found"))

  def _read_body(self) -> Any:
    raw_length = self.headers.get("Content-Length")
    try:
      length = int(raw_length) if raw_length is not None else 0
    except ValueError as error:
      raise GatewayError("invalid Content-Length", status=400, code="invalid_request") from error
    if length <= 0:
      raise GatewayError("request body is empty", status=400, code="invalid_request")
    if length > self.server.service.max_request_bytes:
      raise GatewayError("request body exceeds the configured size limit", status=413, code="request_too_large")
    try:
      return json.loads(self.rfile.read(length))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
      raise GatewayError("request body must contain valid JSON", status=400, code="invalid_json") from error

  def _chunk(self, request_id: str, created: int, model: str, delta: dict[str, Any], finish_reason: str | None = None) -> dict:
    return {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

  def _write_event(self, value: dict[str, Any] | str, events: list[bytes] | None = None) -> None:
    data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    encoded = f"data: {data}\n\n".encode("utf-8")
    if events is not None:
      events.append(encoded)
    self.wfile.write(encoded)
    self.wfile.flush()

  def _usage(self, prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}

  def _client_disconnected(self) -> bool:
    try:
      return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
      return False
    except OSError:
      return True

  def _stream(self, request: PreparedChat, request_id: str, created: int) -> tuple[bool, tuple[bytes, ...]]:
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
    self.send_header("Cache-Control", "no-cache, no-transform")
    self.send_header("Connection", "close")
    self.send_header("X-Accel-Buffering", "no")
    self.end_headers()
    generation = self.server.service.generate(request, request_id)
    decoder = self.server.service.tokenizer.stream_decoder()
    events: list[bytes] = []
    completion_tokens, stopped, disconnected = 0, False, False
    try:
      self._write_event(self._chunk(request_id, created, request.model, {"role": "assistant"}), events)
      while True:
        if self._client_disconnected():
          disconnected = True
          break
        try:
          token = next(generation)
        except StopIteration:
          break
        if self.server.service.tokenizer.is_end(token):
          stopped = True
          break
        completion_tokens += 1
        text = decoder(token)
        if text:
          self._write_event(self._chunk(request_id, created, request.model, {"content": text}), events)
      if disconnected:
        return False, tuple(events)
      tail = decoder()
      if tail:
        self._write_event(self._chunk(request_id, created, request.model, {"content": tail}), events)
      finish_reason = "stop" if stopped else "length" if completion_tokens >= request.max_tokens else "stop"
      self._write_event(self._chunk(request_id, created, request.model, {}, finish_reason), events)
      if request.include_usage:
        self._write_event({"id": request_id, "object": "chat.completion.chunk", "created": created, "model": request.model,
                           "choices": [], "usage": self._usage(len(request.prompt_ids), completion_tokens)}, events)
      self._write_event("[DONE]", events)
      return True, tuple(events)
    except (BrokenPipeError, ConnectionResetError):
      return False, tuple(events)
    except Exception:
      error = {"error": {"message": "generation failed", "type": "server_error", "code": "generation_failed"}}
      try:
        self._write_event(error, events)
        self._write_event("[DONE]", events)
        return True, tuple(events)
      except OSError:
        return False, tuple(events)
    finally:
      generation.close()

  def _replay_stream(self, events: tuple[bytes, ...]) -> None:
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
    self.send_header("Cache-Control", "no-cache, no-transform")
    self.send_header("Connection", "close")
    self.send_header("X-Accel-Buffering", "no")
    self.end_headers()
    try:
      for event in events:
        self.wfile.write(event)
      self.wfile.flush()
    except OSError:
      pass

  def _complete(self, request: PreparedChat, request_id: str, created: int) -> dict[str, Any] | None:
    generation = self.server.service.generate(request, request_id)
    decoder = self.server.service.tokenizer.stream_decoder()
    tokens, pieces, stopped, disconnected = [], [], False, False
    try:
      while True:
        if self._client_disconnected():
          disconnected = True
          break
        try:
          token = next(generation)
        except StopIteration:
          break
        if self.server.service.tokenizer.is_end(token):
          stopped = True
          break
        tokens.append(token)
        if text := decoder(token):
          pieces.append(text)
      if tail := decoder():
        pieces.append(tail)
    finally:
      generation.close()
    if disconnected:
      return
    finish_reason = "stop" if stopped else "length" if len(tokens) >= request.max_tokens else "stop"
    response = {"id": request_id, "object": "chat.completion", "created": created, "model": request.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(pieces) or None},
                             "finish_reason": finish_reason}],
                "usage": self._usage(len(request.prompt_ids), len(tokens))}
    return response

  def do_POST(self) -> None:
    path = self.path.partition("?")[0]
    if path == "/api/contribution":
      if self.client_address[0] not in ("127.0.0.1", "::1"):
        self._send_error(GatewayError("VRAM contribution settings are local-only", status=403, code="local_only"))
        return
      try:
        body = self._read_body()
        if not isinstance(body, dict):
          raise GatewayError("request body must be a JSON object")
        self._send_json(self.server.service.apply_vram_budget(body.get("budget_mib")))
      except GatewayError as error:
        self._send_error(error)
      return
    if path != "/v1/chat/completions":
      self._send_error(GatewayError("endpoint not found", status=404, code="not_found"))
      return
    idempotency_key = None
    idempotency_claimed = False
    admitted = False
    try:
      body = self._read_body()
      prepared = self.server.service.prepare(body)
      idempotency_key = self.headers.get("Idempotency-Key")
      fingerprint = sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
      cached = self.server.service.claim_idempotency(idempotency_key, fingerprint)
      idempotency_claimed = idempotency_key is not None and cached is None
      request_id, created = self.server.service.request_id(idempotency_key), int(time.time())
      if cached is not None:
        if cached["stream"]:
          self._replay_stream(cached["events"])
        else:
          self._send_json(cached["response"])
        return
      if not self.server.service.admit_request():
        if idempotency_claimed:
          self.server.service.unclaim_idempotency(idempotency_key)
          idempotency_claimed = False
        self._send_error(GatewayError("the local Pool route is busy", status=429, code="server_busy"))
        return
      admitted = True
      if prepared.stream:
        finished, events = self._stream(prepared, request_id, created)
        if finished:
          self.server.service.complete_idempotency(idempotency_key, {"stream": True, "events": events})
      else:
        response = self._complete(prepared, request_id, created)
        if response is not None:
          self.server.service.complete_idempotency(idempotency_key, {"stream": False, "response": response})
          self._send_json(response)
    except GatewayError as error:
      if not self.wfile.closed:
        self._send_error(error)
    except StageError as error:
      status = 429 if error.code == "NO_CAPACITY" else 503
      if not self.wfile.closed:
        self._send_json({"error": {"message": str(error), "type": "server_error", "code": error.code}}, status)
    except (ConnectionError, TimeoutError, OSError):
      if not self.wfile.closed:
        self._send_json({"error": {"message": "Pool worker transport failed", "type": "server_error", "code": "worker_unavailable"}}, 503)
    except Exception:
      if not self.wfile.closed:
        self._send_json({"error": {"message": "Pool generation failed", "type": "server_error", "code": "generation_failed"}}, 500)
    finally:
      if idempotency_claimed:
        self.server.service.abort_idempotency(idempotency_key)
      if admitted:
        self.server.service.request_finished()

class PoolHTTPServer(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(self, address: tuple[str, int], service: PoolGateway):
    self.service = service
    super().__init__(address, PoolRequestHandler)

def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_MODEL_CACHE)
  parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8001)
  parser.add_argument("--shards", type=int, default=2, help="number of contiguous worker ranges (up to one per block)")
  parser.add_argument("--gpu-workers", type=int, default=0, help="put this many leading worker ranges on the GPU")
  parser.add_argument("--gpu-device", default="CUDA:PTX", help="tinygrad GPU device setting (default: CUDA:PTX)")
  parser.add_argument("--gpu-budget-mib", type=int, help="cap Pool's estimated VRAM use and assign blocks to fit")
  parser.add_argument("--max-active-requests", type=int, default=1)
  parser.add_argument("--max-request-bytes", type=int, default=1_048_576)
  parser.add_argument("--default-max-tokens", type=int, default=32)
  args = parser.parse_args()
  try:
    os.environ["DEV"] = "CPU"
    digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text())
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.coordinator import InProcessCoordinator, cpu_specs
    from pool.loopback import start_worker
    from tinygrad.llm.gguf import gguf_parse
    from tinygrad.llm.tokenizer import SimpleTokenizer

    tokenizer = SimpleTokenizer.from_gguf_kv(gguf_parse(args.gguf)[0])
    def make_route(budget_bytes: int) -> InProcessCoordinator:
      plan = gpu_plan(manifest, budget_bytes)
      if plan.gpu_blocks == 0:
        specs, devices = cpu_specs(manifest, digest, 1), ("CPU",)
      elif plan.gpu_blocks == plan.block_count:
        specs, devices = cpu_specs(manifest, digest, 1), (args.gpu_device,)
      else:
        specs = cpu_specs(manifest, digest, boundaries=(0, plan.gpu_blocks, plan.block_count))
        devices = (args.gpu_device, "CPU")
      if any(spec.max_context != manifest["proof"]["max_context"] for spec in specs):
        raise ValueError("worker route context differs from the manifest")
      workers = []
      try:
        for spec, device in zip(specs, devices):
          workers.append(start_worker(args.gguf, spec, device=device))
        return InProcessCoordinator(tuple(workers))
      except BaseException:
        for worker in workers:
          worker.shutdown()
        raise

    _, gpus = nvidia_memory_usage()
    maximum_budget = available_gpu_budget(gpus, 0)
    profile = gpu_plan(manifest, 2 ** 63 - 1)
    if args.gpu_budget_mib is not None:
      if args.gpu_budget_mib < 0:
        parser.error("--gpu-budget-mib must be nonnegative")
      initial_budget = args.gpu_budget_mib * MIB
      if initial_budget > maximum_budget:
        parser.error(f"--gpu-budget-mib exceeds the safe startup limit of {maximum_budget // MIB} MiB")
      route = make_route(initial_budget)
    else:
      initial_specs = cpu_specs(manifest, digest, args.shards)
      if not 0 <= args.gpu_workers <= len(initial_specs):
        parser.error("--gpu-workers must be between zero and --shards")
      gpu_blocks = sum(spec.end_block - spec.start_block for spec in initial_specs[:args.gpu_workers])
      initial_budget = 0 if gpu_blocks == 0 else profile.base_bytes + gpu_blocks * profile.per_block_bytes
      workers = []
      try:
        for index, spec in enumerate(initial_specs):
          device = args.gpu_device if index < args.gpu_workers else "CPU"
          workers.append(start_worker(args.gguf, spec, device=device))
        route = InProcessCoordinator(tuple(workers))
      except BaseException:
        for worker in workers:
          worker.shutdown()
        raise
    service = PoolGateway(manifest["model_id"], tokenizer, PoolGateway.build_template(tokenizer), route,
      max_active_requests=args.max_active_requests, max_request_bytes=args.max_request_bytes,
      default_max_tokens=args.default_max_tokens, manifest=manifest, gpu_budget_bytes=initial_budget,
      route_builder=make_route)
    try:
      with PoolHTTPServer((args.host, args.port), service) as server:
        print(f"Pool API ready at http://{args.host}:{args.port} for {manifest['model_id']} | "
              f"workers={','.join(worker.spec.address.range_id for worker in route.workers)} | "
              f"gpu_blocks={gpu_plan(manifest, initial_budget).gpu_blocks} | budget={initial_budget // MIB} MiB", flush=True)
        try:
          server.serve_forever()
        except KeyboardInterrupt:
          pass
    finally:
      PoolGateway._shutdown_route(service.route)
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    print(f"Pool gateway failed to start: {error}", file=sys.stderr)
    return 1

if __name__ == "__main__":
  raise SystemExit(main())
