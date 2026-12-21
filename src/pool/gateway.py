"""Serve an OpenAI-compatible chat API over the local Pool worker route."""

import argparse
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from math import prod
import os
from pathlib import Path
import re
import socket
import ssl
import sys
from threading import BoundedSemaphore, Lock
import time
from typing import Any, Iterator
from uuid import uuid4

from pool.model import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path, check_manifest
from pool.protocol import NodeEndpoint, StageError
from pool.worker import nvidia_memory_usage

GPU_SAFETY_RESERVE_BYTES = 512 * 1024 ** 2
GPU_RUNTIME_OVERHEAD_BYTES = 128 * 1024 ** 2
MIB = 1024 ** 2

@dataclass(frozen=True)
class GPUPlan:
  budget_bytes: int
  estimated_bytes: int
  gpu_blocks: int
  block_count: int
  base_bytes: int
  per_block_bytes: int

def gpu_plan(manifest: dict, budget_bytes: int) -> GPUPlan:
  if type(budget_bytes) is not int or budget_bytes < 0:
    raise ValueError("GPU contribution budget must be a nonnegative integer")
  architecture = manifest["architecture"]
  block_count = architecture["block_count"]
  block_weight_bytes = sum(prod(tensor["shape"]) * 2 for tensor in manifest["block_tensors"].values())
  embedding = manifest["global_tensors"]["token_embd.weight"]
  embedding_bytes = prod(embedding["shape"]) * 2
  kv_bytes_per_block = 2 * architecture["kv_heads"] * architecture["head_dim"] * 2 * manifest["proof"]["max_context"]
  base_bytes = GPU_RUNTIME_OVERHEAD_BYTES + embedding_bytes
  per_block_bytes = block_weight_bytes + kv_bytes_per_block
  gpu_blocks = min(block_count, max(0, (budget_bytes - base_bytes) // per_block_bytes))
  estimated_bytes = 0 if gpu_blocks == 0 else base_bytes + gpu_blocks * per_block_bytes
  return GPUPlan(budget_bytes, estimated_bytes, gpu_blocks, block_count, base_bytes, per_block_bytes)

def available_gpu_budget(gpus: list[dict[str, str | int]], worker_vram_bytes: int) -> int:
  if not gpus:
    return 0
  free_bytes = max(0, int(gpus[0]["free_bytes"])) + max(0, worker_vram_bytes)
  return max(0, free_bytes - GPU_SAFETY_RESERVE_BYTES)

def _node_tls_context(ca: Path | None, cert: Path | None, key: Path | None) -> ssl.SSLContext | None:
  values = (ca, cert, key)
  if not any(values):
    return None
  if not all(values):
    raise ValueError("node TLS requires --tls-ca, --tls-cert, and --tls-key together")
  context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca))
  context.load_cert_chain(str(cert), str(key))
  return context

def _node_route(path: Path, manifest: dict, digest: str, NodeClient: Any, tls_context: ssl.SSLContext | None,
                allow_insecure_lan: bool = False) -> Any:
  from pool.runtime import InProcessCoordinator, cpu_specs

  config = json.loads(path.read_text())
  if not isinstance(config, dict) or config.get("manifest_digest") not in (None, digest):
    raise ValueError("node route must match the verified manifest digest")
  nodes = config.get("nodes")
  specs = cpu_specs(manifest, digest, 2)
  if not isinstance(nodes, list) or len(nodes) != len(specs):
    raise ValueError("node route must list exactly two contiguous model ranges")
  by_range = {}
  for node in nodes:
    if not isinstance(node, dict) or not isinstance(node.get("range_id"), str):
      raise ValueError("every node route entry needs a range_id")
    if node["range_id"] in by_range:
      raise ValueError(f"node route repeats range '{node['range_id']}'")
    by_range[node["range_id"]] = node
  workers = []
  for spec in specs:
    node = by_range.get(spec.address.range_id)
    if node is None:
      raise ValueError(f"node route is missing range '{spec.address.range_id}'")
    endpoint = NodeEndpoint(node.get("host", ""), node.get("port", 0), node.get("node_id", ""))
    workers.append(NodeClient(spec, endpoint, tls_context=tls_context, allow_insecure_lan=allow_insecure_lan))
  return InProcessCoordinator(tuple(workers))

@dataclass(frozen=True)
class PreparedChat:
  prompt_ids: tuple[int, ...]
  max_tokens: int
  model: str
  stream: bool
  include_usage: bool
  tools: tuple[dict[str, Any], ...]
  tool_choice: str | None
  parallel_tool_calls: bool

class GatewayError(Exception):
  def __init__(self, message: str, status: int = 400, code: str = "invalid_request", param: str | None = None):
    super().__init__(message)
    self.status, self.code, self.param = status, code, param

class ToolCallRouter:
  start_tag = "<tool_call>"
  end_tag = "</tool_call>"

  def __init__(self, tools: tuple[dict[str, Any], ...], tool_choice: str | None, parallel: bool):
    self.buffer = ""
    self.in_call = False
    self.tools = {tool["function"]["name"] for tool in tools}
    self.tool_choice = tool_choice
    self.max_calls = None if parallel else 1
    self.calls: list[dict[str, Any]] = []

  def _parse_call(self, raw: str) -> dict[str, Any] | None:
    try:
      value = json.loads(raw.strip())
    except json.JSONDecodeError:
      return None
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
      return None
    name = value["name"]
    allowed = self.tool_choice if self.tool_choice not in (None, "auto", "required", "none") else None
    if name not in self.tools or (allowed is not None and name != allowed):
      return None
    arguments = value.get("arguments", value.get("parameters", value.get("args", {})))
    if isinstance(arguments, str):
      try:
        arguments = json.loads(arguments)
      except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
      return None
    return {"index": len(self.calls), "id": f"call_{uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))}}

  def feed(self, text: str, final: bool = False) -> list[tuple[str, Any]]:
    if not self.tools or self.tool_choice == "none":
      return [("content", text)] if text else []
    self.buffer += text
    events: list[tuple[str, Any]] = []
    while self.buffer:
      if self.max_calls is not None and len(self.calls) >= self.max_calls:
        events.append(("content", self.buffer))
        self.buffer = ""
        break
      if self.in_call:
        end = self.buffer.find(self.end_tag)
        if end < 0:
          if final:
            events.append(("content", self.start_tag + self.buffer))
            self.buffer = ""
            self.in_call = False
          break
        while end >= 0:
          raw = self.buffer[:end]
          try:
            json.loads(raw.strip())
          except json.JSONDecodeError:
            next_end = self.buffer.find(self.end_tag, end + len(self.end_tag))
            if next_end >= 0:
              end = next_end
              continue
            if not final:
              end = -1
              break
            self.buffer = self.buffer[end + len(self.end_tag):]
            events.append(("content", self.start_tag + raw + self.end_tag))
            self.in_call = False
            break
          self.buffer = self.buffer[end + len(self.end_tag):]
          call = self._parse_call(raw)
          if call is None:
            events.append(("content", self.start_tag + raw + self.end_tag))
          else:
            self.calls.append(call)
            events.append(("tool_call", call))
          self.in_call = False
          break
        if end < 0:
          break
        continue
      start = self.buffer.find(self.start_tag)
      if start >= 0:
        if start:
          events.append(("content", self.buffer[:start]))
        self.buffer = self.buffer[start + len(self.start_tag):]
        self.in_call = True
        continue
      if final:
        events.append(("content", self.buffer))
        self.buffer = ""
        break
      overlap = max((size for size in range(1, min(len(self.buffer), len(self.start_tag)) + 1)
                     if self.start_tag.startswith(self.buffer[-size:])), default=0)
      content = self.buffer[:-overlap] if overlap else self.buffer
      self.buffer = self.buffer[-overlap:] if overlap else ""
      if content:
        events.append(("content", content))
      break
    return events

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

  def _messages(self, value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
      raise GatewayError("messages must be a nonempty array", param="messages")
    messages = []
    for index, item in enumerate(value):
      if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant", "tool"):
        raise GatewayError(f"messages[{index}] must use system, user, assistant, or tool role", param="messages")
      content = item.get("content", "")
      if content is None:
        content = ""
      elif isinstance(content, list):
        if not all(isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) for part in content):
          raise GatewayError("only text message content is supported", param="messages")
        content = "".join(part["text"] for part in content)
      if not isinstance(content, str):
        raise GatewayError(f"messages[{index}].content must be text", param="messages")
      message: dict[str, Any] = {"role": item["role"], "content": content}
      if item["role"] == "tool":
        call_id = item.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
          raise GatewayError(f"messages[{index}].tool_call_id must be a nonempty string", param="messages")
        message["tool_call_id"] = call_id
        name = item.get("name")
        if name is not None and (not isinstance(name, str) or not name):
          raise GatewayError(f"messages[{index}].name must be a nonempty string", param="messages")
        if name is not None:
          message["name"] = name
      elif item.get("tool_call_id") is not None:
        raise GatewayError(f"messages[{index}].tool_call_id is only valid for tool messages", param="messages")
      if "tool_calls" in item:
        if item["role"] != "assistant" or not isinstance(item["tool_calls"], list):
          raise GatewayError(f"messages[{index}].tool_calls must be an assistant array", param="messages")
        calls = []
        for call_index, call in enumerate(item["tool_calls"]):
          function = call.get("function") if isinstance(call, dict) else None
          if (not isinstance(call, dict) or not isinstance(call.get("id"), str) or call.get("type") != "function" or
              not isinstance(function, dict) or not isinstance(function.get("name"), str)):
            raise GatewayError(f"messages[{index}].tool_calls[{call_index}] is invalid", param="messages")
          arguments = function.get("arguments", "{}")
          if isinstance(arguments, str):
            try:
              arguments = json.loads(arguments)
            except json.JSONDecodeError as error:
              raise GatewayError(f"messages[{index}].tool_calls[{call_index}].arguments must be valid JSON",
                                 param="messages") from error
          if not isinstance(arguments, dict):
            raise GatewayError(f"messages[{index}].tool_calls[{call_index}].arguments must be an object", param="messages")
          normalized_call = dict(call)
          normalized_call["function"] = {**function, "arguments": arguments}
          calls.append(normalized_call)
        message["tool_calls"] = calls
      messages.append(message)
    return messages

  @staticmethod
  def _tools(value: Any) -> tuple[dict[str, Any], ...]:
    if value is None:
      return ()
    if not isinstance(value, list) or len(value) > 128:
      raise GatewayError("tools must be an array with at most 128 function definitions", param="tools")
    tools, names = [], set()
    for index, tool in enumerate(value):
      function = tool.get("function") if isinstance(tool, dict) else None
      if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(function, dict):
        raise GatewayError(f"tools[{index}] must be a function definition", param="tools")
      name = function.get("name")
      if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise GatewayError(f"tools[{index}].function.name is invalid", param="tools")
      if name in names:
        raise GatewayError(f"tool function '{name}' is defined more than once", param="tools")
      parameters = function.get("parameters", {"type": "object", "properties": {}})
      if not isinstance(parameters, dict):
        raise GatewayError(f"tools[{index}].function.parameters must be a JSON Schema object", param="tools")
      if "description" in function and not isinstance(function["description"], str):
        raise GatewayError(f"tools[{index}].function.description must be a string", param="tools")
      if "strict" in function and type(function["strict"]) is not bool:
        raise GatewayError(f"tools[{index}].function.strict must be a boolean", param="tools")
      names.add(name)
      tools.append(tool)
    return tuple(tools)

  @staticmethod
  def _tool_choice(value: Any, tools: tuple[dict[str, Any], ...]) -> str | None:
    names = {tool["function"]["name"] for tool in tools}
    if value is None:
      value = "auto" if tools else "none"
    if isinstance(value, str) and value in ("none", "auto", "required"):
      if value != "none" and not tools:
        raise GatewayError("tool_choice requires at least one tool", param="tool_choice")
      return value
    function = value.get("function") if isinstance(value, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(value, dict) or value.get("type") != "function" or not isinstance(name, str) or name not in names:
      raise GatewayError("tool_choice must be none, auto, required, or a declared function", param="tool_choice")
    return name

  def prepare(self, body: Any) -> PreparedChat:
    if not isinstance(body, dict):
      raise GatewayError("request body must be a JSON object")
    model = body.get("model")
    if model != self.model_id:
      raise GatewayError(f"model '{model}' is unavailable", status=404, code="model_not_found", param="model")
    unsupported = ("stop", "response_format", "logit_bias", "presence_penalty", "frequency_penalty", "seed", "logprobs",
                   "top_logprobs")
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
    tools = self._tools(body.get("tools"))
    tool_choice = self._tool_choice(body.get("tool_choice"), tools)
    parallel_tool_calls = body.get("parallel_tool_calls", True)
    if type(parallel_tool_calls) is not bool:
      raise GatewayError("parallel_tool_calls must be a boolean", param="parallel_tool_calls")
    messages = self._messages(body.get("messages"))
    try:
      rendered = self.template.render(messages=messages, tools=list(tools) if tools else None,
                                      tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls,
                                      add_generation_prompt=True, preserve_thinking=True)
      prompt_ids = tuple(self.tokenizer.encode(rendered))
    except Exception as error:
      raise GatewayError(f"could not render or tokenize messages: {error}", code="invalid_messages", param="messages") from error
    if not prompt_ids or len(prompt_ids) + max_tokens - 1 > self.route.max_context:
      raise GatewayError("prompt and completion exceed the model context limit", code="context_length_exceeded", param="messages")
    return PreparedChat(prompt_ids, max_tokens, model, body.get("stream", False), include_usage, tools, tool_choice,
                        parallel_tool_calls)

  def generate(self, request: PreparedChat, request_id: str) -> Iterator[int]:
    for token in self.route.generate(request.prompt_ids, request.max_tokens, stop_token_id=self.tokenizer.eos_id, request_id=request_id,
                                     on_event=self.record_stage_event):
      if self.tokenizer.is_end(token):
        return
      yield token

  def record_stage_event(self, event: Any) -> None:
    with self._status_lock:
      self._last_stage_events[event.range_id] = {"operation": event.operation, "step": event.step, "position": event.position,
        "next_position": event.next_position, "output_shape": event.output_shape,
        "elapsed_ms": round(event.elapsed_ms, 2), "scope": event.scope,
        "stage_timings": [asdict(timing) for timing in event.stage_timings]}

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

  def configure_node(self, node_id: str, device: str, budget_mib: int) -> dict[str, Any]:
    if not isinstance(node_id, str) or not node_id or not isinstance(device, str) or not device:
      raise GatewayError("node_id and device must be nonempty strings", status=400, code="invalid_request")
    if type(budget_mib) is not int or budget_mib < 0:
      raise GatewayError("budget_mib must be a nonnegative integer", param="budget_mib")
    if not self._route_lock.acquire(blocking=False):
      raise GatewayError("the worker route is already being reconfigured", status=409, code="route_busy")
    try:
      with self._status_lock:
        if self._active_requests:
          raise GatewayError("finish the active request before changing node hardware", status=409, code="route_busy")
      worker = next((item for item in self.route.workers if getattr(item, "node_id", None) == node_id), None)
      if worker is None or not getattr(worker, "is_node", False):
        raise GatewayError("node is not part of the active Pool route", status=404, code="node_not_found")
      configure = getattr(worker, "configure", None)
      if not callable(configure):
        raise GatewayError("node needs an update before dashboard configuration is available", status=503,
                           code="configuration_unavailable")
      try:
        configure(device, budget_mib * MIB)
      except StageError as error:
        invalid = {"INVALID_CONFIGURATION", "BUDGET_TOO_LARGE", "BUDGET_TOO_SMALL"}
        status = 409 if error.code == "NODE_BUSY" else 400 if error.code in invalid else 503
        raise GatewayError(str(error), status=status, code=error.code) from error
    finally:
      self._route_lock.release()
    return self.status()

  def status(self) -> dict[str, Any]:
    with self._route_lock:
      route, gpu_budget_bytes, route_builder, manifest = self.route, self.gpu_budget_bytes, self.route_builder, self.manifest
    with self._status_lock:
      active_requests, last_events = self._active_requests, self._last_stage_events.copy()
    gpu_processes, gpus = nvidia_memory_usage()
    workers = []
    devices = set()
    worker_gpu_vram = 0
    pool_gpu_vram_samples: list[int | None] = []
    pool_gpu_capacities: dict[str, int] = {}
    pool_gpu_contribution_bytes = 0
    pool_gpu_contribution_set_count = 0
    pool_gpu_contribution_unset_count = 0
    for worker in route.workers:
      spec = worker.spec
      process = getattr(worker, "_process", None)
      try:
        loaded = process.is_alive() if process is not None else worker.health().loaded
      except (ConnectionError, KeyError, OSError, StageError, TimeoutError, TypeError, ValueError):
        loaded = False
      device = getattr(worker, "device", "CPU")
      if device != "unknown":
        devices.add(device)
      gpu_contribution_bytes = getattr(worker, "gpu_contribution_bytes", None)
      if loaded and device.split(":", 1)[0].upper() == "CUDA":
        if gpu_contribution_bytes is None:
          pool_gpu_contribution_unset_count += 1
        else:
          pool_gpu_contribution_bytes += gpu_contribution_bytes
          pool_gpu_contribution_set_count += 1
      memory = None
      if loaded and callable(getattr(worker, "memory_usage", None)):
        try:
          memory = worker.memory_usage()
        except (ConnectionError, KeyError, OSError, StageError, TimeoutError, TypeError, ValueError):
          memory = None
      if not isinstance(memory, dict):
        memory = None
      endpoint = getattr(worker, "endpoint", None)
      if memory is not None and device.split(":", 1)[0].upper() == "CUDA":
        if process is not None:
          memory["gpu_vram_bytes"] = gpu_processes.get(process.pid)
        if loaded:
          gpu_vram = memory.get("gpu_vram_bytes")
          pool_gpu_vram_samples.append(gpu_vram)
          worker_gpu_vram += gpu_vram or 0
          hardware = getattr(worker, "hardware", {})
          capacity = hardware.get("capacity_bytes")
          if type(capacity) is int:
            identity = hardware.get("device_id") or f"{device}:{hardware.get('name')}:{capacity}"
            pool_gpu_capacities[identity] = capacity
      workers.append({"id": spec.address.range_id, "node_id": getattr(worker, "node_id", None),
        "endpoint": None if endpoint is None else {"host": endpoint.host, "port": endpoint.port},
        "start_block": spec.start_block, "end_block": spec.end_block,
        "input_kind": spec.input_kind, "output_kind": spec.output_kind, "device": device,
        "gpu_contribution_bytes": gpu_contribution_bytes,
        "supports_configuration": getattr(worker, "supports_configuration", False),
        "device_options": getattr(worker, "device_options", []),
        "gpu_contribution_max_bytes": next((option.get("max_contribution_bytes", 0)
          for option in getattr(worker, "device_options", []) if option.get("device") == device), 0),
        "hardware": getattr(worker, "hardware", {"label": device}),
        "status": "busy" if loaded and active_requests else
        "ready" if loaded else "offline", "memory": memory, "last_event": last_events.get(spec.address.range_id)})
    block_count = max((worker["end_block"] for worker in workers), default=0)
    route_status = "degraded" if any(worker["status"] == "offline" for worker in workers) else "busy" if active_requests else "ready"
    backend = " + ".join(sorted(devices)) if len(devices) > 1 else next(iter(devices), "unknown")
    if len(devices) > 1:
      backend = f"Mixed · {backend}"
    available_budget = available_gpu_budget(gpus, worker_gpu_vram)
    current_budget_ceiling = ((gpu_budget_bytes + MIB - 1) // MIB) * MIB
    maximum = max(available_budget, current_budget_ceiling) if route_builder is not None else 0
    plan = gpu_plan(manifest, gpu_budget_bytes) if manifest is not None else None
    contribution = {"enabled": route_builder is not None and bool(gpus), "budget_bytes": gpu_budget_bytes,
      "max_budget_bytes": maximum, "available_budget_bytes": available_budget,
      "current_exceeds_available": gpu_budget_bytes > available_budget, "reserve_bytes": GPU_SAFETY_RESERVE_BYTES}
    if plan is not None:
      contribution.update({"gpu_blocks": plan.gpu_blocks, "block_count": plan.block_count,
        "estimated_bytes": plan.estimated_bytes, "base_bytes": plan.base_bytes, "per_block_bytes": plan.per_block_bytes})
    transport = "direct P2P nodes" if any(getattr(worker, "is_node", False) for worker in route.workers) else "loopback TCP"
    return {"status": route_status,
      "model": self.model_id, "backend": backend, "transport": transport, "block_count": block_count,
      "max_context": route.max_context, "active_requests": active_requests, "worker_count": len(workers),
      "workers": workers, "gpus": gpus, "pool_gpu_worker_count": len(pool_gpu_vram_samples),
      "pool_gpu_vram_bytes": None if any(value is None for value in pool_gpu_vram_samples) else sum(pool_gpu_vram_samples),
      "pool_gpu_capacity_bytes": sum(pool_gpu_capacities.values()),
      "pool_gpu_contribution_bytes": pool_gpu_contribution_bytes,
      "pool_gpu_contribution_set_count": pool_gpu_contribution_set_count,
      "pool_gpu_contribution_unset_count": pool_gpu_contribution_unset_count, "contribution": contribution}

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
      encoded = (Path(__file__).resolve().parents[2] / "web" / "dashboard.html").read_bytes()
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
    tool_router = ToolCallRouter(request.tools, request.tool_choice, request.parallel_tool_calls)
    events: list[bytes] = []
    completion_tokens, stopped, disconnected = 0, False, False

    def emit_text(text: str, final: bool = False) -> None:
      for kind, value in tool_router.feed(text, final):
        delta = {"content": value} if kind == "content" else {"tool_calls": [value]}
        self._write_event(self._chunk(request_id, created, request.model, delta), events)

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
        emit_text(decoder(token))
      if disconnected:
        return False, tuple(events)
      emit_text(decoder(), final=True)
      finish_reason = "tool_calls" if tool_router.calls else "stop" if stopped else \
        "length" if completion_tokens >= request.max_tokens else "stop"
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
    tool_router = ToolCallRouter(request.tools, request.tool_choice, request.parallel_tool_calls)

    def emit_text(text: str, final: bool = False) -> None:
      for kind, value in tool_router.feed(text, final):
        if kind == "content":
          pieces.append(value)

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
        emit_text(decoder(token))
      emit_text(decoder(), final=True)
    finally:
      generation.close()
    if disconnected:
      return
    finish_reason = "tool_calls" if tool_router.calls else "stop" if stopped else \
      "length" if len(tokens) >= request.max_tokens else "stop"
    message: dict[str, Any] = {"role": "assistant", "content": "".join(pieces) or None}
    if tool_router.calls:
      message["tool_calls"] = [{key: value for key, value in call.items() if key != "index"} for call in tool_router.calls]
    response = {"id": request_id, "object": "chat.completion", "created": created, "model": request.model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": self._usage(len(request.prompt_ids), len(tokens))}
    return response

  def do_POST(self) -> None:
    path = self.path.partition("?")[0]
    if path == "/api/node-config":
      try:
        address = ipaddress.ip_address(self.client_address[0])
      except ValueError:
        address = None
      if address is None or not (address.is_loopback or address.is_private or address.is_link_local):
        self._send_error(GatewayError("node configuration is limited to this computer and its private LAN",
                                      status=403, code="local_only"))
        return
      try:
        body = self._read_body()
        if not isinstance(body, dict):
          raise GatewayError("request body must be a JSON object")
        self._send_json(self.server.service.configure_node(body.get("node_id"), body.get("device"),
                                                           body.get("budget_mib")))
      except GatewayError as error:
        self._send_error(error)
      return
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
  parser.add_argument("--route-config", type=Path, help="static P2P node route JSON for the two-range LAN proof")
  parser.add_argument("--tls-ca", type=Path, help="trusted CA certificate for mutual TLS with P2P nodes")
  parser.add_argument("--tls-cert", type=Path, help="gateway certificate for mutual TLS with P2P nodes")
  parser.add_argument("--tls-key", type=Path, help="gateway private key for mutual TLS with P2P nodes")
  parser.add_argument("--allow-insecure-lan", action="store_true", help="allow unencrypted P2P RPC on a trusted development LAN")
  parser.add_argument("--max-active-requests", type=int, default=1)
  parser.add_argument("--max-request-bytes", type=int, default=1_048_576)
  parser.add_argument("--default-max-tokens", type=int, default=32)
  args = parser.parse_args()
  try:
    os.environ["DEV"] = "CPU"
    digest = check_manifest(args.manifest, args.gguf)
    manifest = json.loads(args.manifest.read_text())
    add_tinygrad_path(manifest["tinygrad_commit"])
    from pool.runtime import InProcessCoordinator, cpu_specs
    from pool.worker import start_worker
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
    tls_context = _node_tls_context(args.tls_ca, args.tls_cert, args.tls_key)
    if args.allow_insecure_lan and tls_context is not None:
      parser.error("--allow-insecure-lan cannot be combined with TLS")
    if args.route_config is not None:
      if args.shards != 2 or args.gpu_workers or args.gpu_budget_mib is not None:
        parser.error("--route-config uses two node ranges and cannot be combined with local GPU options")
      from pool.node import NodeClient
      route = _node_route(args.route_config, manifest, digest, NodeClient, tls_context, args.allow_insecure_lan)
      initial_budget, route_builder = 0, None
    elif tls_context is not None:
      parser.error("--tls-* options require --route-config")
    elif args.allow_insecure_lan:
      parser.error("--allow-insecure-lan requires --route-config")
    elif args.gpu_budget_mib is not None:
      if args.gpu_budget_mib < 0:
        parser.error("--gpu-budget-mib must be nonnegative")
      initial_budget = args.gpu_budget_mib * MIB
      if initial_budget > maximum_budget:
        parser.error(f"--gpu-budget-mib exceeds the safe startup limit of {maximum_budget // MIB} MiB")
      route = make_route(initial_budget)
      route_builder = make_route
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
      route_builder = make_route
    service = PoolGateway(manifest["model_id"], tokenizer, PoolGateway.build_template(tokenizer), route,
      max_active_requests=args.max_active_requests, max_request_bytes=args.max_request_bytes,
      default_max_tokens=args.default_max_tokens, manifest=manifest, gpu_budget_bytes=initial_budget,
      route_builder=route_builder)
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
