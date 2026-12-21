"""Serve an OpenAI-compatible chat API over the local Pool worker route."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import sys
from threading import BoundedSemaphore
import time
from typing import Any, Iterator
from uuid import uuid4

from pool.compare_ranges import DEFAULT_MANIFEST, DEFAULT_MODEL_CACHE, add_tinygrad_path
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

class PoolGateway:
  def __init__(self, model_id: str, tokenizer: Any, template: Any, route: Any, *, max_active_requests: int = 1,
               max_request_bytes: int = 1_048_576, default_max_tokens: int = 32):
    if max_active_requests < 1 or max_request_bytes < 1 or default_max_tokens < 1:
      raise ValueError("gateway limits must be positive")
    self.model_id, self.tokenizer, self.template, self.route = model_id, tokenizer, template, route
    self.max_request_bytes, self.default_max_tokens = max_request_bytes, default_max_tokens
    self.admission = BoundedSemaphore(max_active_requests)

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

  def generate(self, request: PreparedChat) -> Iterator[int]:
    for token in self.route.generate(request.prompt_ids, request.max_tokens, stop_token_id=self.tokenizer.eos_id):
      if self.tokenizer.is_end(token):
        return
      yield token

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
    if self.path == "/v1/models":
      self._send_json({"object": "list", "data": [{"id": self.server.service.model_id, "object": "model"}]})
    elif self.path == "/health":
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

  def _write_event(self, value: dict[str, Any] | str) -> None:
    data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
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

  def _stream(self, request: PreparedChat, request_id: str, created: int) -> None:
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
    self.send_header("Cache-Control", "no-cache, no-transform")
    self.send_header("Connection", "close")
    self.send_header("X-Accel-Buffering", "no")
    self.end_headers()
    generation = self.server.service.generate(request)
    decoder = self.server.service.tokenizer.stream_decoder()
    completion_tokens, stopped, disconnected = 0, False, False
    try:
      self._write_event(self._chunk(request_id, created, request.model, {"role": "assistant"}))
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
          self._write_event(self._chunk(request_id, created, request.model, {"content": text}))
      if disconnected:
        return
      tail = decoder()
      if tail:
        self._write_event(self._chunk(request_id, created, request.model, {"content": tail}))
      finish_reason = "stop" if stopped else "length" if completion_tokens >= request.max_tokens else "stop"
      self._write_event(self._chunk(request_id, created, request.model, {}, finish_reason))
      if request.include_usage:
        self._write_event({"id": request_id, "object": "chat.completion.chunk", "created": created, "model": request.model,
                           "choices": [], "usage": self._usage(len(request.prompt_ids), completion_tokens)})
      self._write_event("[DONE]")
    except (BrokenPipeError, ConnectionResetError):
      pass
    except Exception:
      error = {"error": {"message": "generation failed", "type": "server_error", "code": "generation_failed"}}
      try:
        self._write_event(error)
        self._write_event("[DONE]")
      except OSError:
        pass
    finally:
      generation.close()

  def _complete(self, request: PreparedChat, request_id: str, created: int) -> None:
    generation = self.server.service.generate(request)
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
    self._send_json(response)

  def do_POST(self) -> None:
    if self.path != "/v1/chat/completions":
      self._send_error(GatewayError("endpoint not found", status=404, code="not_found"))
      return
    if not self.server.service.admission.acquire(blocking=False):
      self._send_error(GatewayError("the local Pool route is busy", status=429, code="server_busy"))
      return
    try:
      prepared = self.server.service.prepare(self._read_body())
      request_id, created = f"chatcmpl-{uuid4().hex[:24]}", int(time.time())
      if prepared.stream:
        self._stream(prepared, request_id, created)
      else:
        self._complete(prepared, request_id, created)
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
      self.server.service.admission.release()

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
    route_specs = cpu_specs(manifest, digest)
    if any(spec.max_context != manifest["proof"]["max_context"] for spec in route_specs):
      raise ValueError("worker route context differs from the manifest")
    with ExitStack() as stack:
      workers = []
      for spec in route_specs:
        worker = start_worker(args.gguf, spec)
        stack.callback(worker.shutdown)
        workers.append(worker)
      service = PoolGateway(manifest["model_id"], tokenizer, PoolGateway.build_template(tokenizer), InProcessCoordinator(tuple(workers)),
        max_active_requests=args.max_active_requests, max_request_bytes=args.max_request_bytes,
        default_max_tokens=args.default_max_tokens)
      with PoolHTTPServer((args.host, args.port), service) as server:
        print(f"Pool API ready at http://{args.host}:{args.port} for {manifest['model_id']} | "
              f"workers={','.join(spec.address.range_id for spec in route_specs)}", flush=True)
        try:
          server.serve_forever()
        except KeyboardInterrupt:
          pass
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    print(f"Pool gateway failed to start: {error}", file=sys.stderr)
    return 1

if __name__ == "__main__":
  raise SystemExit(main())
