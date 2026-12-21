import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from pool.gateway import GatewayError, MIB, PoolGateway, PoolHTTPServer, _node_route
from pool.protocol import StageAddress, StageSpec

ROOT = Path(__file__).resolve().parents[1]

class FakeTokenizer:
  eos_id = 9

  def __init__(self):
    self.rendered = None
    self.pieces = {3: "A", 4: "B"}

  def encode(self, rendered):
    self.rendered = rendered
    return [1, 2]

  @staticmethod
  def is_end(token):
    return token == 9

  def stream_decoder(self):
    return lambda token=None: self.pieces.get(token, "")

class FakeTemplate:
  def __init__(self):
    self.messages = None
    self.options = None

  def render(self, messages, **kwargs):
    self.messages = messages
    self.options = kwargs
    return "|".join(f"{message['role']}:{message.get('content', '')}" for message in messages)

class FakeRoute:
  max_context = 8

  def __init__(self):
    self.calls = 0
    self.workers = []
    self.output_tokens = (3, 4, 9)

  def generate(self, prompt_ids, max_tokens, **kwargs):
    self.calls += 1
    yield from self.output_tokens[:max_tokens]

def set_output(tokenizer, route, text):
  tokenizer.pieces = {5: text}
  route.output_tokens = (5, 9)

def set_output_chunks(tokenizer, route, chunks):
  tokenizer.pieces = dict(enumerate(chunks, 5))
  route.output_tokens = (*tokenizer.pieces, 9)

def tool_definition(name="read"):
  return {"type": "function", "function": {"name": name, "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}

def make_service():
  tokenizer, template, route = FakeTokenizer(), FakeTemplate(), FakeRoute()
  service = PoolGateway("test-model", tokenizer, template, route, default_max_tokens=3)
  return service, tokenizer, template, route

def request_body(**kwargs):
  return {"model": "test-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 3, **kwargs}

class FakeGPUWorker:
  def __init__(self, pid=77):
    self.spec = StageSpec(StageAddress(1, "manifest", "gpu-range"), 0, 1, "tokens", "logits", 2, 4, 8, 2, "float32")
    self.device = "CUDA:PTX"
    self.hardware = {"kind": "GPU", "name": "Test GPU", "device_id": "gpu-0", "capacity_bytes": 4 * 1024 ** 3}
    self._process = SimpleNamespace(pid=pid, is_alive=lambda: True)

  @staticmethod
  def memory_usage():
    return {"rss_bytes": 256 * MIB, "pss_bytes": 192 * MIB}

class FakeNodeStatusWorker:
  is_node = True
  node_id = "node-b"
  endpoint = SimpleNamespace(host="192.168.4.37", port=8765)
  device = "unknown"
  hardware = {"kind": "CPU", "name": "Test CPU"}

  def __init__(self, health_error=None, memory_error=None, entered=None, release=None):
    self.spec = StageSpec(StageAddress(1, "manifest", "remote-range"), 0, 30, "tokens", "logits", 576, 49152, 1024, 0,
                          "float32")
    self.gpu_contribution_bytes = None
    self.health_error, self.memory_error = health_error, memory_error
    self.entered, self.release = entered, release

  def health(self):
    if self.entered is not None:
      self.entered.set()
      self.release.wait(timeout=2)
    if self.health_error is not None:
      raise self.health_error
    return SimpleNamespace(loaded=True)

  def memory_usage(self):
    if self.memory_error is not None:
      raise self.memory_error
    return {"rss_bytes": 128 * MIB, "pss_bytes": 96 * MIB}

class TestPoolGateway(unittest.TestCase):
  def setUp(self):
    self.service, self.tokenizer, self.template, self.route = make_service()

  def test_prepare_normalizes_text_parts_before_template_rendering(self):
    body = request_body(messages=[{"role": "user", "content": [{"type": "text", "text": "hello"},
                                                                    {"type": "text", "text": " world"}]}])
    prepared = self.service.prepare(body)
    self.assertEqual(prepared.prompt_ids, (1, 2))
    self.assertEqual(self.template.messages, [{"role": "user", "content": "hello world"}])
    self.assertEqual(self.tokenizer.rendered, "user:hello world")

  def test_prepare_passes_tool_definitions_and_choice_to_the_template(self):
    tools = [tool_definition()]
    self.service.prepare(request_body(tools=tools, tool_choice="auto", parallel_tool_calls=False))
    self.assertEqual(self.template.options["tools"], tools)

  def test_prepare_normalizes_assistant_tool_history_and_tool_results(self):
    tools = [tool_definition()]
    messages = [
      {"role": "user", "content": "Read the file"},
      {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "read", "arguments": "{\"path\":\"README.md\"}"}}]},
      {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "file contents"},
    ]
    self.service.prepare(request_body(messages=messages, tools=tools))
    self.assertEqual(self.template.messages[1]["content"], "")
    self.assertEqual(self.template.messages[1]["tool_calls"][0]["function"]["arguments"], {"path": "README.md"})
    self.assertEqual(self.template.messages[2], {"role": "tool", "tool_call_id": "call_1", "name": "read",
                                                  "content": "file contents"})
    self.assertEqual(self.template.options["tools"], tools)

  def test_invalid_tool_definition_is_rejected(self):
    with self.assertRaises(GatewayError) as error:
      self.service.prepare(request_body(tools=[{"type": "browser"}]))
    self.assertEqual(error.exception.param, "tools")

  def test_tool_choice_none_is_accepted(self):
    self.service.prepare(request_body(tools=[tool_definition()], tool_choice="none", parallel_tool_calls=True))
    self.assertEqual(self.template.options["tools"], [tool_definition()])

  def test_unsupported_message_roles_are_rejected(self):
    with self.assertRaisesRegex(GatewayError, r"messages\[0\]"):
      self.service.prepare(request_body(messages=[{"role": "tool", "content": "result"}]))

  def test_prompt_and_completion_must_fit_context(self):
    with self.assertRaises(GatewayError) as error:
      self.service.prepare(request_body(max_tokens=8))
    self.assertEqual(error.exception.code, "context_length_exceeded")

  def test_route_admission_allows_only_one_active_request(self):
    self.assertTrue(self.service.admit_request())
    self.assertFalse(self.service.admit_request())
    self.service.request_finished()
    self.assertTrue(self.service.admit_request())
    self.service.request_finished()

  def test_idempotency_replays_completed_values_and_rejects_key_reuse(self):
    self.assertIsNone(self.service.claim_idempotency("request-1", "fingerprint-a"))
    with self.assertRaises(GatewayError) as error:
      self.service.claim_idempotency("request-1", "fingerprint-a")
    self.assertEqual(error.exception.code, "idempotency_in_progress")
    cached = {"stream": False, "response": {"answer": "A"}}
    self.service.complete_idempotency("request-1", cached)
    self.assertEqual(self.service.claim_idempotency("request-1", "fingerprint-a"), cached)
    with self.assertRaises(GatewayError) as error:
      self.service.claim_idempotency("request-1", "fingerprint-b")
    self.assertEqual(error.exception.code, "idempotency_conflict")

class TestPoolVramBudget(unittest.TestCase):
  def setUp(self):
    manifest = json.loads((ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json").read_text())
    self.route = FakeRoute()
    self.route.workers = [FakeGPUWorker()]
    self.service = PoolGateway("test-model", FakeTokenizer(), FakeTemplate(), self.route, manifest=manifest,
                               gpu_budget_bytes=1024 * MIB, route_builder=lambda budget: self.route)
    self.gpu_status = ({77: 128 * MIB}, [{"index": 0, "device_id": "gpu-0", "name": "Test GPU", "free_bytes": 2 * 1024 ** 3}])

  def test_pool_status_separates_budget_from_observed_vram_use(self):
    with patch("pool.gateway.nvidia_memory_usage", return_value=self.gpu_status):
      status = self.service.status()
    self.assertEqual(status["contribution"]["budget_bytes"], 1024 * MIB)
    self.assertEqual(status["pool_gpu_vram_bytes"], 128 * MIB)
    self.assertEqual(status["pool_gpu_worker_count"], 1)
    self.assertEqual(status["pool_gpu_capacity_bytes"], 4 * 1024 ** 3)

  def test_applied_budget_rebuilds_the_idle_route_and_reports_the_new_cap(self):
    replacement = FakeRoute()
    replacement.workers = [FakeGPUWorker(78)]
    budgets = []

    def build_route(budget):
      budgets.append(budget)
      return replacement

    self.service.route_builder = build_route
    with patch("pool.gateway.nvidia_memory_usage", return_value=self.gpu_status):
      status = self.service.apply_vram_budget(768)
    self.assertEqual(budgets, [768 * MIB])
    self.assertIs(self.service.route, replacement)
    self.assertEqual(status["contribution"]["budget_bytes"], 768 * MIB)

  def test_busy_route_rejects_budget_changes(self):
    self.assertTrue(self.service.admit_request())
    try:
      with self.assertRaises(GatewayError) as error:
        self.service.apply_vram_budget(768)
      self.assertEqual(error.exception.code, "route_busy")
    finally:
      self.service.request_finished()

class TestPoolGatewayRemoteStatus(unittest.TestCase):
  def make_service(self, worker):
    route = FakeRoute()
    route.workers = [worker]
    return PoolGateway("test-model", FakeTokenizer(), FakeTemplate(), route)

  def test_health_rpc_failure_returns_an_offline_worker(self):
    service = self.make_service(FakeNodeStatusWorker(health_error=ConnectionError("node unavailable")))
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      status = service.status()
    self.assertEqual(status["status"], "degraded")
    self.assertEqual(status["workers"][0]["status"], "offline")
    self.assertEqual(status["backend"], "unknown")

  def test_node_identity_is_included_in_worker_status(self):
    service = self.make_service(FakeNodeStatusWorker())
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      status = service.status()
    self.assertEqual(status["workers"][0]["node_id"], "node-b")
    self.assertEqual(status["workers"][0]["endpoint"], {"host": "192.168.4.37", "port": 8765})

  def test_static_node_route_does_not_advertise_gateway_vram_budget(self):
    service = self.make_service(FakeNodeStatusWorker())
    gpu = [{"index": 0, "device_id": "gpu-0", "name": "Test GPU", "free_bytes": 2 * 1024 ** 3}]
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, gpu)):
      status = service.status()
    self.assertFalse(status["contribution"]["enabled"])
    self.assertEqual(status["contribution"]["max_budget_bytes"], 0)

  def test_static_node_route_sums_user_declared_gpu_budgets(self):
    first, final = FakeNodeStatusWorker(), FakeNodeStatusWorker()
    for worker in (first, final):
      worker.device = "CUDA:PTX"
      worker.hardware = {"kind": "GPU", "name": "Test GPU", "device_id": "gpu-remote", "capacity_bytes": 4 * 1024 ** 3}
    first.gpu_contribution_bytes = 768 * MIB
    route = FakeRoute()
    route.workers = [first, final]
    service = PoolGateway("test-model", FakeTokenizer(), FakeTemplate(), route)
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      status = service.status()
    self.assertEqual(status["pool_gpu_contribution_bytes"], 768 * MIB)
    self.assertEqual(status["pool_gpu_contribution_set_count"], 1)
    self.assertEqual(status["pool_gpu_contribution_unset_count"], 1)

  def test_gateway_applies_hardware_and_budget_settings_to_a_node(self):
    worker = FakeNodeStatusWorker()
    worker.device_options = [{"device": "CPU", "hardware": {"kind": "CPU"}, "max_contribution_bytes": 0},
      {"device": "CUDA:0", "hardware": {"kind": "GPU", "name": "Test GPU"},
       "max_contribution_bytes": 2 * 1024 ** 3}]
    worker.supports_configuration = True
    calls = []

    def configure(device, budget_bytes):
      calls.append((device, budget_bytes))
      worker.device = device
      worker.gpu_contribution_bytes = budget_bytes

    worker.configure = configure
    route = FakeRoute()
    route.workers = [worker]
    service = PoolGateway("test-model", FakeTokenizer(), FakeTemplate(), route)
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      status = service.configure_node("node-b", "CUDA:0", 768)
    self.assertEqual(calls, [("CUDA:0", 768 * MIB)])
    self.assertEqual(status["pool_gpu_contribution_bytes"], 768 * MIB)
    self.assertEqual(status["workers"][0]["device"], "CUDA:0")

  def test_gateway_rejects_node_configuration_while_inference_is_active(self):
    worker = FakeNodeStatusWorker()
    worker.supports_configuration = True
    worker.configure = lambda device, budget_bytes: self.fail("busy route must not call node RPC")
    route = FakeRoute()
    route.workers = [worker]
    service = PoolGateway("test-model", FakeTokenizer(), FakeTemplate(), route)
    service._active_requests = 1
    with self.assertRaisesRegex(GatewayError, "active request"):
      service.configure_node("node-b", "CPU", 0)

  def test_memory_rpc_failure_keeps_healthy_worker_online(self):
    service = self.make_service(FakeNodeStatusWorker(memory_error=TimeoutError("memory RPC timed out")))
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      status = service.status()
    self.assertEqual(status["status"], "ready")
    self.assertEqual(status["workers"][0]["status"], "ready")
    self.assertIsNone(status["workers"][0]["memory"])

  def test_slow_status_rpc_does_not_block_chat_admission(self):
    entered, release = threading.Event(), threading.Event()
    service = self.make_service(FakeNodeStatusWorker(entered=entered, release=release))
    results = []
    thread = threading.Thread(target=lambda: results.append(service.status()))
    admitted = False
    with patch("pool.gateway.nvidia_memory_usage", return_value=({}, [])):
      thread.start()
      try:
        self.assertTrue(entered.wait(timeout=1))
        admitted = service.admit_request()
      finally:
        release.set()
        thread.join(timeout=2)
    if admitted:
      service.request_finished()
    self.assertTrue(admitted, "a status poll must not hold the route admission lock during node RPC")
    self.assertFalse(thread.is_alive())
    self.assertEqual(len(results), 1)

class TestPoolGatewayHTTP(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.service, cls.tokenizer, cls.template, cls.route = make_service()
    cls.server = PoolHTTPServer(("127.0.0.1", 0), cls.service)
    cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.thread.start()
    cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()
    cls.thread.join(timeout=2)

  def setUp(self):
    self.tokenizer.pieces = {3: "A", 4: "B"}
    self.route.output_tokens = (3, 4, 9)

  def get_json(self, path):
    with urlopen(f"{self.base_url}{path}", timeout=5) as response:
      return response.status, json.loads(response.read())

  def post(self, body, headers=None):
    request = Request(f"{self.base_url}/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **(headers or {})})
    with urlopen(request, timeout=5) as response:
      return response.status, response.headers.get("Content-Type"), response.read()

  def test_model_listing_and_health_are_available(self):
    status, models = self.get_json("/v1/models")
    self.assertEqual(status, 200)
    self.assertEqual(models["data"][0]["id"], "test-model")
    status, health = self.get_json("/health")
    self.assertEqual(status, 200)
    self.assertEqual(health["status"], "ok")

  def test_root_serves_the_optional_dashboard_from_web(self):
    with urlopen(f"{self.base_url}/", timeout=5) as response:
      page = response.read().decode()
    self.assertIn("Pool", page)
    self.assertIn("VRAM contribution", page)
    self.assertIn("data.pool_gpu_contribution_bytes", page)
    self.assertIn('data.transport === "direct P2P nodes"', page)
    self.assertIn("/api/node-config", page)
    self.assertIn("directNodeControls", page)
    self.assertIn("`${location.origin}/v1`", page)

  def test_node_configuration_endpoint_forwards_dashboard_settings(self):
    worker = FakeNodeStatusWorker()
    worker.device_options = [{"device": "CPU", "hardware": {"kind": "CPU"}, "max_contribution_bytes": 0}]
    worker.supports_configuration = True
    calls = []
    worker.configure = lambda device, budget_bytes: calls.append((device, budget_bytes))
    self.route.workers = [worker]
    request = Request(f"{self.base_url}/api/node-config", data=json.dumps({"node_id": "node-b", "device": "CPU",
      "budget_mib": 0}).encode(), headers={"Content-Type": "application/json"})
    try:
      with urlopen(request, timeout=5) as response:
        result = json.loads(response.read())
      self.assertEqual(response.status, 200)
      self.assertEqual(calls, [("CPU", 0)])
      self.assertEqual(result["transport"], "direct P2P nodes")
    finally:
      self.route.workers = []

  def test_nonstream_completion_returns_openai_shape(self):
    status, content_type, data = self.post(request_body())
    response = json.loads(data)
    self.assertEqual(status, 200)
    self.assertTrue(content_type.startswith("application/json"))
    self.assertEqual(response["object"], "chat.completion")
    self.assertEqual(response["choices"][0]["message"]["content"], "AB")
    self.assertEqual(response["usage"]["completion_tokens"], 2)

  def test_streamed_completion_ends_with_done_marker(self):
    status, content_type, data = self.post(request_body(stream=True))
    stream = data.decode()
    self.assertEqual(status, 200)
    self.assertTrue(content_type.startswith("text/event-stream"))
    self.assertIn('"object":"chat.completion.chunk"', stream)
    self.assertIn('"content":"A"', stream)
    self.assertTrue(stream.endswith("data: [DONE]\n\n"))

  def test_http_idempotency_replays_without_generating_twice(self):
    calls = self.route.calls
    first = self.post(request_body(), {"Idempotency-Key": "stable-request"})
    replay = self.post(request_body(), {"Idempotency-Key": "stable-request"})
    self.assertEqual(first[2], replay[2])
    self.assertEqual(self.route.calls, calls + 1)

  def test_invalid_tool_request_returns_a_structured_error(self):
    request = Request(f"{self.base_url}/v1/chat/completions", data=json.dumps(request_body(tools=[{"type": "browser"}])).encode(),
                      headers={"Content-Type": "application/json"})
    with self.assertRaises(HTTPError) as error:
      urlopen(request, timeout=5)
    with error.exception as response:
      payload = json.loads(response.read())
    self.assertEqual(error.exception.code, 400)
    self.assertEqual(payload["error"]["param"], "tools")

  def test_tool_call_completion_uses_openai_response_shape(self):
    set_output(self.tokenizer, self.route, 'checking<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    body = request_body(tools=[tool_definition()])
    _, _, data = self.post(body)
    response = json.loads(data)
    choice = response["choices"][0]
    self.assertEqual(choice["finish_reason"], "tool_calls")
    self.assertEqual(choice["message"]["content"], "checking")
    self.assertEqual(choice["message"]["tool_calls"][0]["type"], "function")
    self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "read")
    self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "README.md"})

  def test_streaming_tool_call_emits_content_tool_delta_and_finish_reason(self):
    set_output_chunks(self.tokenizer, self.route, [
      'checking<tool_',
      'call>{"name":"read","arguments":{"path":"README.md"}}</tool_',
      "call>",
    ])
    _, _, data = self.post(request_body(tools=[tool_definition()], stream=True))
    chunks = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith("data: {")]
    content = [chunk["choices"][0]["delta"]["content"] for chunk in chunks if chunk["choices"] and "content" in
               chunk["choices"][0]["delta"]]
    tool_deltas = [delta for chunk in chunks if chunk["choices"] for delta in chunk["choices"][0]["delta"].get("tool_calls", [])]
    self.assertEqual(content, ["checking"])
    self.assertEqual(len(tool_deltas), 1)
    self.assertEqual(tool_deltas[0]["index"], 0)
    self.assertEqual(tool_deltas[0]["type"], "function")
    self.assertTrue(tool_deltas[0]["id"].startswith("call_"))
    self.assertEqual(tool_deltas[0]["function"]["name"], "read")
    self.assertEqual(json.loads(tool_deltas[0]["function"]["arguments"]), {"path": "README.md"})
    self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

  def test_parallel_tool_calls_emit_distinct_indexes(self):
    output = ('<tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>'
              '<tool_call>{"name":"read","arguments":{"path":"b"}}</tool_call>')
    set_output(self.tokenizer, self.route, output)
    _, _, data = self.post(request_body(tools=[tool_definition()], parallel_tool_calls=True, stream=True))
    chunks = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith("data: {")]
    calls = [delta for chunk in chunks if chunk["choices"] for delta in chunk["choices"][0]["delta"].get("tool_calls", [])]
    self.assertEqual([call["index"] for call in calls], [0, 1])
    self.assertEqual([call["function"]["name"] for call in calls], ["read", "read"])
    self.assertEqual([json.loads(call["function"]["arguments"]) for call in calls], [{"path": "a"}, {"path": "b"}])
    self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

  def test_tool_argument_can_contain_the_wrapper_close_text(self):
    set_output(self.tokenizer, self.route,
      '<tool_call>{"name":"read","arguments":{"path":"README</tool_call>.md"}}</tool_call>')
    _, _, data = self.post(request_body(tools=[tool_definition()]))
    calls = json.loads(data)["choices"][0]["message"]["tool_calls"]
    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "README</tool_call>.md"})

  def test_unknown_tool_call_is_returned_as_visible_content(self):
    set_output(self.tokenizer, self.route, '<tool_call>{"name":"delete","arguments":{}}</tool_call>')
    _, _, data = self.post(request_body(tools=[tool_definition()]))
    choice = json.loads(data)["choices"][0]
    self.assertEqual(choice["message"]["content"], '<tool_call>{"name":"delete","arguments":{}}</tool_call>')
    self.assertNotIn("tool_calls", choice["message"])
    self.assertEqual(choice["finish_reason"], "stop")

  def test_tool_choice_none_keeps_tool_syntax_as_content(self):
    output = '<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>'
    set_output(self.tokenizer, self.route, output)
    _, _, data = self.post(request_body(tools=[tool_definition()], tool_choice="none"))
    choice = json.loads(data)["choices"][0]
    self.assertEqual(choice["message"]["content"], output)
    self.assertNotIn("tool_calls", choice["message"])
    self.assertEqual(choice["finish_reason"], "stop")

  def test_named_tool_choice_only_parses_the_selected_function(self):
    output = ('<tool_call>{"name":"write","arguments":{"path":"out.txt"}}</tool_call>'
              '<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    set_output(self.tokenizer, self.route, output)
    tools = [tool_definition(), tool_definition("write")]
    choice_request = {"type": "function", "function": {"name": "read"}}
    _, _, data = self.post(request_body(tools=tools, tool_choice=choice_request))
    choice = json.loads(data)["choices"][0]
    self.assertEqual(choice["message"]["content"], '<tool_call>{"name":"write","arguments":{"path":"out.txt"}}</tool_call>')
    self.assertEqual([call["function"]["name"] for call in choice["message"]["tool_calls"]], ["read"])
    self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "README.md"})
    self.assertEqual(choice["finish_reason"], "tool_calls")

  def test_tool_result_round_trip_accepts_assistant_call_history(self):
    body = request_body(tools=[tool_definition()], messages=[
      {"role": "user", "content": "Read README.md"},
      {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "read", "arguments": "{\"path\":\"README.md\"}"}}]},
      {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
    ])
    set_output(self.tokenizer, self.route, "done")
    _, _, data = self.post(body)
    choice = json.loads(data)["choices"][0]
    self.assertEqual(choice["message"]["content"], "done")
    self.assertEqual(self.template.messages[2]["tool_call_id"], "call_1")

class TestNodeRoute(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.manifest = json.loads((ROOT / "manifests" / "smollm2-135m-instruct-q8_0.json").read_text())
    cls.digest = "verified-manifest-digest"

  @staticmethod
  def node_entry(range_id, node_id):
    return {"range_id": range_id, "host": "127.0.0.1", "port": 8800, "node_id": node_id}

  def route_from(self, config, clients, allow_insecure_lan=False):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "route.json"
      path.write_text(json.dumps(config))

      runtime = ModuleType("pool.runtime")

      class FakeCoordinator:
        def __init__(self, workers):
          self.workers = workers

      def fake_cpu_specs(manifest, digest, shard_count):
        ranges = manifest["proof"]["ranges"]
        return tuple(StageSpec(StageAddress(manifest["worker_protocol_version"], digest, item["id"]),
                               item["start_block"], item["end_block_exclusive"],
                               "tokens" if index == 0 else "hidden", "logits" if index == len(ranges) - 1 else "hidden",
                               manifest["architecture"]["hidden_size"], manifest["tokenizer"]["vocab_size"],
                               manifest["proof"]["max_context"], 0, "float32")
                     for index, item in enumerate(ranges))

      runtime.InProcessCoordinator = FakeCoordinator
      runtime.cpu_specs = fake_cpu_specs

      def node_client(spec, endpoint, tls_context=None, allow_insecure_lan=False):
        client = SimpleNamespace(spec=spec, endpoint=endpoint, tls_context=tls_context,
                                 allow_insecure_lan=allow_insecure_lan)
        clients.append(client)
        return client

      with patch.dict(sys.modules, {"pool.runtime": runtime}):
        return _node_route(path, self.manifest, self.digest, node_client, None, allow_insecure_lan)

  def test_manifest_digest_mismatch_is_rejected(self):
    config = {"manifest_digest": "different-digest", "nodes": []}
    with self.assertRaisesRegex(ValueError, "manifest digest"):
      self.route_from(config, [])

  def test_missing_manifest_range_is_rejected(self):
    config = {"manifest_digest": self.digest, "nodes": [
      self.node_entry("first", "peer-first"), self.node_entry("unknown", "peer-unknown"),
    ]}
    with self.assertRaisesRegex(ValueError, "missing range"):
      self.route_from(config, [])

  def test_duplicate_manifest_range_is_rejected(self):
    config = {"manifest_digest": self.digest, "nodes": [
      self.node_entry("first", "peer-first"), self.node_entry("first", "peer-duplicate"),
    ]}
    with self.assertRaisesRegex(ValueError, "repeats range"):
      self.route_from(config, [])

  def test_remote_clients_follow_manifest_range_order(self):
    config = {"manifest_digest": self.digest, "nodes": [
      self.node_entry("final", "peer-final"), self.node_entry("first", "peer-first"),
    ]}
    clients = []
    route = self.route_from(config, clients)
    self.assertEqual([client.endpoint.node_id for client in clients], ["peer-first", "peer-final"])
    self.assertEqual([worker.spec.address.range_id for worker in route.workers], ["first", "final"])
    self.assertEqual([worker.endpoint.node_id for worker in route.workers], ["peer-first", "peer-final"])

  def test_insecure_lan_mode_is_passed_to_remote_clients(self):
    config = {"manifest_digest": self.digest, "nodes": [
      self.node_entry("first", "peer-first"), self.node_entry("final", "peer-final"),
    ]}
    clients = []
    route = self.route_from(config, clients, allow_insecure_lan=True)
    self.assertTrue(all(client.allow_insecure_lan for client in route.workers))

if __name__ == "__main__":
  unittest.main()
