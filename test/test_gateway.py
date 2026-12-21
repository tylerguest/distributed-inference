import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from pool.gateway import GatewayError, PoolGateway, PoolHTTPServer
from pool.resource_budget import MIB
from pool.stage_protocol import StageAddress, StageSpec

ROOT = Path(__file__).resolve().parents[1]

class FakeTokenizer:
  eos_id = 9

  def __init__(self):
    self.rendered = None

  def encode(self, rendered):
    self.rendered = rendered
    return [1, 2]

  @staticmethod
  def is_end(token):
    return token == 9

  @staticmethod
  def stream_decoder():
    return lambda token=None: {3: "A", 4: "B"}.get(token, "")

class FakeTemplate:
  def __init__(self):
    self.messages = None

  def render(self, messages, **kwargs):
    self.messages = messages
    return "|".join(f"{message['role']}:{message['content']}" for message in messages)

class FakeRoute:
  max_context = 8

  def __init__(self):
    self.calls = 0
    self.workers = []

  def generate(self, prompt_ids, max_tokens, **kwargs):
    self.calls += 1
    yield from (3, 4, 9)[:max_tokens]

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

  def test_open_code_tool_definitions_are_rejected_with_a_clear_parameter(self):
    body = request_body(tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}])
    with self.assertRaises(GatewayError) as error:
      self.service.prepare(body)
    self.assertEqual(error.exception.code, "unsupported_parameter")
    self.assertEqual(error.exception.param, "tools")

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

class TestPoolGatewayHTTP(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.service, _, _, cls.route = make_service()
    cls.server = PoolHTTPServer(("127.0.0.1", 0), cls.service)
    cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.thread.start()
    cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()
    cls.thread.join(timeout=2)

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

  def test_tool_request_returns_a_structured_error(self):
    request = Request(f"{self.base_url}/v1/chat/completions", data=json.dumps(request_body(tools=[])).encode(),
                      headers={"Content-Type": "application/json"})
    with self.assertRaises(HTTPError) as error:
      urlopen(request, timeout=5)
    with error.exception as response:
      payload = json.loads(response.read())
    self.assertEqual(error.exception.code, 400)
    self.assertEqual(payload["error"]["code"], "unsupported_parameter")
    self.assertEqual(payload["error"]["param"], "tools")

if __name__ == "__main__":
  unittest.main()
