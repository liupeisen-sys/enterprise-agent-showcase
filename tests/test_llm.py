import importlib.util
import json
import os
import unittest
from io import BytesIO
from urllib.error import HTTPError, URLError
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from enterprise_kb.api import app
from enterprise_kb.graph import build_agent
from enterprise_kb.llm import OpenAIComposer, composer_from_env
from enterprise_kb.store import MemoryStore


LOOKUP = "demo_invoice billing_month 有什么取值格式？"
SQL = "用 demo_invoice 和 demo_payment 写 2025-02 账单同期回款的 SQL 草稿，付款只计结算成功。"
COMPOSER = OpenAIComposer("example-model", "test-key")
HIT = {"id": "example", "title": "Title", "text": "The month uses an ISO date. " + "a" * 1600 + "NOT SENT"}


def completion(answer, *, kind="output_text", status="completed"):
    return BytesIO(json.dumps({
        "status": status, "model": "example-model-version",
        "output": [{"type": "message", "role": "assistant", "content": [
            {"type": kind, "text": json.dumps(answer)}
        ]}],
        "usage": {"input_tokens": 123, "output_tokens": 28},
    }).encode())


def dispatch(opener, request, **kwargs):
    body = json.loads(request.data)
    data = json.loads(body["input"])
    hit = data["evidence"][0]
    return completion({
        "answer": "这里是目录说明。", "insufficient_evidence": False,
        "citations": [{"source_id": hit["id"], "quote": hit["text"][:12]}],
    })


class ComposerTests(unittest.TestCase):
    @patch("enterprise_kb.llm.build_opener")
    def test_real_request_format_and_usage(self, factory):
        opener = factory.return_value
        opener.open.side_effect = lambda req, **kw: dispatch(opener, req, **kw)
        result = COMPOSER.summarize("What format?", [HIT])
        self.assertEqual(result.status, "generated")
        self.assertEqual((result.input_tokens, result.output_tokens, result.model), (123, 28, "example-model-version"))
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 8)
        body = json.loads(request.data)
        self.assertFalse(body["store"])
        self.assertNotIn("tools", body)
        self.assertNotIn("test-key", request.data.decode())
        self.assertEqual(body["text"]["format"]["type"], "json_schema")
        self.assertTrue(body["text"]["format"]["strict"])

    @patch("enterprise_kb.llm.build_opener")
    def test_unknown_source_forged_quote_and_refusal(self, factory):
        opener = factory.return_value
        for doc_id, quote, kind, status in [
            ("not-visible", "The month", "output_text", "completed"),
            ("example", "invented quote", "output_text", "completed"),
            ("example", "The month", "refusal", "completed"),
            ("example", "The month", "output_text", "incomplete"),
        ]:
            with self.subTest(source=doc_id, quote=quote, kind=kind, status=status):
                opener.open.return_value = completion({
                    "answer": "Test", "insufficient_evidence": False,
                    "citations": [{"source_id": doc_id, "quote": quote}],
                }, kind=kind, status=status)
                result = COMPOSER.summarize("question", [HIT])
                self.assertEqual(result.status, "invalid_output")
                self.assertEqual(result.input_tokens, 123)

    @patch("enterprise_kb.llm.build_opener")
    def test_timeout_and_rate_limiting_do_not_retry(self, factory):
        opener = factory.return_value
        for error in (TimeoutError(), URLError("hidden"), HTTPError("url", 429, "hidden", {}, None)):
            opener.reset_mock()
            opener.open.side_effect = error
            result = COMPOSER.summarize("question", [HIT])
            self.assertEqual(result.status, "provider_error")
            self.assertIsNone(result.input_tokens)
            opener.open.assert_called_once()

    def test_server_must_opt_in_and_supply_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unused"}, clear=True):
            self.assertIsNone(composer_from_env(synthetic_demo=True))
        with patch.dict(os.environ, {"KB_LLM_PROVIDER": "openai"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ALLOW_OUTBOUND"):
                composer_from_env(synthetic_demo=True)
            with patch.dict(os.environ, {"KB_LLM_ALLOW_OUTBOUND": "1"}):
                with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                    composer_from_env(synthetic_demo=True)
                with patch.dict(os.environ, {"OPENAI_API_KEY": "server-secret"}):
                    self.assertIsNotNone(composer_from_env(synthetic_demo=True))
                    with self.assertRaisesRegex(RuntimeError, "LOCAL_DEMO"):
                        composer_from_env(synthetic_demo=False)


class ModelBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = MemoryStore()

    @patch("enterprise_kb.llm.build_opener")
    def test_only_authorized_lookup_calls_model_and_uses_bounded_excerpts(self, factory):
        opener = factory.return_value
        opener.open.side_effect = lambda req, **kw: dispatch(opener, req, **kw)
        store = Mock()
        store.search.return_value = [{**HIT, "private_metadata": "DO NOT SEND"}]
        for runtime in ("local", "langgraph") if importlib.util.find_spec("langgraph") else ("local",):
            with self.subTest(runtime=runtime):
                graph = build_agent(store, runtime=runtime, composer=COMPOSER)
                opener.reset_mock()
                result = graph.run(LOOKUP, role="viewer", allow_llm=True)
                opener.open.assert_called_once()
                payload = json.loads(json.loads(opener.open.call_args.args[0].data)["input"])
                self.assertEqual(set(payload), {"question", "evidence"})
                self.assertEqual(set(payload["evidence"][0]), {"id", "title", "text"})
                self.assertEqual(len(payload["evidence"][0]["text"]), 1600)
                self.assertNotIn("NOT SENT", str(payload))
                self.assertEqual(result["citations"][0]["source_id"], "example")
                self.assertEqual(result["usage"]["generation_backend"], "openai_responses")
                self.assertIsNone(result["usage"]["cost_usd"])
                self.assertIsNone(result["sql"])
                self.assertEqual(result["execution"], "disabled")

        graph = build_agent(self.store, runtime="local", composer=COMPOSER)
        opener.reset_mock()
        for question, role, tenant, allow_llm, status in [
            (LOOKUP, "viewer", "demo", False, "answered"),
            (SQL, "viewer", "demo", True, "refused"),
            (SQL, "analyst", "demo", True, "sql_preview"),
            ("生成 2025-02 ARPU 的 SQL", "analyst", "demo", True, "clarify"),
            (LOOKUP, "viewer", "outside", True, "no_evidence"),
            ("请解释设备 GPS轨迹 字段", "analyst", "demo", True, "no_evidence"),
        ]:
            with self.subTest(status=status):
                result = graph.run(question, role=role, tenant=tenant, allow_llm=allow_llm)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["usage"]["provider_calls"], 0)
        opener.open.assert_not_called()

    @patch("enterprise_kb.llm.build_opener")
    def test_timeout_and_abstention_fall_back_without_claiming_zero_cost(self, factory):
        opener = factory.return_value
        graph = build_agent(self.store, runtime="local", composer=COMPOSER)
        baseline = graph.run(LOOKUP, role="viewer")
        opener.open.side_effect = TimeoutError()
        failed = graph.run(LOOKUP, role="viewer", allow_llm=True)
        self.assertEqual(failed["answer"], baseline["answer"])
        self.assertEqual(failed["usage"]["llm_status"], "provider_error")
        self.assertIsNone(failed["usage"]["cost_usd"])
        self.assertIsNone(failed["usage"]["output_tokens"])
        opener.open.side_effect = None
        opener.open.return_value = completion({"answer": "", "citations": [], "insufficient_evidence": True})
        abstained = graph.run(LOOKUP, role="viewer", allow_llm=True)
        self.assertEqual(abstained["answer"], baseline["answer"])
        self.assertEqual(abstained["usage"]["llm_status"], "insufficient_evidence")
        self.assertEqual(abstained["usage"]["output_tokens"], 28)
        self.assertIsNone(abstained["usage"]["cost_usd"])

    @patch("enterprise_kb.llm.build_opener")
    def test_anonymous_requests_do_not_send_outbound(self, factory):
        opener = factory.return_value
        opener.open.side_effect = lambda req, **kw: dispatch(opener, req, **kw)
        env = {
            "KB_LOCAL_DEMO": "1", "KB_GRAPH_RUNTIME": "local",
            "KB_LLM_PROVIDER": "openai", "KB_LLM_ALLOW_OUTBOUND": "1",
            "KB_DATABASE_URL": "", "KB_REDIS_URL": "",
            "OPENAI_API_KEY": "test-only-key", "KB_DEMO_VIEWER_TOKEN": "viewer-test-token",
        }
        with patch.dict(os.environ, env), TestClient(app) as client:
            self.assertTrue(client.get("/health").json()["llm_enabled"])
            opener.open.assert_not_called()
            body = {"question": LOOKUP}
            response = client.post("/v1/agent", json=body)
            self.assertEqual(response.json()["usage"]["llm_status"], "not_called")
            opener.open.assert_not_called()
            rejected = client.post("/v1/agent", json=body, headers={"Authorization": "Bearer wrong"})
            self.assertEqual(rejected.status_code, 401)
            opener.open.assert_not_called()
            reply = client.post("/v1/agent", json=body, headers={"Authorization": "Bearer viewer-test-token"})
            self.assertEqual(reply.json()["usage"]["llm_status"], "generated")
            self.assertNotIn("context_text", reply.json())
            self.assertNotIn("test-only-key", reply.text)
            opener.open.assert_called_once()
