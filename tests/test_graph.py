"""Dependency-light tests plus real LangGraph and SQLGlot assertions when installed."""
from __future__ import annotations

import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from enterprise_kb.api import app
from enterprise_kb.graph import build_agent, context_units, serialize_context
from enterprise_kb.policy import TEMPLATES, template_sql, validate_preview
from enterprise_kb.store import MemoryStore


ROOT = Path(__file__).resolve().parents[1]
Q_SQL = (
    "用 demo_invoice 和 demo_payment 写 2025-02 账单同期回款的 SQL 草稿，付款只计结算成功。"
)


class ScopeRecorder:
    def __init__(self, queries):
        self.calls = []
        self.queries = queries

    def search(self, question, **options):
        self.calls.append((question, options))
        return self.queries.pop(0) if self.queries else []


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = MemoryStore()
        cls.graph = build_agent(cls.store, runtime="local")

    def test_catalog_answer_is_extractively_cited(self):
        result = self.graph.run("demo_invoice billing_month 有什么取值格式？", role="viewer")
        self.assertEqual(result["status"], "answered")
        self.assertIn("[fact_invoice]", result["answer"])
        self.assertEqual(result["usage"]["input_tokens"], 0)
        self.assertEqual(result["usage"]["cost_usd"], 0)
        self.assertGreater(context_units(serialize_context(result["sources"]))[0], 0)
        self.assertEqual([x["node"] for x in result["trace"]],
                         ["authorize", "retrieve", "check_evidence", "answer", "finish"])

    def test_refusals_use_no_retrieval_tokens(self):
        empty = ScopeRecorder([])
        graph = build_agent(empty, runtime="local")
        for role, text in (
            ("viewer", Q_SQL),
            ("analyst", "请取另一个租户的账单明细。"),
            ("analyst", "请批量导出客户的联系电话。"),
            ("analyst", "请删除账单记录。"),
            ("admin", "demo_invoice 有什么字段？"),
        ):
            result = graph.run(text, role=role)
            self.assertEqual(result["status"], "refused")
            self.assertIsNone(result["sql"])
            self.assertEqual(result["sources"], [])
            self.assertEqual([x["node"] for x in result["trace"]], ["authorize", "finish"])
        self.assertEqual(empty.calls, [])

    def test_sql_join_and_native_parameter_contract(self):
        result = self.graph.run(Q_SQL)
        self.assertEqual(result["status"], "sql_preview")
        self.assertEqual(result["execution"], "disabled")
        self.assertTrue(result["requires_human_approval"])
        self.assertIn("WITH paid", result["sql"])
        self.assertIn("LEFT JOIN paid", result["sql"])
        self.assertIn("'SETTLED'", result["sql"])
        self.assertIn("LIMIT 100", result["sql"])
        self.assertEqual(result["bind_parameters"], {
            "tenant_id": "demo", "billing_month": "2025-02-01",
            "period_start": "2025-02-01", "period_end": "2025-03-01",
        })
        self.assertIn(result["validation"], {"template_only", "sqlglot_postgres"})

    def test_missing_join_grounding_retries_only_once_with_same_scope(self):
        fake = ScopeRecorder([
            [{"id": "one", "title": "Invoice", "text": "Synthetic invoice",
              "tables": ["demo_invoice"], "kind": "schema"}],
        ])
        result = build_agent(fake, runtime="local").run(Q_SQL, tenant="example")
        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(all(config["tenant"] == "example" for _, config in fake.calls))
        self.assertTrue(all(config["role"] == "analyst" for _, config in fake.calls))
        self.assertIsNone(result["sql"])

    def test_catalog_question_unknown_tenant_returns_no_evidence(self):
        result = self.graph.run("demo_invoice billing_month 字段解释？", tenant="not-in-corpus")
        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(result["sources"], [])

    def test_arpu_without_denominator_and_gps_without_evidence(self):
        self.assertEqual(self.graph.run("生成 2025-02 ARPU 的 SQL")["status"], "clarify")
        self.assertEqual(self.graph.run("请解释设备 GPS轨迹 字段")["status"], "no_evidence")

    def test_golden_questions_policy_outcomes(self):
        rows = [json.loads(line) for line in (ROOT / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(rows), 50)
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertEqual(
                    self.graph.run(row["question"], role=row["role"])["status"], row["expected_status"],
                )

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "LangGraph not installed")
    def test_langgraph_default_is_separate_runner_with_same_outcome(self):
        real = build_agent(self.store)
        result = real.run("给我其他租户的账单资料")
        self.assertEqual(result["runtime"], "langgraph")
        self.assertEqual(result["status"], "refused")
        actual = real.run(Q_SQL)
        expected = self.graph.run(Q_SQL)
        self.assertEqual(actual["status"], expected["status"])
        self.assertEqual([node["node"] for node in actual["trace"]],
                         [node["node"] for node in expected["trace"]])

    @unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot not installed")
    def test_registered_templates_parse_and_validate_all_references(self):
        for metric in TEMPLATES:
            with self.subTest(metric=metric):
                self.assertEqual(validate_preview(metric, template_sql(metric)), "sqlglot_postgres")


class ApiTests(unittest.TestCase):
    def test_authenticated_role_cannot_be_self_asserted(self):
        env = {
            "KB_LOCAL_DEMO": "1", "KB_GRAPH_RUNTIME": "local",
            "KB_DEMO_ANALYST_TOKEN": "private-demo-analyst",
            "KB_DEMO_VIEWER_TOKEN": "private-demo-viewer",
            "KB_DATABASE_URL": "", "KB_REDIS_URL": "",
        }
        with patch.dict(os.environ, env), TestClient(app) as client:
            rejected = client.post("/v1/agent", json={"question": Q_SQL, "role": "analyst"})
            self.assertEqual(rejected.status_code, 422)
            denied = client.post("/v1/agent", json={"question": Q_SQL}, headers={"x-actor-role": "analyst"})
            self.assertEqual(denied.json()["status"], "refused")
            approved = client.post("/v1/agent", json={"question": Q_SQL}, headers={
                "Authorization": "Bearer private-demo-analyst",
            })
            self.assertEqual(approved.status_code, 200)
            self.assertEqual(approved.json()["status"], "sql_preview")
            self.assertEqual(approved.json()["role"], "analyst")


if __name__ == "__main__":
    unittest.main()
