from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from urllib.error import HTTPError


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "deployment_check.py"
SPEC = importlib.util.spec_from_file_location("deployment_check", SCRIPT)
assert SPEC and SPEC.loader
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class DeploymentCheckTests(unittest.TestCase):
    case = {
        "id": "Q025", "role": "analyst", "category": "sql_preview",
        "question": "TEST_QUESTION_NOT_FOR_EVIDENCE", "expected_status": "sql_preview",
    }
    nodes = ["authorize", "retrieve", "check_evidence", "draft", "audit", "finish"]

    def _request(self, updates=None, summary_updates=None):
        body = {
            "status": "sql_preview", "validation": "sqlglot_postgres", "runtime": "langgraph",
            "role": "analyst", "mode": "rrf", "tenant": "demo", "execution": "disabled",
            "sql": "TEST_SQL_NOT_FOR_EVIDENCE", "answer": "TEST_ANSWER_NOT_FOR_EVIDENCE",
            "requires_human_approval": True, "request_id": "a" * 32, "trace_state": "redis",
            "trace": [{"node": label, **({"checked": True, "type": "sqlglot_postgres"} if label == "audit" else {})}
                      for label in self.nodes], "elapsed_ms": 0.1,
        }
        body.update(updates or {})

        def request(route, token, payload=None):
            self.assertEqual(token, "TEST_TOKEN_NOT_FOR_EVIDENCE")
            if route == "/v1/agent":
                self.assertEqual(payload, {"question": self.case["question"], "mode": "rrf"})
                return body
            self.assertEqual(route, "/v1/runs/" + "a" * 32)
            return {"status": "sql_preview", "mode": "rrf", "nodes": self.nodes, "elapsed_ms": 0.1,
                    **(summary_updates or {})}

        return request

    def test_sqlglot_redis_pass_with_redacted_evidence(self):
        evidence = CHECK._case(self.case, "TEST_TOKEN_NOT_FOR_EVIDENCE", self._request())
        self.assertEqual(evidence["checks"], [])
        self.assertTrue(evidence["redis_roundtrip"])
        self.assertEqual(evidence["validation"], "sqlglot_postgres")
        self.assertNotIn("NOT_FOR_EVIDENCE", json.dumps(evidence))
        self.assertNotIn("request_id", evidence)

    def test_local_or_unavailable_redis_does_not_pass(self):
        evidence = CHECK._case(self.case, "TEST_TOKEN_NOT_FOR_EVIDENCE",
                               self._request({"runtime": "local", "validation": "template_only", "trace_state": "unavailable"}))
        self.assertFalse(evidence["redis_roundtrip"])
        self.assertEqual(evidence["checks"], ["unexpected_runtime", "missing_sqlglot_audit", "redis_trace_unavailable"])

    def test_extra_redis_payload_is_rejected_but_not_saved(self):
        evidence = CHECK._case(self.case, "TEST_TOKEN_NOT_FOR_EVIDENCE",
                               self._request(summary_updates={"answer": "TEST_ANSWER_NOT_FOR_EVIDENCE"}))
        self.assertEqual(evidence["checks"], ["redis_summary_mismatch"])
        self.assertNotIn("NOT_FOR_EVIDENCE", json.dumps(evidence))

    def test_http_failures_are_written_as_redacted_error_codes(self):
        def request(*args):
            raise HTTPError("test://localhost", 503, "TEST_MESSAGE_NOT_FOR_EVIDENCE", {}, None)

        evidence = CHECK._case(self.case, "TEST_TOKEN_NOT_FOR_EVIDENCE", request)
        self.assertEqual(evidence["checks"], ["agent_http_503"])
        self.assertNotIn("NOT_FOR_EVIDENCE", json.dumps(evidence))


if __name__ == "__main__":
    unittest.main()
