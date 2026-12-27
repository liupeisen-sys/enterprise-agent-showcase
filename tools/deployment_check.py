"""Run the checked-in synthetic suite via the live API and save redacted evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:8000"
EXPECTED_HEALTH = {
    "status": "ready", "backend": "postgresql-pgvector", "state": "redis",
    "runtime": "langgraph", "synthetic_demo": True,
}
CASE_GROUPS = {
    "lookup": (24, "answered"), "multi_join": (18, "sql_preview"),
    "ambiguity": (10, "clarify"), "authorization": (10, "refused"),
    "out_of_scope": (10, "no_evidence"),
}
GROUPS = {status for _, status in CASE_GROUPS.values()}
NODES = {"authorize", "retrieve", "check_evidence", "answer", "draft", "audit", "finish"}
RUNTIMES = {"langgraph", "local"}
VALIDATIONS = {"sqlglot_postgres", "template_only", "blocked"}
PACKAGES = ("fastapi", "langgraph", "sqlglot", "psycopg", "psycopg-pool", "redis", "numpy")
MAX_RESPONSE_BYTES = 1_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any):
        return None


def _safe_value(value: Any, allowed: set[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _request(opener, route: str, token: str | None = None, body: dict | None = None) -> dict:
    headers = {"Accept": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    with opener.open(Request(ORIGIN + route, headers=headers, data=data), timeout=15) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("response exceeds size budget")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("expected HTTP JSON object")
    return payload


def _error_code(error: Exception) -> str:
    if isinstance(error, HTTPError):
        return f"http_{error.code}"
    if isinstance(error, (URLError, TimeoutError, OSError)):
        return "connection_or_timeout"
    return "invalid_response"


def _case(item: dict, token: str, request) -> dict:
    expected = item["expected_status"]
    row = {
        "id": item["id"], "category": item["category"], "role": item["role"],
        "expected": expected, "actual": None, "runtime": None, "validation": None,
        "redis_roundtrip": False, "trace": [], "checks": [],
    }
    failures = row["checks"]
    try:
        started = perf_counter_ns()
        result = request("/v1/agent", token, {"question": item["question"], "mode": "rrf"})
        row["http_ms"] = round((perf_counter_ns() - started) / 1e6, 6)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        failures.append(f"agent_{_error_code(error)}")
        return row

    row["actual"] = _safe_value(result.get("status"), GROUPS)
    row["runtime"] = _safe_value(result.get("runtime"), RUNTIMES)
    row["validation"] = _safe_value(result.get("validation"), VALIDATIONS)
    trace = result.get("trace")
    if isinstance(trace, list) and all(isinstance(node, dict) for node in trace):
        row["trace"] = [label for node in trace if (label := _safe_value(node.get("node"), NODES))]
    labels = row["trace"]
    if row["actual"] != expected:
        failures.append("status_mismatch")
    if result.get("runtime") != "langgraph":
        failures.append("unexpected_runtime")
    if result.get("tenant") != "demo" or result.get("role") != row["role"] or result.get("mode") != "rrf":
        failures.append("unexpected_identity_or_mode")
    if result.get("execution") != "disabled":
        failures.append("execution_not_disabled")
    if not isinstance(trace, list) or len(labels) != len(trace) or labels[:1] != ["authorize"] or labels[-1:] != ["finish"]:
        failures.append("unexpected_trace")

    if expected == "sql_preview":
        audited = isinstance(trace, list) and any(
            isinstance(node, dict) and node.get("node") == "audit" and node.get("checked") is True
            and node.get("type") == "sqlglot_postgres" for node in trace
        )
        if row["validation"] != "sqlglot_postgres" or not audited or "draft" not in labels:
            failures.append("missing_sqlglot_audit")
        sql = result.get("sql")
        if not isinstance(sql, str) or not sql.strip() or result.get("requires_human_approval") is not True:
            failures.append("missing_sql_preview_or_approval")
    else:
        if result.get("sql") is not None or result.get("requires_human_approval") is not False:
            failures.append("unexpected_sql_preview")
        if expected in {"refused", "clarify"} and labels != ["authorize", "finish"]:
            failures.append("unexpected_authorization_route")

    req_id = result.get("request_id")
    if result.get("trace_state") != "redis" or not isinstance(req_id, str) or not re.fullmatch(r"[0-9a-f]{32}", req_id):
        failures.append("redis_trace_unavailable")
        return row
    try:
        summary = request(f"/v1/runs/{req_id}", token)
        row["redis_roundtrip"] = summary == {
            "status": row["actual"], "mode": "rrf", "nodes": labels, "elapsed_ms": result.get("elapsed_ms"),
        }
        if not row["redis_roundtrip"]:
            failures.append("redis_summary_mismatch")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        failures.append(f"redis_{_error_code(error)}")
    return row


def _versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    path = ROOT / "data" / "questions.jsonl"
    raw_questions = path.read_bytes()
    corpus = (ROOT / "data" / "corpus.json").read_bytes()
    items = [json.loads(line) for line in raw_questions.decode("utf-8").splitlines() if line.strip()]
    if len(items) != 72 or {item["id"] for item in items} != {f"Q{i:03}" for i in range(1, 73)}:
        parser.error("use the 72 unique checked-in synthetic cases")
    if Counter(item["category"] for item in items) != {key: value[0] for key, value in CASE_GROUPS.items()}:
        parser.error("unexpected category counts in fixtures")
    if any(item["role"] not in {"viewer", "analyst"} or
           item["expected_status"] != CASE_GROUPS[item["category"]][1] for item in items):
        parser.error("unexpected role or status in fixtures")

    tokens = {
        "viewer": os.getenv("KB_DEMO_VIEWER_TOKEN"), "analyst": os.getenv("KB_DEMO_ANALYST_TOKEN"),
    }
    report = {
        "schema_version": 1, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "health": {}, "package_versions": _versions(), "errors": [], "rows": [],
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "questions_sha256": hashlib.sha256(raw_questions).hexdigest(), "passed": 0, "total": len(items),
    }
    if not all(tokens.values()) or tokens["viewer"] == tokens["analyst"]:
        report["errors"].append("distinct_demo_tokens_required")
    if not all(report["package_versions"].values()):
        report["errors"].append("deployment_packages_missing")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        health = _request(opener, "/health")
        if health.get("llm_enabled") is True:
            report["errors"].append("disable_llm_for_baseline")
        report["health"] = {
            key: expected if type(health.get(key)) is type(expected) and health[key] == expected else None
            for key, expected in EXPECTED_HEALTH.items()
        }
        if report["health"] != EXPECTED_HEALTH:
            report["errors"].append("unexpected_deployment_health")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        report["errors"].append(f"health_{_error_code(error)}")
    if not report["errors"]:
        def request(route: str, token: str, body: dict | None = None) -> dict:
            return _request(opener, route, token, body)

        report["rows"] = [_case(item, tokens[item["role"]], request) for item in items]
        report["passed"] = sum(not row["checks"] for row in report["rows"])

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"HTTP policy + Redis round trip: {report['passed']}/{report['total']}")
    for issue in report["errors"]:
        print(f"deployment: {issue}")
    for row in report["rows"]:
        if row["checks"]:
            print(f"{row['id']}: {', '.join(row['checks'])}")
    return int(bool(report["errors"] or report["passed"] != report["total"]))


if __name__ == "__main__":
    raise SystemExit(main())
