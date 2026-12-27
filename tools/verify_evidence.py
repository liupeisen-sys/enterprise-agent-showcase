"""Validate a live-run evidence bundle before using its numbers in documents."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("bm25", "symbol", "vector", "rrf")


def check(predicate, message):
    if not predicate:
        raise ValueError(message)


def digest(path):
    # ZIP releases use LF; tolerate CRLF from manually copied Windows checkouts.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def validate(directory: Path):
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8-sig"))

    run = load("postgres-ablation.json")
    deploy = load("deployment-evidence.json")
    smoke = load("storage-smoke.json")
    target = {"status": "ready", "backend": "postgresql-pgvector", "state": "redis",
              "runtime": "langgraph", "synthetic_demo": True}
    check(all(deploy["health"].get(key) == value for key, value in target.items()),
          "health does not identify the full deployed stack")
    check(deploy.get("schema_version") == 1 and deploy.get("errors") == [],
          "the HTTP run did not complete cleanly")
    check(run.get("retrieval_backend") == "PostgresStore" and run.get("backend_id") == target["backend"],
          "retrieval report is not PostgreSQL")
    check(smoke.get("redis_ttl_round_trip") is True and smoke.get("runtime_read_only") is True,
          "storage smoke did not verify Redis TTL and read-only document role")
    postgres = smoke["postgres"]
    for version in (postgres.get("postgres"), postgres.get("pgvector"),
                    smoke.get("redis_server_version"), *(deploy["package_versions"].get(k) for k in ("langgraph", "sqlglot"))):
        check(isinstance(version, str) and version.strip(), "missing deployment version")
    for pkg in ("langgraph", "sqlglot", "psycopg", "numpy"):
        check(run["package_versions"].get(pkg) == deploy["package_versions"].get(pkg)
              and bool(run["package_versions"].get(pkg)), f"{pkg} version mismatch")
    expected_smoke = {(mode, role) for mode in MODES for role in ("viewer", "analyst")}
    check(expected_smoke == {(row["mode"], row["role"]) for row in smoke["rank_checks"]}, "missing storage parity")
    for key, filename in (("corpus_sha256", "corpus.json"), ("questions_sha256", "questions.jsonl")):
        local = digest(ROOT / "data" / filename)
        check(run.get(key) == deploy.get(key) == local, f"{filename} fingerprint mismatch")
    cases = {row["id"]: row for line in (ROOT / "data/questions.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip() and (row := json.loads(line))}
    check(len(cases) == run["queries"] == 72 and run["k"] == 5 and run["repeats"] == 7,
          "expected 72 questions and 7 repeats at K=5")
    check(run["retrieval_calls_measured"] == 2016 and set(run["modes"]) == set(MODES),
          "missing ablation modes or samples")
    samples = run["rows"]
    check(len(samples) == 288 and {(row["id"], row["mode"]) for row in samples}
          == {(case, mode) for case in cases for mode in MODES}, "bad per-query ablation coverage")
    for row in samples:
        times = row["latency_ms"]
        check(len(times) == 7 and all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in times),
              "missing or invalid per-query timings")
    for mode in MODES:
        metrics = run["modes"][mode]
        for key in ("precision", "recall", "hit_rate", "all_evidence", "mrr", "map", "ndcg"):
            check(0 <= metrics[key] <= 1, f"invalid {key} in {mode}")
        check(metrics["judged_queries"] == 62 and 0 <= metrics["p50_ms"] <= metrics["p95_ms"]
              and math.isfinite(metrics["p95_ms"]), f"bad latency or denominator in {mode}")
        check(all(metrics[key] == 0 for key in ("billable_input_tokens", "billable_output_tokens",
                                               "provider_calls", "cost_usd")), "unexpected provider usage")

    for label, section in (("direct policy", run["policy"]), ("HTTP policy", deploy)):
        check(section["passed"] == section["total"] == 72, f"{label} did not pass all 72")
        rows = section["rows"]
        check(len(rows) == 72 and {row["id"] for row in rows} == set(cases), f"bad {label} IDs")
        for row in rows:
            check(row["expected"] == row["actual"] == cases[row["id"]]["expected_status"]
                  and row["runtime"] == "langgraph", f"{label} failed: {row['id']}")
            if row["expected"] == "sql_preview":
                check(row.get("validation") == "sqlglot_postgres", f"SQL AST not verified: {row['id']}")
            if label == "HTTP policy":
                check(row.get("redis_roundtrip") is True and row.get("checks") == []
                      and row.get("role") == cases[row["id"]]["role"],
                      f"HTTP role, policy, or Redis trace failed: {row['id']}")
            else:
                check(row.get("execution") == "disabled"
                      and (row["expected"] != "sql_preview" or row.get("requires_human_approval") is True),
                      f"SQL execution or human-review contract failed: {row['id']}")
    return run, deploy, smoke


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        run, deploy, smoke = validate(args.evidence)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Evidence rejected: {error}\n")
    print(f"Evidence structurally verified: {run['retrieval_calls_measured']} searches, "
          f"{run['policy']['passed']}/72 direct and {deploy['passed']}/72 HTTP cases.")
