"""Paired four-way retrieval ablation; no network or model billing."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from enterprise_kb.store import build_store, corpus_fingerprint

ROOT = Path(__file__).resolve().parent
MODES = ("bm25", "symbol", "vector", "rrf")


def quantile(values, q):
    ordered = sorted(values)
    i = (len(ordered) - 1) * q
    lo, hi = int(i), math.ceil(i)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)


def measure(ranked, grades, k):
    if not grades:
        return None
    ranked = list(dict.fromkeys(ranked))[:k]
    rel = [grades.get(i, 0) for i in ranked]
    found = [i for i, grade in enumerate(rel, 1) if grade > 0]
    dcg = lambda xs: sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(xs, 1))
    return {
        "precision": len(found) / k, "recall": len(found) / len(grades),
        "hit_rate": float(bool(found)), "all_evidence": float(len(found) == len(grades)),
        "mrr": 1 / found[0] if found else 0,
        "map": sum(j / i for j, i in enumerate(found, 1)) / len(grades),
        "ndcg": dcg(rel) / dcg(sorted(grades.values(), reverse=True)[:k]),
    }


def main():
    from enterprise_kb.graph import context_units, count_tokens, serialize_context

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--k", type=int, default=5)
    cli.add_argument("--repeats", type=int, default=7)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--policy", action="store_true", help="also check routed graph outcomes")
    cli.add_argument("--runtime", choices=("langgraph", "local"), default="langgraph")
    cli.add_argument("--require-postgres", action="store_true",
                     help="reject any fallback backend and require LangGraph policy validation")
    args = cli.parse_args()
    if not 1 <= args.k <= 20 or not 1 <= args.repeats <= 100:
        cli.error("require 1 <= k <= 20 and 1 <= repeats <= 100")
    corpus = ROOT / "data/corpus.json"
    dataset = ROOT / "data/questions.jsonl"
    docs = json.loads(corpus.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert 50 <= len(cases) <= 100 and len({c["id"] for c in cases}) == len(cases)
    documents = {d["id"]: d for d in docs}
    for case in cases:
        for doc_id, grade in case["qrels"].items():
            assert doc_id in documents and grade in (1, 2, 3)
            assert case["role"] in documents[doc_id].get("acl", ["viewer", "analyst"])
    store = build_store()
    if args.require_postgres and (store.backend != "postgresql-pgvector"
                                  or args.runtime != "langgraph" or not args.policy):
        cli.error("--require-postgres needs the PostgreSQL connection, LangGraph and --policy")
    if store.fingerprint("demo") != corpus_fingerprint(docs):
        raise RuntimeError("seeded data and benchmark corpus differ; reseed before comparing")
    backend = type(store).__name__
    assert store.search("demo_invoice", mode="symbol", limit=1, tenant="demo"), "empty index: seed the store first"
    randomizer = random.Random(572)
    jobs = [(c, m) for c in cases for m in MODES]
    observations = defaultdict(list)
    rankings = {}
    # One unmeasured warm-up per ranker, then shuffled pairs per repeat.
    for mode in MODES:
        store.search("demo_invoice", mode=mode, limit=args.k, tenant="demo")
    for _ in range(args.repeats):
        randomizer.shuffle(jobs)
        for case, mode in jobs:
            start = time.perf_counter_ns()
            hits = store.search(case["question"], mode=mode, limit=args.k,
                                tenant="demo", role=case["role"])
            elapsed = (time.perf_counter_ns() - start) / 1e6
            key = (case["id"], mode)
            observations[key].append(elapsed)
            if key not in rankings:
                ids = [item["id"] for item in hits]
                rankings[key] = (ids, count_tokens(serialize_context(hits)))
            else:
                assert rankings[key][0] == [item["id"] for item in hits], key

    scored = []
    by_mode = {}
    for mode in MODES:
        for case in cases:
            key = (case["id"], mode)
            ids, tokens = rankings[key]
            scored.append(dict(id=case["id"], category=case["category"], mode=mode, ids=ids,
                               context_token_units=tokens, metrics=measure(ids, case["qrels"], args.k),
                               latency_ms=[round(x, 6) for x in observations[key]]))
        rows = [row for row in scored if row["mode"] == mode]
        judged = [row for row in rows if row["metrics"] is not None]
        timings = [x for row in rows for x in row["latency_ms"]]
        n = len(judged)
        by_mode[mode] = {
            **{key: round(statistics.mean(row["metrics"][key] for row in judged), 6)
               for key in judged[0]["metrics"]},
            "judged_queries": n, "p50_ms": round(quantile(timings, 0.5), 6),
            "p95_ms": round(quantile(timings, 0.95), 6),
            "mean_context_token_units": round(statistics.mean(row["context_token_units"] for row in rows), 2),
            "context_token_units_total": sum(row["context_token_units"] for row in rows),
            "provider_calls": 0, "billable_input_tokens": 0, "billable_output_tokens": 0, "cost_usd": 0,
            "per_category": {
                cat: {"queries": len(group), "recall": round(statistics.mean(x["metrics"]["recall"] for x in group), 6),
                      "ndcg": round(statistics.mean(x["metrics"]["ndcg"] for x in group), 6)}
                for cat in sorted({row["category"] for row in judged})
                if (group := [row for row in judged if row["category"] == cat])
            },
        }
    result = {
        "retrieval_backend": backend, "python": platform.python_version(), "machine": platform.machine(),
        "backend_id": store.backend,
        "queries": len(cases), "category_counts": dict(Counter(c["category"] for c in cases)),
        "corpus_documents": len(docs), "k": args.k, "repeats": args.repeats, "random_seed": 572,
        "retrieval_calls_measured": len(jobs) * args.repeats,
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "tokenizer": context_units("")[1],
        "retrieval_scope": "All questions through each ranker; ranking metrics use nonempty qrels only. Policy is tested separately.",
        "modes": by_mode, "rows": scored,
    }
    if args.policy:
        from enterprise_kb.graph import build_agent

        agent = build_agent(store, runtime=args.runtime)
        statuses = []
        for case in cases:
            outcome = agent.run(case["question"], tenant="demo", role=case["role"])
            statuses.append(dict(id=case["id"], category=case["category"], expected=case["expected_status"],
                                 actual=outcome["status"], trace=[x["node"] for x in outcome["trace"]],
                                 runtime=outcome.get("runtime", "unspecified"),
                                 validation=outcome.get("validation"), execution=outcome.get("execution"),
                                 requires_human_approval=outcome.get("requires_human_approval")))
        result["policy"] = {"passed": sum(x["expected"] == x["actual"] for x in statuses),
                            "total": len(statuses), "rows": statuses}
        if args.require_postgres:
            result["package_versions"] = {name: importlib.metadata.version(name)
                                          for name in ("langgraph", "sqlglot", "psycopg", "numpy")}
    dumped = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(dumped + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "policy")}
                     | ({"policy": {k: v for k, v in result["policy"].items() if k != "rows"}} if args.policy else {}),
                     ensure_ascii=False, indent=2))
    if args.policy and result["policy"]["passed"] != len(cases):
        raise SystemExit("policy outcome mismatches; see the saved report")
    if args.require_postgres and any(
        row["runtime"] != "langgraph" or row["execution"] != "disabled"
        or (row["actual"] == "sql_preview" and (row["validation"] != "sqlglot_postgres"
                                              or row["requires_human_approval"] is not True))
        for row in result["policy"]["rows"]
    ):
        raise SystemExit("full-stack policy validation requirements did not pass")


if __name__ == "__main__":
    main()
