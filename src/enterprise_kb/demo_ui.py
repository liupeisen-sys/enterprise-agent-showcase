"""Local demonstration UI. No imported company material or credentials."""
import hashlib
import json
import math
import os
from pathlib import Path

from fastapi.responses import FileResponse

from .policy import MODES

ROOT = Path(__file__).resolve().parents[2]


def _benchmark_summary(root: Path):
    reports = root / "reports"
    candidates = (
        (reports / "github-actions-verified" / "postgres-ablation.json",
         "PostgresStore", "github_actions_postgres"),
        (reports / "ablation.json", "MemoryStore", "memory_baseline"),
    )
    try:
        fingerprints = {
            label: hashlib.sha256((root / "data" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for label, name in (("corpus_sha256", "corpus.json"), ("questions_sha256", "questions.jsonl"))
        }
    except OSError:
        return {"report_source": "unavailable", "modes": {}}
    metrics = ("recall", "ndcg", "mrr", "p50_ms", "p95_ms", "mean_context_token_units", "cost_usd")
    for path, backend, source in candidates:
        try:
            report = json.loads(path.read_text(encoding="utf-8-sig"))
            values_by_mode = report["modes"]
            if (report["retrieval_backend"] != backend or not isinstance(values_by_mode, dict)
                    or set(values_by_mode) != MODES):
                continue
            if backend == "PostgresStore" and report["backend_id"] != "postgresql-pgvector":
                continue
            if any(report[key] != digest for key, digest in fingerprints.items()):
                continue
            counts = {k: report[k] for k in ("queries", "retrieval_calls_measured", "k", "repeats")}
            if not all(type(n) is int and n > 0 for n in counts.values()) or counts["k"] != 5:
                continue
            if counts["retrieval_calls_measured"] != counts["queries"] * counts["repeats"] * len(MODES):
                continue
            modes = {
                mode: {key: values[key] for key in metrics}
                for mode, values in values_by_mode.items()
            }
            if any(
                any(type(value) not in {float, int} or not math.isfinite(value) or value < 0
                    for value in row.values())
                or any(row[key] > 1 for key in ("recall", "ndcg", "mrr"))
                or row["p50_ms"] > row["p95_ms"]
                or row["cost_usd"] != 0
                for row in modes.values()
            ):
                continue
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            continue
        return {"report_source": source, "retrieval_backend": backend, **counts, "modes": modes}
    return {"report_source": "unavailable", "modes": {}}


def mount_demo(app):
    @app.get("/", include_in_schema=False)
    def workspace():
        return FileResponse(Path(__file__).with_name("demo.html"))

    @app.get("/demo/benchmark", include_in_schema=False)
    def benchmark():
        return _benchmark_summary(ROOT)

    @app.get("/demo/examples", include_in_schema=False)
    def examples():
        path = ROOT / "data" / "questions.jsonl"
        ids = ["Q028", "Q044", "Q055", "Q001"]
        examples_by_id = {c["id"]: c["question"] for line in path.read_text(encoding="utf-8").splitlines()
                          if line.strip() and (c := json.loads(line))["id"] in ids}
        return {"questions": [examples_by_id[i] for i in ids],
                "local_demo": os.getenv("KB_LOCAL_DEMO") == "1"}
