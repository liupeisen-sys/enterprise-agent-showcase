"""Render README and project handbook candidates from validated deployment evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from statistics import median, quantiles

from verify_evidence import MODES, ROOT, validate

START = "<!-- live-evidence:start -->"
END = "<!-- live-evidence:end -->"
LABELS = {"bm25": "BM25", "symbol": "符号", "vector": "LSA 向量", "rrf": "混合 RRF"}


def render_summary(run, deploy, smoke) -> str:
    versions = deploy["package_versions"]
    pg = smoke["postgres"]
    checked = datetime.fromisoformat(deploy["checked_at_utc"]).astimezone(timezone.utc)
    judged = run["modes"]["bm25"]["judged_queries"]
    sql_count = sum(row["actual"] == "sql_preview" for row in deploy["rows"])
    http_ms = [row["http_ms"] for row in deploy["rows"]]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in http_ms):
        raise ValueError("invalid HTTP latency observations")
    p50, p95 = median(http_ms), quantiles(http_ms, n=100, method="inclusive")[94]
    recall_pp = (run["modes"]["rrf"]["recall"] - run["modes"]["bm25"]["recall"]) * 100
    out = [
        f"报告采集时间：**{checked:%Y-%m-%d %H:%M UTC}**。"
        f"PostgreSQL **{pg['postgres'].split()[0]}**、pgvector **{pg['pgvector']}**、"
        f"Redis 服务端 **{smoke['redis_server_version']}**、LangGraph **{versions['langgraph']}**、"
        f"SQLGlot **{versions['sqlglot']}**。这是独立于可选 LLM 的部署回归。",
        "",
        "| 检索模式 | Recall@5 | NDCG@5 | MRR@5 | MAP@5 | 全证据@5 | P50 / P95 ms | 平均上下文单位 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODES:
        m = run["modes"][name]
        out.append(f"| {LABELS[name]} | {m['recall']:.3f} | {m['ndcg']:.3f} | {m['mrr']:.3f} | "
                   f"{m['map']:.3f} | {m['all_evidence']:.3f} | {m['p50_ms']:.3f} / {m['p95_ms']:.3f} | "
                   f"{m['mean_context_token_units']:.1f} |")
    out.extend([
        "",
        f"- **{run['retrieval_calls_measured']:,} 次 PostgreSQL 检索**：{run['queries']} 题、四组、"
        f"{run['repeats']} 轮、K={run['k']}；{judged} 题有排序标注。"
        f"RRF 相对 BM25 的 Recall@5 变化为 {recall_pp:+.1f} 个百分点。",
        f"- **{run['policy']['passed']}/{run['policy']['total']} 直接 LangGraph、"
        f"{deploy['passed']}/{deploy['total']} HTTP 与 Redis 摘要回读通过**。"
        f"{sql_count} 份 SQL 草稿均通过 SQLGlot 验证，仍需人工复核且不执行。",
        f"- 检索耗时不包含 HTTP 或 Redis；单独的 HTTP P50/P95 为 **{p50:.3f} / {p95:.3f} ms**，"
        "不含随后发出的 Redis 回读请求。两者都不是生产 SLA。",
        f"- 上下文计数为 `{run['tokenizer']}`；本报告未调用外部模型，"
        "计费输入、输出和模型 API 费用均为零。不是生成质量或模型延迟验收。",
    ])
    return "\n".join(out)


def render_readme(run, deploy, smoke, readme: str | None = None) -> str:
    if readme is None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = f"{START}\n\n{render_summary(run, deploy, smoke)}\n\n{END}"
    if START in readme or END in readme:
        if readme.count(START) != 1 or readme.count(END) != 1 or readme.index(START) > readme.index(END):
            raise ValueError("expected one ordered live-evidence marker pair")
        return readme[:readme.index(START)] + block + readme[readme.index(END) + len(END):]

    # Accept the previous README layout once; leave its archived report links and remaining content intact.
    heading = re.search(r"^## 3\. GitHub Actions 完整栈实测[^\n]*\n", readme, re.MULTILINE)
    if not heading:
        raise ValueError("missing live-evidence markers or legacy deployment heading")
    links = re.search(r"^原始产物[：:]", readme[heading.end():], re.MULTILINE)
    if not links:
        raise ValueError("cannot locate the archived report links in the legacy README")
    return readme[:heading.end()] + "\n" + block + "\n\n" + readme[heading.end() + links.start():]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == ROOT:
        parser.error("use a separate output directory")
    readme = args.output / "README.md"
    pdf = args.output / "enterprise-agent-handbook-live.pdf"
    if readme.exists() or pdf.exists():
        parser.error("files already exist: use a new output directory")
    try:
        live = validate(args.evidence)
        rendered = render_readme(*live)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Evidence rejected: {error}\n")

    from render_handbook import render

    args.output.mkdir(parents=True, exist_ok=True)
    render(pdf, live)
    with readme.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    print(f"Created {readme} and {pdf}; the source README and archived reports are unchanged.")


if __name__ == "__main__":
    main()
