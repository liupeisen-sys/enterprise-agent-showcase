"""Render the project engineering handbook from Markdown and JSON evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FONT = "STSong-Light"
INK, NAVY, MUTED, GREEN, RULE = map(
    colors.HexColor, ("#152a42", "#173858", "#48627a", "#14685a", "#d8e4ed")
)
pdfmetrics.registerFont(UnicodeCIDFont(FONT))


def style(name, size, leading, color=INK, **kwargs):
    return ParagraphStyle(
        name, fontName=FONT, fontSize=size, leading=leading,
        textColor=color, alignment=TA_LEFT, wordWrap="CJK", **kwargs,
    )


COVER = style("cover", 31, 42, NAVY, spaceAfter=18)
EYEBROW = style("eyebrow", 12, 18, GREEN, spaceAfter=18)
H2 = style("heading", 18, 26, NAVY, spaceBefore=14, spaceAfter=8, keepWithNext=True)
H3 = style("subheading", 12, 18, GREEN, spaceBefore=7, spaceAfter=4, keepWithNext=True)
BODY = style("body", 10.5, 17, spaceAfter=8, allowWidows=0, allowOrphans=0)
SMALL = style("small", 9, 13, MUTED, spaceAfter=6)
CODE = style(
    "code", 9, 14, NAVY, backColor=colors.HexColor("#eef4f8"),
    borderPadding=6, leftIndent=6, rightIndent=6, spaceAfter=8,
)


def par(value, p=BODY):
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", str(value))
    value = value.replace("**", "").replace("`", "").replace("\u2011", "-")
    return Paragraph(escape(value), p)


def footer(canvas, doc):
    canvas.setTitle("企业数据知识 Agent｜工程手册")
    canvas.setAuthor("Data Desk")
    width, height = A4
    canvas.setStrokeColor(RULE)
    canvas.line(46, 35, width - 46, 35)
    canvas.setFont(FONT, 8.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 22, "DATA DESK  /  项目工程手册")
    canvas.drawRightString(width - 46, 22, f"{doc.page:02d}")
    if doc.page > 1:
        canvas.drawString(46, height - 27, "企业数据知识 Agent")
        canvas.drawRightString(width - 46, height - 27, "合成语料  /  部署与验证")


def metrics_table(report):
    rows = [["模式", "Recall@5", "NDCG@5", "MAP@5", "P50 / P95 ms", "上下文均值"]]
    for name in ("bm25", "symbol", "vector", "rrf"):
        row = report["modes"][name]
        rows.append([
            name, f"{row['recall']:.3f}", f"{row['ndcg']:.3f}", f"{row['map']:.3f}",
            f"{row['p50_ms']:.3f} / {row['p95_ms']:.3f}", f"{row['mean_context_token_units']:.1f}",
        ])
    table = Table(
        [[par(value, SMALL) for value in row] for row in rows],
        colWidths=[58, 75, 75, 70, 115, 88], repeatRows=1,
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1f8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f9fb")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def live_section(run, deploy, smoke):
    versions, pg = deploy["package_versions"], smoke["postgres"]
    sql_count = sum(row["actual"] == "sql_preview" for row in deploy["rows"])
    return [
        par("输入报告的整栈验收", H2),
        par(f"采集时间：{deploy['checked_at_utc'][:16].replace('T', ' ')} UTC。"
            f"PostgreSQL {pg['postgres'].split()[0]}；pgvector {pg['pgvector']}；"
            f"Redis {smoke['redis_server_version']}；LangGraph {versions['langgraph']}；"
            f"SQLGlot {versions['sqlglot']}。"),
        par(f"{run['queries']} 题，四组各 {run['repeats']} 轮，共 {run['retrieval_calls_measured']:,} 次检索。"
            f"直接工作流 {run['policy']['passed']}/{run['policy']['total']}，"
            f"HTTP 与 Redis 摘要回读 {deploy['passed']}/{deploy['total']}；"
            f"{sql_count} 份 SQL 草稿均完成 SQLGlot 静态校验，仍需人工复核且未执行。"),
        metrics_table(run),
        Spacer(1, 9),
        par(f"检索耗时不包含 HTTP 或 Redis。上下文口径为 {run['tokenizer']}；"
            "这组验收未调用模型，计费输入、输出和模型 API 费用均为零。"
            "结果不是业务 SQL 执行正确率、模型效果或生产 SLA。"),
    ]


def render(output, live=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    data = json.loads((ROOT / "reports/ablation.json").read_text(encoding="utf-8"))
    lines = (ROOT / "docs/handbook.md").read_text(encoding="utf-8").splitlines()
    sections = [line[3:].strip() for line in lines if line.startswith("## ")]
    story = [
        Spacer(1, 51),
        par("DATA DESK   /   ENGINEERING HANDBOOK", EYEBROW),
        Paragraph("企业数据知识 Agent<br/>工程手册", COVER),
        par("知识目录 / 检索与编排 / SQL 草稿 / 部署验收", H3),
        par("本手册描述代码、部署、评测与系统边界。所有示例使用合成语料，不连接经营数据库。"),
        Spacer(1, 16),
        par("内容导航", H2),
        *[par(section, SMALL) for section in sections],
        PageBreak(),
    ]
    if live:
        story.extend(live_section(*live))
    story.extend([
        par("历史内存基线", H2),
        par(f"{data['queries']} 条问题，{data['corpus_documents']} 条合成文档，"
            f"{data['retrieval_calls_measured']:,} 次计时检索；"
            f"{data['policy']['passed']}/{data['policy']['total']} 项流程状态回归通过。"),
        metrics_table(data),
        Spacer(1, 9),
        par("本地内存路径的耗时包括编码、排序与文档装配，不含网络、模型或业务执行。"
            "与数据库报告的运行环境不同，不用于直接推算迁移的性能影响。"),
        par("逐题、逐轮时延和运行轨迹见项目 reports/ 下的 JSON。计费模型未参与该历史基线。"),
    ])
    block, fenced = [], False

    def emit_code():
        if block:
            html = "<br/>".join(escape(line).replace("  ", "&#160;&#160;") or "&#160;" for line in block)
            story.append(Paragraph(html, CODE))
            block.clear()

    for line in lines:
        text = line.strip()
        if text.startswith("```"):
            if fenced:
                emit_code()
            fenced = not fenced
        elif fenced:
            block.append(line)
        elif not text or text.startswith("# "):
            continue
        elif text.startswith("## "):
            story.append(par(text[3:], H2))
        elif text.startswith("### "):
            story.append(par(text[4:], H3))
        elif text.startswith("> "):
            story.append(par(text[2:], SMALL))
        else:
            story.append(par(text))
    emit_code()
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=49, bottomMargin=46,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence", type=Path, help="include the validated deployment JSON reports")
    args = parser.parse_args()
    if args.evidence:
        from verify_evidence import validate
        render(args.output, validate(args.evidence))
    else:
        render(args.output)
