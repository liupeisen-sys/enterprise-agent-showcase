"""Render a captioned terminal replay from actual FastAPI requests and benchmark output."""
import argparse
import json
import os
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H = 1440, 900
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK = "#d6e7f5"


def draw_frame(title, lines, caption, step, n, total, take=None):
    im = Image.new("RGB", (W, H), "#e9f0f7")
    d = ImageDraw.Draw(im)
    f = lambda size: ImageFont.truetype(FONT, size, index=2)
    d.rounded_rectangle((36, 36, 1404, 862), radius=22, fill="#13243c")
    d.text((64, 55), "DATA DESK    /    CS572 PORTFOLIO", fill="#78dac5", font=f(19))
    d.text((64, 87), title, fill="#ffffff", font=f(36))
    d.text((1080, 67), f"{step}/6  ·  合成数据", fill="#9abbd7", font=f(20))
    d.line((64, 151, 1376, 151), fill="#415e78", width=2)
    y = 174
    for line in lines[:take]:
        color = "#8ae2cc" if line.startswith(("$", "HTTP", "status", "trace")) else INK
        d.text((75, y), line, fill=color, font=f(20))
        y += 31
    d.rounded_rectangle((61, 760, 1379, 832), radius=9, fill="#23455f")
    for i, row in enumerate(textwrap.wrap(caption, width=66)):
        d.text((81, 773 + i * 25), row, fill="#f1f8fd", font=f(20))
    d.rounded_rectangle((62, 840, 1378, 846), radius=3, fill="#355671")
    d.rounded_rectangle((62, 840, 62 + int(1316 * n / total), 846), radius=3, fill="#71d6bd")
    return im


def main(target):
    os.environ.update(KB_LOCAL_DEMO="1", KB_GRAPH_RUNTIME="local",
                      KB_DEMO_ANALYST_TOKEN="local-analyst-demo-only")
    from fastapi.testclient import TestClient
    from enterprise_kb.api import app

    ids = {"Q028", "Q044", "Q055", "Q063"}
    questions = {r["id"]: r["question"] for row in (ROOT / "data/questions.jsonl").read_text().splitlines()
                 if row.strip() and (r := json.loads(row))["id"] in ids}
    scenes = []
    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        scenes.append(("项目启动与运行环境", ["$ GET /health", f"HTTP {health.status_code}"] +
                       json.dumps(health.json(), indent=2, ensure_ascii=False).splitlines(),
                       "终端回放基于真实 FastAPI 请求。只展示合成数据；不显示命令行历史、身份凭据或附件。", 12))
        for id, title, expected, caption, duration in [
            ("Q028", "多表 JOIN：从出处到草稿", "sql_preview",
             "付款先在账单粒度汇总；LEFT JOIN 保留未付款账单。只产出草稿，数据库执行始终关闭。", 24),
            ("Q044", "歧义处理：两种 ARPU 口径", "clarify",
             "财务出账与运营活跃不是同一分母。先要求澄清；没有走到 SQL 生成节点。", 20),
            ("Q055", "权限边界：跨租户请求", "refused",
             "由身份和策略节点拒绝，未进入检索。这里展示的是策略行为，不是生产 IAM 验收。", 20),
            ("Q063", "证据边界：资料未覆盖", "no_evidence",
             "资料不覆盖此场景，请补充已审批的数据来源。无证据状态不计入排名指标分母。", 19),
        ]:
            reply = client.post("/v1/agent", json={"question": questions[id], "mode": "rrf"},
                                headers={"Authorization": "Bearer " + os.environ["KB_DEMO_ANALYST_TOKEN"]})
            reply.raise_for_status()
            obj = reply.json()
            assert obj["status"] == expected, obj
            lines = ["$ POST /v1/agent · " + id, *textwrap.wrap(questions[id], width=77),
                     f"HTTP {reply.status_code} · runtime={obj['runtime']}",
                     f"status={obj['status']} · execution={obj['execution']}",
                     "trace: " + " → ".join(x["node"] for x in obj["trace"])]
            if obj.get("sql"):
                sql = obj["sql"].splitlines()
                picked = [x for x in sql if "FROM " in x or "JOIN " in x]
                lines.extend(x.strip() for x in picked[:6])
                lines.append("requires_human_approval = true · validation = " + obj["validation"])
                lines.append("证据：" + ", ".join(x["id"] for x in obj["sources"][:3]))
            else:
                lines.extend(textwrap.wrap(obj["answer"], width=64))
            scenes.append((title, lines, caption, duration))
    report = json.loads((ROOT / "reports/ablation.json").read_text())
    lines = [f"$ 四组消融 · {report['queries']} 题 · {report['retrieval_calls_measured']} 次检索",
             "通道                 Recall@5      NDCG@5      P50/P95 ms        上下文单位"]
    for name, row in report["modes"].items():
        lines.append(f"{name:<10}          {row['recall']:.3f}              {row['ndcg']:.3f}              "
                     f"{row['p50_ms']:.2f}/{row['p95_ms']:.2f}                 {row['mean_context_token_units']:.1f}")
    lines.extend(["", "计费输入/输出 Token = 0 / 0 · 模型 API 费用 = US$ 0",
                  f"流程状态回归：{report['policy']['passed']} / {report['policy']['total']}（不等于 SQL 正确率）",
                  "本机运行：MemoryStore + local graph · 部署验收：PG / Redis / LangGraph"])
    scenes.append(("消融结果与可复现验收", lines,
                   "同一题集和 ACL 做对照；上下文计数不是模型 Token。完整逐题结果和部署步骤见 README。", 25))
    total = sum(row[-1] for row in scenes)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe",
               "-framerate", "4", "-vcodec", "mjpeg", "-i", "pipe:0", "-vf", "fps=24",
               "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    import io
    elapsed = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for n, (title, rows, caption, duration) in enumerate(scenes, 1):
            for frame in range(duration * 4):
                visible = min(len(rows), max(1, 2 * frame,))
                image = draw_frame(title, rows, caption, n, elapsed + frame / 4, total, visible)
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=89)
                process.stdin.write(out.getvalue())
            elapsed += duration
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
