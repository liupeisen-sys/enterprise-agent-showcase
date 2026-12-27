"""Record the actual local UI, with captions and a clean browser profile.

Requires Python Playwright, Chromium and ffmpeg. Start the demo on loopback first.
Set KB_DEMO_ANALYST_TOKEN to the configured synthetic analyst token before recording.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import async_playwright


async def record(url: str, target: Path, scale: float):
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("record only against a loopback demo")
    token = os.getenv("KB_DEMO_ANALYST_TOKEN")
    if not token:
        raise ValueError("set KB_DEMO_ANALYST_TOKEN before recording")
    encoder = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-f", "image2pipe",
         "-framerate", "8", "-vcodec", "mjpeg", "-i", "pipe:0", "-vf", "fps=24",
         "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE,
    )
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"),
                                              args=["--no-sandbox"])
            page = await browser.new_page(viewport={"width": 1440, "height": 1024},
                                          device_scale_factor=1, locale="zh-CN")
            await page.goto(url, wait_until="networkidle")
            await page.locator("#examples[data-ready=yes]").wait_for()
            await page.evaluate("""() => {
                const n=document.createElement('div');n.id='film';
                n.style.cssText='position:fixed;z-index:500;left:32px;right:32px;bottom:20px;padding:13px 20px;background:#13243cf5;color:#fff;border-left:5px solid #67d0b1;font:600 21px system-ui;border-radius:8px;box-shadow:0 4px 20px #0003;pointer-events:none';
                document.body.append(n);
                const cursor=document.createElement('div');cursor.id='film-cursor';
                cursor.style.cssText='position:fixed;z-index:501;width:18px;height:18px;border-radius:50%;border:3px solid #0a775e;background:#94e5c7aa;pointer-events:none;transform:translate(-50%,-50%);display:none';
                document.body.append(cursor);
                document.addEventListener('mousemove', e=>{cursor.style.left=e.clientX+'px';cursor.style.top=e.clientY+'px';cursor.style.display='block'});
            }""")

            async def caption(value):
                await page.locator("#film").evaluate("(n,v)=>n.textContent=v", value)

            async def hold(seconds):
                assert encoder.stdin
                beginning = time.monotonic()
                for i in range(max(1, round(seconds * 8 * scale))):
                    encoder.stdin.write(await page.screenshot(type="jpeg", quality=83))
                    await asyncio.sleep(max(0, beginning + (i + 1) / 8 - time.monotonic()))

            async def click(selector):
                loc = page.locator(selector)
                await loc.scroll_into_view_if_needed()
                box = await loc.bounding_box()
                assert box
                await page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                await loc.click()

            async def run(index, expected, text, duration):
                await page.evaluate("scrollTo(0,0)")
                await click(f"#example-{index}")
                await page.locator("#access").evaluate("(n)=>n.open=true")
                await page.locator("#token").fill(token)
                await click("button[type=submit]")
                await page.wait_for_function("(s)=>document.querySelector('#status').textContent.includes(s)", arg=expected)
                await page.locator("#token").clear()
                await page.locator("#access").evaluate("(n)=>n.open=false")
                await caption(text)
                await hold(duration)

            await caption("01 / 05　企业数据知识 Agent｜真实本地页面录制，演示只使用合成数据")
            await hold(10)
            await run(0, "SQL 草稿", "02 / 05　账单、付款、订户、地区：先检索数据口径，再生成多表 SQL 草稿。", 14)
            await page.evaluate("scrollTo(0,490)")
            await caption("SQL 不执行。付款先在发票粒度汇总，LEFT JOIN 保留未回款账单；截止日仍需人工确认。")
            await hold(17)
            await run(1, "需要补充", "03 / 05　同一个 ARPU 有不同分母。口径不明确时，Agent 返回问题，不替用户猜。", 19)
            await run(2, "已拒绝", "04 / 05　跨租户数据请求被策略节点拒绝，轨迹中没有检索和生成。", 19)
            await page.evaluate("scrollTo(0,0)")
            await click("#bench-tab")
            await page.locator("#rows tr").first.wait_for()
            await caption("05 / 05　BM25、符号、LSA 向量、RRF 在同一语料和题集上实测；分开看质量、时延和成本。")
            await hold(22)
            await caption("页面展示的是历史检索报告，不是当前请求时延。完整验收命令见 README。")
            await hold(19)
            await browser.close()
    finally:
        if encoder.stdin:
            encoder.stdin.close()
        if encoder.wait(timeout=20) != 0:
            raise RuntimeError("ffmpeg encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--time-scale", type=float, default=1)
    args = p.parse_args()
    asyncio.run(record(args.url, args.output, args.time_scale))
