"""Require one real, cited model reply via the synthetic stack; log only counters."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> None:
    token = os.environ["KB_DEMO_VIEWER_TOKEN"]
    request = Request(
        "http://127.0.0.1:8000/v1/agent",
        data=json.dumps(
            {"question": "demo_invoice 的 billing_month 字段是什么格式？", "mode": "rrf"}
        ).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=25) as response:
            result = json.load(response)
    except (HTTPError, URLError, OSError, ValueError):
        raise SystemExit("LLM smoke failed: API unavailable") from None
    usage = result["usage"]
    if (
        result["status"] != "answered" or usage["generation_backend"] != "openai_responses"
        or usage["provider_calls"] != 1 or not result["citations"] or result["sql"] is not None
        or any(type(usage[key]) is not int or usage[key] < 1 for key in ("input_tokens", "output_tokens"))
    ):
        raise SystemExit(f"LLM smoke failed: {usage['llm_status']}")
    print(json.dumps({
        "result": "passed", "model": usage["provider_model"],
        "citations": len(result["citations"]), "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"], "generation_ms": usage["generation_ms"],
        "end_to_end_ms": result["elapsed_ms"], "cost_usd": usage["cost_usd"],
    }))


if __name__ == "__main__":
    main()
