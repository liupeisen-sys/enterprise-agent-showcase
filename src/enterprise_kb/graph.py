"""Bounded knowledge workflow. The default runner is a compiled LangGraph StateGraph."""

from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Any, Callable, Literal, Protocol, TypedDict

from .llm import Composer, snippets
from .policy import MODES, Decision, TEMPLATES, decide, template_sql, validate_preview


class SearchStore(Protocol):
    def search(
        self, question: str, *, mode: str, limit: int, tenant: str, role: str
    ) -> list[dict[str, Any]]: ...


def serialize_context(hits: list[dict[str, Any]]) -> str:
    """Budgeted context with the same ordering and citation IDs as the answer."""
    return "\n\n".join(
        f"[{hit['id']}] {hit['title']}\n{hit['text']}" for hit in hits[:5]
    )[:8000]


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except (ImportError, OSError, ValueError):
        return None


def context_units(text: str) -> tuple[int, str]:
    encoding = _encoding()
    if encoding is not None:
        return len(encoding.encode_ordinary(text)), "tiktoken:cl100k_base"
    return len(re.findall(r"[\u3400-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", text)), "unicode_lexical_units"


def count_tokens(text: str) -> int:
    """Measured context units; check context_units(...)[1] for the tokenizer name."""
    return context_units(text)[0]


class State(TypedDict, total=False):
    question: str
    mode: str
    tenant: str
    role: str
    decision: Decision
    status: str
    answer: str
    sources: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    context_text: str
    search_attempts: int
    sql: str
    bind_parameters: dict[str, str | None]
    requires_human_approval: bool
    validation: str
    allow_llm: bool
    generation_usage: dict[str, Any]
    citations: list[dict[str, str]]


Node = Callable[[State], dict[str, Any]]
Route = Callable[[State], str]


def _trace(state: State, name: str, **metadata: Any) -> dict[str, list[dict[str, Any]]]:
    return {"trace": [*state.get("trace", []), {"node": name, **metadata}]}


class Workflow:
    def __init__(self, store: SearchStore, runtime: str, composer: Composer | None = None) -> None:
        if runtime not in {"langgraph", "local"}:
            raise ValueError("KB_GRAPH_RUNTIME must be langgraph or local")
        self.store = store
        self.runtime = runtime
        self.composer = composer
        self.nodes: dict[str, Node] = {
            "authorize": self.authorize,
            "retrieve": self.retrieve,
            "check_evidence": self.check_evidence,
            "compose_answer": self.answer,
            "draft": self.draft,
            "audit": self.audit,
            "finish": self.finish,
        }
        self.edges: dict[str, str] = {
            "retrieve": "check_evidence",
            "compose_answer": "finish",
            "draft": "audit",
            "audit": "finish",
        }
        self.conditions: dict[str, tuple[Route, list[str]]] = {
            "authorize": (self.after_authorize, ["retrieve", "finish"]),
            "check_evidence": (
                self.after_check, ["retrieve", "compose_answer", "draft", "finish"],
            ),
        }
        self.compiled = self.compile() if runtime == "langgraph" else None

    def compile(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as error:
            raise RuntimeError(
                "LangGraph is required by default; KB_GRAPH_RUNTIME=local is for synthetic offline demonstration only"
            ) from error

        builder = StateGraph(State)
        for name, node in self.nodes.items():
            builder.add_node(name, node)
        builder.add_edge(START, "authorize")
        for start, end in self.edges.items():
            builder.add_edge(start, end)
        for start, (route, targets) in self.conditions.items():
            builder.add_conditional_edges(start, route, {target: target for target in targets})
        builder.add_edge("finish", END)
        return builder.compile()

    def authorize(self, state: State) -> dict[str, Any]:
        decision = decide(state["question"], state["role"])
        return {
            "decision": decision,
            **_trace(state, "authorize", decision=decision.route),
            **(
                {"status": decision.route, "answer": decision.message}
                if decision.route not in {"lookup", "sql_preview"}
                else {}
            ),
        }

    @staticmethod
    def after_authorize(state: State) -> Literal["retrieve", "finish"]:
        return "finish" if state.get("status") else "retrieve"

    def retrieve(self, state: State) -> dict[str, Any]:
        question = state["question"]
        iteration = state.get("search_attempts", 0) + 1
        metric = state["decision"].metric
        if iteration == 2 and metric:
            question = f"{question} {' '.join(TEMPLATES[metric].tables)}"
        started = time.perf_counter()
        hits = self.store.search(
            question,
            mode=state["mode"],
            limit=8 if iteration == 1 else 16,
            tenant=state["tenant"],
            role=state["role"],
        )
        accumulated = {hit["id"]: hit for hit in state.get("sources", [])}
        for hit in hits:
            accumulated.setdefault(hit["id"], hit)
        return {
            "sources": list(accumulated.values()),
            "search_attempts": iteration,
            **_trace(
                state, "retrieve", attempt=iteration, hits=len(hits),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            ),
        }

    def check_evidence(self, state: State) -> dict[str, Any]:
        sources = state.get("sources", [])
        metric = state["decision"].metric
        supported: set[str] = set()
        required = set(TEMPLATES[metric].tables) if metric else set()
        for hit in sources:
            if hit.get("kind") in {"join", "schema"}:
                supported.update(hit.get("tables", []))
        missing = sorted(required - supported)
        sufficient = bool(sources) and not missing
        return {
            **_trace(
                state, "check_evidence", sufficient=sufficient, missing_tables=missing
            ),
            **(
                {"status": "no_evidence", "answer": "未检索到足以支持请求的授权证据，不能给出答案或 SQL 草稿。"}
                if not sufficient and (not metric or state["search_attempts"] >= 2)
                else {}
            ),
        }

    @staticmethod
    def after_check(state: State) -> Literal["retrieve", "compose_answer", "draft", "finish"]:
        if state.get("status"):
            return "finish"
        if not state["trace"][-1]["sufficient"]:
            return "retrieve"
        return "draft" if state["decision"].metric else "compose_answer"

    def answer(self, state: State) -> dict[str, Any]:
        if self.composer and state.get("allow_llm"):
            excerpts = snippets(state["sources"])
            if excerpts:
                started = time.perf_counter()
                generated = self.composer.summarize(state["question"], excerpts)
                usage = {
                    "llm_status": generated.status, "provider_model": generated.model,
                    "input_tokens": generated.input_tokens, "output_tokens": generated.output_tokens,
                    "provider_calls": 1, "cost_usd": None,
                    "generation_ms": round((time.perf_counter() - started) * 1000, 3),
                }
                if generated.status == "generated":
                    citations = list(generated.citations)
                    return {
                        "status": "answered",
                        "answer": "基于授权目录证据的模型摘要（不是经营查询结果）：\n\n" + generated.answer
                                  + "\n\n" + "\n".join(f"[{c['source_id']}] {c['quote']}" for c in citations),
                        "citations": citations,
                        "generation_usage": {**usage, "generation_backend": "openai_responses"},
                        **_trace(state, "answer", citations=[c["source_id"] for c in citations],
                                 generation="generated", generation_ms=usage["generation_ms"]),
                    }
                return self._extractive_answer(state, usage)
        return self._extractive_answer(state)

    @staticmethod
    def _extractive_answer(state: State, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        hits = state["sources"][:3]
        answer = "来自当前知识目录的相关证据（不代表经营查询结果）：\n\n" + "\n\n".join(
            f"[{hit['id']}] {hit['title']}：{hit['text']}" for hit in hits
        )
        trace_metadata = {} if usage is None else {
            "generation": usage["llm_status"], "generation_ms": usage["generation_ms"],
        }
        return {
            "status": "answered", "answer": answer,
            "generation_usage": usage or {},
            **_trace(state, "answer", citations=[hit["id"] for hit in hits], **trace_metadata),
        }

    @staticmethod
    def draft(state: State) -> dict[str, Any]:
        decision = state["decision"]
        assert decision.metric is not None
        pending = set(TEMPLATES[decision.metric].tables)
        chosen: list[dict[str, Any]] = []
        for hit in state["sources"]:
            if hit.get("kind") not in {"join", "schema"}:
                continue
            overlap = pending.intersection(hit.get("tables", []))
            if overlap:
                chosen.append(hit)
                pending.difference_update(overlap)
                if not pending:
                    break
        cited = {hit["id"] for hit in chosen}
        evidence = [*chosen, *(hit for hit in state["sources"] if hit["id"] not in cited)][:5]
        return {
            "sql": template_sql(decision.metric),
            "bind_parameters": {"tenant_id": state["tenant"], **(decision.parameters or {})},
            "sources": evidence,
            **_trace(state, "draft", template=decision.metric),
        }

    def audit(self, state: State) -> dict[str, Any]:
        decision = state["decision"]
        assert decision.metric is not None
        try:
            result = validate_preview(
                decision.metric, state["sql"], allow_template_only=self.runtime == "local",
            )
        except (ValueError, RuntimeError):
            return {
                "status": "refused", "answer": "模板校验不可用或未通过，已停止输出 SQL。",
                "sql": "", "bind_parameters": {}, "validation": "blocked",
                **_trace(state, "audit", checked=False),
            }
        placeholders = set(re.findall(r"(?<!:):([a-z_]+)", state["sql"]))
        if placeholders != state["bind_parameters"].keys():
            return {
                "status": "refused", "answer": "参数与模板不一致，已停止输出 SQL。",
                "sql": "", "bind_parameters": {}, "validation": "blocked",
                **_trace(state, "audit", checked=False),
            }
        unbound = sorted(key for key, value in state["bind_parameters"].items() if value is None)
        message = (
            "这是基于批准模板的 PostgreSQL 聚合草稿，系统不会连接业务库或执行。"
            "仍需人工核对统计口径和填写参数。"
        )
        if result == "template_only":
            message += "当前离线演示仅验证固定模板，未运行 SQL AST 审计。"
        if "demo_region" in TEMPLATES[decision.metric].tables:
            message += "地区使用当前服务区，不代表历史归属。"
        if unbound:
            message += f" 待填参数：{', '.join(unbound)}。"
        return {
            "status": "sql_preview", "answer": message, "validation": result,
            "requires_human_approval": True,
            **_trace(state, "audit", checked=True, type=result, pending_parameters=unbound),
        }

    @staticmethod
    def finish(state: State) -> dict[str, Any]:
        return {
            "context_text": serialize_context(state.get("sources", [])),
            **_trace(state, "finish", outcome=state["status"]),
        }

    def run(
        self, question: str, *, mode: str = "rrf", tenant: str = "demo",
        role: str = "analyst", session_id: str | None = None, allow_llm: bool = False,
    ) -> dict[str, Any]:
        del session_id  # Sessions are not used for authorization or stored as graph memory.
        if mode not in MODES:
            raise ValueError("unknown retrieval mode")
        if not question.strip() or len(question) > 1200 or not tenant.strip():
            raise ValueError("invalid question or tenant")
        started = time.perf_counter()
        state: State = {
            "question": question, "mode": mode, "tenant": tenant, "role": role,
            "allow_llm": allow_llm and tenant == "demo",
        }
        if self.compiled is None:
            # Explicit dependency-light runner: exact same node funcs, fixed edges and budget.
            node = "authorize"
            for _ in range(12):
                state.update(self.nodes[node](state))
                if node == "finish":
                    break
                node = self.conditions[node][0](state) if node in self.conditions else self.edges[node]
            else:
                raise RuntimeError("offline workflow step budget exceeded")
        else:
            state = self.compiled.invoke(state, config={"recursion_limit": 12})
        count, unit = context_units(state.get("context_text", ""))
        return {
            "status": state["status"], "answer": state["answer"], "runtime": self.runtime,
            "role": role, "tenant": tenant, "mode": mode,
            "trace": state.get("trace", []), "sources": state.get("sources", [])[:5],
            "citations": state.get("citations", []),
            "context_text": state.get("context_text", ""),
            "usage": {
                "context_tokens": count if unit == "tiktoken:cl100k_base" else None,
                "context_units": count, "context_unit_type": unit,
                "input_tokens": 0, "output_tokens": 0, "cost_usd": 0,
                "generation_backend": "fixed_template_or_extractive",
                "llm_status": "not_called", "provider_calls": 0, "provider_model": None,
                "generation_ms": None,
                **state.get("generation_usage", {}),
            },
            "sql": state.get("sql") or None, "bind_parameters": state.get("bind_parameters", {}),
            "requires_human_approval": state.get("requires_human_approval", False),
            "validation": state.get("validation"), "execution": "disabled",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }


def build_agent(
    store: SearchStore, state: Any = None, *, runtime: str = "langgraph", composer: Composer | None = None,
) -> Workflow:
    del state  # Persistent cache is managed by the API/Store, not trusted for graph authorization.
    return Workflow(store, runtime, composer)
