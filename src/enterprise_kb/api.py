"""HTTP surface for synthetic local demos or deployment behind an identity gateway."""

from __future__ import annotations

import hmac
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .graph import build_agent
from .llm import composer_from_env
from .store import RedisState, build_store


@dataclass(frozen=True)
class Identity:
    tenant: str
    role: str
    authenticated: bool = False


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=2, max_length=1200)
    mode: Literal["bm25", "symbol", "vector", "rrf"] = "rrf"


class SearchRequest(AgentRequest):
    limit: int = Field(default=5, ge=1, le=20)


def _demo_enabled() -> bool:
    return os.getenv("KB_LOCAL_DEMO") == "1"


def _match(token: str, environment_key: str) -> bool:
    expected = os.getenv(environment_key, "")
    return bool(expected) and hmac.compare_digest(token.encode(), expected.encode())


def identity(authorization: Annotated[str | None, Header()] = None) -> Identity:
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "Invalid authorization")
        if _match(token, "KB_DEMO_ANALYST_TOKEN"):
            return Identity("demo", "analyst", authenticated=True)
        if _match(token, "KB_DEMO_VIEWER_TOKEN"):
            return Identity("demo", "viewer", authenticated=True)
        raise HTTPException(401, "Invalid authorization")
    if _demo_enabled():
        return Identity("demo", "viewer")
    raise HTTPException(401, "Bearer authorization required", headers={"WWW-Authenticate": "Bearer"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = os.getenv("KB_GRAPH_RUNTIME", "langgraph")
    if runtime == "local" and not _demo_enabled():
        raise RuntimeError("the local workflow runner may only be used in explicit synthetic demo mode")
    if os.getenv("KB_DEMO_ANALYST_TOKEN") and (
        os.getenv("KB_DEMO_ANALYST_TOKEN") == os.getenv("KB_DEMO_VIEWER_TOKEN")
    ):
        raise RuntimeError("role credentials must be different")
    if not _demo_enabled() and (
        not os.getenv("KB_DATABASE_URL")
        or not os.getenv("KB_REDIS_URL")
        or any(len(os.getenv(key, "")) < 32 for key in ("KB_DEMO_ANALYST_TOKEN", "KB_DEMO_VIEWER_TOKEN"))
    ):
        raise RuntimeError("non-demo mode requires PostgreSQL, Redis and distinct 32+ character credentials")
    composer = composer_from_env(synthetic_demo=_demo_enabled())
    store = build_store()
    redis = RedisState.from_env()
    app.state.store = store
    app.state.redis = redis
    app.state.agent = build_agent(store, runtime=runtime, composer=composer)
    try:
        yield
    finally:
        if hasattr(store, "close"):
            store.close()
        if redis is not None and hasattr(redis, "close"):
            redis.close()


app = FastAPI(title="Enterprise Data Agent", version="3.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    store, redis = request.app.state.store, request.app.state.redis
    try:
        if not store.ping() or (redis is not None and not redis.ping()):
            raise RuntimeError("readiness probe failed")
    except Exception:
        raise HTTPException(503, "storage not ready") from None
    return {
        "status": "ready", "backend": store.backend,
        "state": "redis" if redis is not None else "disabled",
        "runtime": request.app.state.agent.runtime, "synthetic_demo": _demo_enabled(),
        "llm_enabled": request.app.state.agent.composer is not None,
    }


@app.post("/v1/search")
def search(data: SearchRequest, request: Request, auth: Annotated[Identity, Depends(identity)]):
    hits = request.app.state.store.search(
        data.question, mode=data.mode, limit=data.limit, tenant=auth.tenant, role=auth.role,
    )
    return {"results": hits, "mode": data.mode}


@app.post("/v1/agent")
def run_agent(data: AgentRequest, request: Request, auth: Annotated[Identity, Depends(identity)]):
    result = request.app.state.agent.run(
        data.question, mode=data.mode, tenant=auth.tenant, role=auth.role, allow_llm=auth.authenticated,
    )
    result.pop("context_text", None)
    request_id = uuid.uuid4().hex
    redis = request.app.state.redis
    trace_state = "disabled"
    if redis is not None:
        # Opaque, short-lived metadata only: no query, context, tokens or SQL text.
        try:
            redis.set(
                "runs", f"{auth.tenant}.{auth.role}.{request_id}",
                {
                    "status": result["status"], "mode": data.mode,
                    "nodes": [item["node"] for item in result["trace"]],
                    "elapsed_ms": result["elapsed_ms"],
                },
                ttl=900,
            )
            trace_state = "redis"
        except Exception:
            trace_state = "unavailable"
    return {**result, "request_id": request_id, "trace_state": trace_state}


@app.get("/v1/runs/{request_id}")
def run_summary(request_id: uuid.UUID, request: Request, auth: Annotated[Identity, Depends(identity)]):
    redis = request.app.state.redis
    if redis is None:
        raise HTTPException(404, "Run summary unavailable")
    try:
        item = redis.get("runs", f"{auth.tenant}.{auth.role}.{request_id.hex}")
    except Exception:
        raise HTTPException(503, "Run summary unavailable") from None
    if item is None:
        raise HTTPException(404, "Run summary unavailable")
    return item


try:
    from .demo_ui import mount_demo
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.demo_ui":
        raise
else:
    if _demo_enabled():
        mount_demo(app)
