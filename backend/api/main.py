"""api/main.py — FastAPI app."""
import structlog
import openai
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from api.deps import get_embedder, require_api_key
from api.routes import ask, eval as eval_routes, ingest
from core import llm, registry, tokens
from core.config import get_settings

log = structlog.get_logger()
s = get_settings()
registry.recover()
app = FastAPI(title="DocSense API", version="1.0.0", description="PDF RAG: cited Q&A, extraction, comparison, claim verification, evaluation")
app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.include_router(ingest.router, prefix="/api/ingest", tags=["ingest"])
app.include_router(ask.router, prefix="/api", tags=["ask"])
app.include_router(eval_routes.router, prefix="/api/eval", tags=["eval"])


@app.exception_handler(openai.OpenAIError)
def openai_failed(_: Request, e: openai.OpenAIError):
    log.warning("openai_failed", error=str(e)[:300])
    return JSONResponse({"detail": llm.explain_error(e)}, status_code=502)


@app.exception_handler(llm.LLMError)
def llm_failed(_: Request, e: llm.LLMError):
    return JSONResponse({"detail": str(e)}, status_code=502)


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(s.openai_api_key.strip()), "tokenizer": tokens.backend(),
            "embedding_backend": s.embedding_backend}


@app.get("/api/stats", dependencies=[Depends(require_api_key)])
def stats():
    reg = registry.load()
    return {"documents": len(reg), "ready": sum(v.get("status") == "ready" for v in reg.values()),
            "chunks": get_embedder().count(), "llm_usage": llm.usage()}
