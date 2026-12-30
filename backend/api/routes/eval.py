"""api/routes/eval.py — run the benchmark; list questions."""
import json
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from api.deps import get_retriever, require_api_key
from core.config import get_settings
from core.evaluation import run_benchmark
from core.retriever import Retriever
from models.schemas import EvalRequest

log = structlog.get_logger()
router = APIRouter(dependencies=[Depends(require_api_key)])


def _load():
    p = get_settings().benchmark_dir / "questions.json"
    if not p.exists():
        raise HTTPException(404, "No benchmark yet: data/benchmarks/questions.json is missing. Restore it from the repository, or build your own with scripts/build_benchmark.py.")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/questions")
def questions():
    qs = _load()
    return {"total": len(qs), "reviewed": sum(bool(q.get("reviewed")) for q in qs),
            "human_checked": sum(bool(q.get("human_checked")) for q in qs)}


@router.post("/run")
def run(req: EvalRequest, r: Retriever = Depends(get_retriever)):
    qs = _load()
    if req.question_ids:
        qs = [q for q in qs if q["question_id"] in req.question_ids]
    report = run_benchmark(r, qs, req.top_k, req.use_judge)
    if report["summary"]["n_questions"] == 0:
        raise HTTPException(400, "No reviewed questions to run (set reviewed=true after verifying gold answers).")
    try:
        out = get_settings().benchmark_dir / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"run_{int(time.time())}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    except OSError as e:                # a read-only data folder must not throw away a run that was paid for
        log.warning("report_not_saved", error=str(e))
    return report
