"""api/routes/ingest.py — upload PDFs (async job), list/delete documents."""
import os
import re
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api import jobs
from api.deps import get_embedder, get_retriever, require_api_key
from core import registry
from core.config import get_settings
from core.ingestion import ingest_pdf

router = APIRouter(dependencies=[Depends(require_api_key)])


def _safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name).name)
    return n if n.lower().endswith(".pdf") else n + ".pdf"


def _run(job_id: str, paths: List[Path]):
    emb, ret = get_embedder(), get_retriever()
    for p in paths:
        jobs.update(job_id, p.name, status="processing")
        r = ingest_pdf(p, emb)
        ret.invalidate()                       # searchable as soon as it is reported ready
        jobs.update(job_id, p.name, **{k: v for k, v in r.items() if k != "doc_name"})


async def _save_upload(f: UploadFile, dest: Path, max_bytes: int) -> Optional[str]:
    """Stream an upload to disk. Returns an error string, or None on success.

    Windows locks open files, so every handle is CLOSED before we read, rename or delete anything.
    We write to a .part file and atomically replace the target, so a half-written or invalid file
    never overwrites a good one.
    """
    tmp = dest.with_name(f".{dest.name}.part")
    size, too_big = 0, False
    with tmp.open("wb") as out:
        while chunk := await f.read(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                too_big = True
                break
            out.write(chunk)
    # handle is closed here
    if too_big:
        tmp.unlink(missing_ok=True)
        return f"larger than {max_bytes // (1024 * 1024)} MB"
    with tmp.open("rb") as r:
        head = r.read(5)
    if head != b"%PDF-":
        tmp.unlink(missing_ok=True)
        return "not a valid PDF"
    try:
        os.replace(tmp, dest)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        return "file with this name is currently being processed; retry in a moment"
    return None


@router.post("/upload", status_code=202)
async def upload(background: BackgroundTasks, files: List[UploadFile] = File(...)):
    s = get_settings()
    s.raw_dir.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], []
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            rejected.append({"file": f.filename, "reason": "only .pdf accepted"})
            continue
        dest = s.raw_dir / _safe_name(f.filename)
        err = await _save_upload(f, dest, s.max_upload_mb * 1024 * 1024)
        if err:
            rejected.append({"file": f.filename, "reason": err})
        else:
            saved.append(dest)
    if not saved:
        raise HTTPException(400, {"message": "No valid PDFs", "rejected": rejected})
    jid = jobs.create([p.name for p in saved])
    background.add_task(_run, jid, saved)
    return {"job_id": jid, "accepted": [p.name for p in saved], "rejected": rejected}


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


@router.get("/documents")
def list_documents():
    now = get_settings().embedding_id
    out = []
    for name, v in sorted(registry.load().items()):
        if v.get("status") == "ready" and v.get("embedding", now) != now:
            v = {**v, "status": "error", "error": f"Indexed with {v['embedding']}, but the app now uses {now}. Run scripts/ingest_all.py to index it again."}
        out.append({"doc_name": name, **v})
    return out


def _known(doc_name: str) -> str:
    """Only names in the registry are accepted, so a crafted name can never reach another file on disk."""
    if registry.get(doc_name) is None or Path(doc_name).name != doc_name:
        raise HTTPException(404, "No such document")
    return doc_name


@router.get("/documents/{doc_name}/file")
def document_file(doc_name: str):
    """The original PDF, so a citation can be checked on the real page."""
    p = get_settings().raw_dir / _known(doc_name)
    if not p.is_file():
        raise HTTPException(404, "The original file is no longer on disk")
    return FileResponse(p, media_type="application/pdf", filename=doc_name, content_disposition_type="inline")


@router.delete("/documents/{doc_name}")
def delete_document(doc_name: str):
    """Remove the document everywhere: index, extracted text and the uploaded PDF itself."""
    _known(doc_name)
    s = get_settings()
    n = get_embedder().delete_document(doc_name)
    registry.remove(doc_name)
    get_retriever().invalidate()
    (s.raw_dir / doc_name).unlink(missing_ok=True)
    (s.processed_dir / f"{Path(doc_name).stem}.chunks.json").unlink(missing_ok=True)
    return {"doc_name": doc_name, "chunks_deleted": n}
