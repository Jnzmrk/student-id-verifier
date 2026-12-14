"""REST API for the mobile app (or your backend).
Run: uvicorn api:app --host 0.0.0.0 --port 8000
Uploads are read into memory only; nothing is written to disk or logged."""
import io
import os
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image

import config
import store
from classifier import classify
from ocr import _get_engine
from verifier import verify

API_KEY = os.getenv("API_KEY")              # shared secret between your backend and this service
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "12")) * 1024 * 1024
_lock = threading.Lock()                    # OCR models aren't guaranteed thread-safe


@asynccontextmanager
async def lifespan(app):
    # Load OCR and CLIP once at startup so the first request isn't slow.
    if store.enabled():
        store.purge_old()
    else:
        print("[store] ID_HASH_PEPPER is not set: verified students will NOT be saved.")
    _get_engine()
    classify(Image.new("RGB", (64, 64)), "")
    yield


app = FastAPI(title="Student ID verification", lifespan=lifespan,
              docs_url="/docs" if os.getenv("ENABLE_DOCS") == "1" else None, redoc_url=None)


async def _read(upload):
    if upload is None:
        return None
    data = await upload.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Each image must be under {MAX_BYTES // (1024 * 1024)} MB.")
    return io.BytesIO(data) if data else None


def _verify_locked(front, back):
    ctx = {}
    with _lock:
        result = verify(front, back, ctx)
    return result, ctx


def _check_key(x_api_key):
    if API_KEY and not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(401, "Invalid API key.")


@app.post("/v1/verify")
async def verify_id(front: UploadFile | None = File(None), back: UploadFile | None = File(None),
                    account_id: str | None = Form(None), x_api_key: str | None = Header(None)):
    """Send account_id (your user's id) to save verified students and block one ID on several accounts."""
    _check_key(x_api_key)
    # A missing side still returns the normal JSON (INVALID_OR_UNREADABLE_IMAGE), status 200,
    # so the app can handle every outcome with one response shape.
    result, ctx = await run_in_threadpool(_verify_locked, await _read(front), await _read(back))
    if not (result["verified"] and account_id and store.enabled()):
        return result
    f = ctx["fields"]
    other = await run_in_threadpool(store.find_conflict, f["student_id"], f["school"], account_id)
    if other:    # the other account's id is never revealed
        return {"verified": False, "confidence_score": 90, "document_type": result["document_type"],
                "reason_classification": "DUPLICATE_ID_USE",
                "reason": "This student ID is already linked to another account.",
                "requires_manual_review": True}
    await run_in_threadpool(store.save, account_id, f, ctx.get("entry_year"))
    result["stored"] = True
    return result


@app.get("/v1/students/{account_id}")
def student_status(account_id: str, x_api_key: str | None = Header(None)):
    """Ask your backend's discount logic: is this account an eligible student right now?"""
    _check_key(x_api_key)
    return store.status(account_id)


@app.delete("/v1/students/{account_id}")
def student_delete(account_id: str, x_api_key: str | None = Header(None)):
    """Delete a stored record (account deletion or a privacy request)."""
    _check_key(x_api_key)
    return {"deleted": store.delete(account_id)}


@app.get("/health")
def health():
    return {"status": "ok", "current_academic_year": config.CURRENT_ACADEMIC_YEAR}
