"""Web backend: upload a PDF or image, then ask cited questions about it.

Run:  .\\venv\\Scripts\\python.exe app.py     then open http://127.0.0.1:8000

Processing happens in two phases. "reading" extracts and indexes text and tables locally
(seconds). "figures" then describes figures with the vision model in the background, adding
each one to the index as it finishes; questions are allowed during this phase.
"""
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import APIError, AuthenticationError, RateLimitError
from pydantic import BaseModel, Field

from config import DATA_DIR, FIGURE_DIR, IMAGE_TYPES, PDF_TYPES, STATE_FILE, STATIC_DIR
from ingest import iter_described, read_document
from llm import generate_answer
from retriever import build_vector_store, clear_collection, get_model, retrieve_relevant_chunks

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app):
    # Load the embedding model while the server starts instead of during the first upload.
    threading.Thread(target=get_model, daemon=True).start()
    yield


app = FastAPI(title="Document Intelligence", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/figures", StaticFiles(directory=FIGURE_DIR), name="figures")

_job = {}                    # the single in-flight or most recent processing job
_job_lock = threading.Lock()


def load_state():
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(state):
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(STATE_FILE)


def job_running():
    return _job.get("status") == "running"


def _friendly(error):
    if isinstance(error, AuthenticationError):
        return "The GROQ_API_KEY in .env was rejected. Check the key and restart the server."
    if isinstance(error, RateLimitError):
        return "Groq's rate limit was reached. Wait a minute and try again."
    if isinstance(error, APIError):
        return f"The Groq API returned an error: {getattr(error, 'message', error)}"
    return str(error) or error.__class__.__name__


def _process(path, job):
    def progress(stage, done, total):
        job.update(stage=stage, done=done, total=total)
    try:
        # Phase 1: local extraction and indexing of text and tables.
        chunks, pending = read_document(path, progress)
        if not chunks and not pending:
            raise ValueError("No readable text, tables or images were found in this file.")
        job.update(stage="Building search index", done=0, total=0)
        # Replace the old index only after reading succeeds, so a failure keeps it.
        clear_collection()
        if chunks:
            build_vector_store(chunks)
        counts = {"text": 0, "table": 0, "image": 0}
        for chunk in chunks:
            counts[chunk["type"]] += 1
        figures = {item["image_path"]: {"page": item["page"], "url": f"/figures/{item['image_path']}",
                                        "caption": item["caption"], "status": "pending"}
                   for item in pending if item["image_path"]}
        state = {
            "name": path.name,
            "kind": "pdf" if path.suffix.lower() in PDF_TYPES else "image",
            "pages": len({c["page"] for c in chunks} | {i["page"] for i in pending}),
            "chunks": len(chunks),
            "counts": counts,
            "figures": list(figures.values()),
            "pending": len(pending),
            "processed_at": time.strftime("%Y-%m-%d %H:%M"),
        }
        save_state(state)
        if not pending:
            job.update(status="done", phase="done", stage="Ready")
            return

        # Phase 2: vision descriptions in the background; each result is indexed at once.
        job.update(phase="figures", stage="Analysing figures", done=0, total=len(pending))
        failures = []
        for done, (item, new_chunks, error) in enumerate(iter_described(pending), 1):
            figure = figures.get(item["image_path"])
            if error:
                failures.append(error)
                if figure:
                    figure["status"] = "failed"
            else:
                if new_chunks:
                    build_vector_store(new_chunks)
                for chunk in new_chunks:
                    counts[chunk["type"]] += 1
                state["chunks"] += len(new_chunks)
                if figure:
                    figure["status"] = "ready"
            state["pending"] = len(pending) - done
            save_state(state)
            job.update(done=done)
        if failures:
            job["warning"] = (f"{len(failures)} of {len(pending)} figures couldn't be analysed "
                              f"({_friendly(failures[0])}). Upload the file again to retry them.")
        job.update(status="done", phase="done", stage="Ready")
    except Exception as error:  # surfaced to the UI as the job's error message
        job.update(status="error", error=_friendly(error))


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    return {"document": load_state(), "job": dict(_job) or None}


@app.post("/api/documents")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in PDF_TYPES | IMAGE_TYPES:
        raise HTTPException(400, "Upload a PDF, PNG, JPG or WEBP file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Files must be 50 MB or smaller.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    with _job_lock:
        if job_running():
            raise HTTPException(409, "Please wait until the current document finishes processing.")
        safe_name = re.sub(r"[^\w.\- ()]+", "_", name).strip() or f"upload{suffix}"
        path = DATA_DIR / safe_name
        path.write_bytes(data)
        _job.clear()
        _job.update(id=uuid.uuid4().hex, name=safe_name, status="running", phase="reading",
                    stage="Starting", done=0, total=0, error=None, warning=None)
        threading.Thread(target=_process, args=(path, _job), daemon=True).start()
        return dict(_job)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.post("/api/ask")
def ask(body: Question):
    state = load_state()
    if job_running() and _job.get("phase") == "reading":
        raise HTTPException(409, "Please wait a moment until the document has been read.")
    if not state:
        raise HTTPException(400, "Upload and process a document first.")
    if not state.get("chunks"):
        raise HTTPException(409, "The image is still being analysed. Please wait a moment.")
    question = body.question.strip()
    try:
        chunks = retrieve_relevant_chunks(question, top_k=8)
        answer = generate_answer(question, chunks)
    except RateLimitError as error:
        raise HTTPException(429, _friendly(error))
    except Exception as error:
        raise HTTPException(502, _friendly(error))
    sources = []
    for n, chunk in enumerate(chunks, 1):
        meta = chunk["meta"]
        image = meta.get("image_path") or ""
        sources.append({"n": n, "page": meta["page"], "type": meta.get("type", "text"),
                        "text": chunk["text"], "score": chunk["score"],
                        "image_url": f"/figures/{image}" if image else None})
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
