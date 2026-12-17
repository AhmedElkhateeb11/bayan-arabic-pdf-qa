"""Bayan model server: holds the models (BayanQA) in one process and answers over HTTP.

The demo notebook starts it first and waits for /health to report "ready"; the Streamlit page only calls it,
so reloading the page or opening it on a second device never reloads the models.

    uvicorn bayan_server:app --app-dir app --host 127.0.0.1 --port 8000

GET  /health                 {"status": "loading" | "ready" | "error", "info": {...}, "log": [...]}
POST /ask                    {"question", "k", "retriever", "use_cache"} -> answer record (see bayan_pipeline)
GET  /page/{document}/{page} PNG of the PDF page
GET  /examples               the prepared demo questions
"""
from __future__ import annotations

import json
import os
import sys
import threading
import traceback

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import bayan_pipeline as bpl  # noqa: E402

STATE = {"status": "loading", "qa": None, "log": [], "error": None}
LOCK = threading.Lock()  # one GPU: answer one question at a time


def _log(msg: str) -> None:
    STATE["log"].append(msg)
    print(msg, flush=True)


def _load() -> None:
    try:
        mode = os.environ.get("BAYAN_MODE") or None
        STATE["qa"] = bpl.BayanQA(mode=mode, llm=os.environ.get("BAYAN_LLM") or None, log=_log)
        STATE["status"] = "ready"
    except Exception as e:  # keep the server up so the page can show the error
        STATE["status"] = "error"
        STATE["error"] = f"{type(e).__name__}: {e}"
        _log(traceback.format_exc())


app = FastAPI(title="Bayan")
threading.Thread(target=_load, daemon=True).start()


class Ask(BaseModel):
    question: str
    k: int = 5
    retriever: str = "hybrid"
    use_cache: bool = True


@app.get("/health")
def health():
    qa = STATE["qa"]
    return {"status": STATE["status"], "error": STATE["error"], "log": STATE["log"][-300:],
            "info": qa.info() if qa else None}


@app.post("/ask")
def ask(req: Ask):
    qa = STATE["qa"]
    if qa is None:
        raise HTTPException(503, f"Bayan is {STATE['status']}")
    q = req.question.strip()
    if not q:
        raise HTTPException(400, "empty question")
    if req.retriever not in bpl.RETRIEVERS or req.k not in (3, 5):
        raise HTTPException(400, "retriever must be hybrid or bm25, k 3 or 5")
    with LOCK:
        # the final model's cached answer first, so a question shows the same answer on any GPU (or none);
        # on a T4 (Qwen2.5-3B loaded) a question the final model never answered is answered by the 3B model
        models = [qa.llm] if qa.mock else [bpl.LLM_FINAL] + ([qa.llm] if qa.llm and qa.llm != bpl.LLM_FINAL else [])
        if qa.mode != "full":
            models = [bpl.LLM_FINAL, bpl.LLM_3B]
        return qa.ask(q, k=req.k, retriever=req.retriever, use_cache=req.use_cache, cache_models=models)


@app.get("/page/{document_id}/{page}")
def page(document_id: str, page: int):
    qa = STATE["qa"]
    if qa is None or document_id not in qa.pdf_file:
        raise HTTPException(404, "unknown document")
    return FileResponse(qa.render_page(document_id, page), media_type="image/png")


@app.get("/examples")
def examples():
    with open(os.path.join(HERE, "demo_questions.json"), encoding="utf-8") as f:
        return json.load(f)
