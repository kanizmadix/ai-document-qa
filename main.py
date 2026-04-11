"""
FastAPI backend for Document Q&A (RAG) system — enterprise edition.

Keeps the original /upload, /ask, /session/{id}, /health endpoints alive
and adds: multi-format upload, multi-doc sessions, citations, summaries,
outlines, key-terms, comparisons, chat history, exports, and metrics.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Optional

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from chunking import build_chunk_metas, semantic_chunks
from citations import build_citations
from comparator import compare_documents
from config import settings
from embeddings import embed_query, embed_texts
from exceptions import (
    AppError,
    DocumentNotFound,
    DocumentTooLarge,
    SessionNotFound,
    UnsupportedFormat,
    register_exception_handlers,
)
from exporter import export
from key_terms import extract_key_terms
from llm import get_client
from loaders import load_document
from logger import configure_logging, get_logger
from memory import (
    append_turn,
    clear_history,
    get_recent_turns,
    render_for_prompt,
)
from models import (
    AskWithCitations,
    ComparisonResult,
    KeyTermsResult,
    MultiDocSession,
    OutlineResult,
    SummaryResult,
)
from multi_doc import ask_across_docs
from outliner import generate_outline
from rag import retrieve  # legacy retrieval helper
from rate_limiter import RateLimitMiddleware
import storage
from summarizer import summarize
from vectorstore import VectorStore

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

configure_logging()
log = get_logger("documentqa")

app = FastAPI(title="Document Q&A RAG System", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in (settings.CORS_ORIGINS or "*").split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware)
register_exception_handlers(app)


@app.middleware("http")
async def request_logger(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration_ms = int((time.time() - start) * 1000)
    log.info(
        "http_request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


# In-memory caches:
#   sessions[sid] = legacy single-doc session: {"store": VectorStore, "filename": str}
#   doc_stores[doc_id] = VectorStore for any persisted document (multi-doc)
sessions: dict[str, dict] = {}
doc_stores: dict[str, VectorStore] = {}

client = get_client()

LEGACY_SYSTEM_PROMPT = (
    "Answer only based on the provided context. "
    "If the answer is not in the context, say "
    "'I don't have enough information in the document to answer this.'"
)

CITED_SYSTEM_PROMPT = (
    "Answer strictly from the provided context. Reference sources using "
    "their numeric tag like [1], [2]. If the answer is not in the context, "
    "say 'I don't have enough information in the document to answer this.'"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _index_dir(doc_id: str) -> str:
    return os.path.join(settings.INDEX_DIR, doc_id)


def _persist_store(doc_id: str, store: VectorStore) -> None:
    store.persist(_index_dir(doc_id))
    doc_stores[doc_id] = store


def _load_store(doc_id: str) -> VectorStore:
    if doc_id in doc_stores:
        return doc_stores[doc_id]
    path = _index_dir(doc_id)
    if not os.path.isdir(path):
        raise DocumentNotFound()
    store = VectorStore.load(path)
    doc_stores[doc_id] = store
    return store


def _ingest_bytes(
    filename: str, data: bytes, doc_id: Optional[str] = None
) -> tuple[str, VectorStore, int]:
    """Common ingestion path: load, chunk, embed, persist, register."""
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise DocumentTooLarge()
    blocks = load_document(filename, data)
    if not blocks:
        raise HTTPException(status_code=422, detail="Could not extract text from file.")
    new_doc_id = doc_id or str(uuid.uuid4())
    labeled = semantic_chunks(blocks)
    metas = build_chunk_metas(labeled, doc_id=new_doc_id)
    if not metas:
        raise HTTPException(status_code=422, detail="No chunks produced.")
    embeddings = embed_texts([m.text for m in metas])
    store = VectorStore(embedding_dim=embeddings.shape[1])
    store.add_with_metadata(embeddings, metas)
    _persist_store(new_doc_id, store)
    storage.register_document(
        filename=filename,
        total_chunks=store.total_chunks,
        file_size=len(data),
        doc_id=new_doc_id,
    )
    return new_doc_id, store, store.total_chunks


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ---------------------------------------------------------------------------
# Legacy endpoints (kept for backwards compatibility)
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    session_id: str
    filename: str
    total_chunks: int
    message: str
    doc_id: Optional[str] = None


class AskRequest(BaseModel):
    session_id: str
    question: str


class AskResponse(BaseModel):
    answer: str
    session_id: str


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
):
    """
    Accept a document (pdf/docx/txt/md/html) and build an index for it.

    Behavior preserved: returns a session_id usable with /ask. Internally,
    each upload also creates a persistent document with its own doc_id.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        doc_id, store, n_chunks = _ingest_bytes(file.filename, data)
    except UnsupportedFormat:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Supported: pdf, docx, txt, md, html.",
        )
    except AppError:
        raise
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to process file: {exc}")

    sid = session_id or str(uuid.uuid4())
    sessions[sid] = {"store": store, "filename": file.filename, "doc_id": doc_id}

    return UploadResponse(
        session_id=sid,
        filename=file.filename,
        total_chunks=n_chunks,
        message=f"Successfully indexed '{file.filename}' into {n_chunks} chunks.",
        doc_id=doc_id,
    )


@app.post("/ask", response_model=AskResponse)
async def ask_question(body: AskRequest):
    if body.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a document first.",
        )
    store: VectorStore = sessions[body.session_id]["store"]
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    relevant_chunks = retrieve(store, question, top_k=settings.TOP_K)
    if not relevant_chunks:
        return AskResponse(
            answer="I don't have enough information in the document to answer this.",
            session_id=body.session_id,
        )
    context = "\n\n---\n\n".join(relevant_chunks)
    user_message = f"Context from document:\n\n{context}\n\nQuestion: {question}"
    try:
        response = client.messages.create(
            model=settings.MODEL,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": LEGACY_SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_message}],
        )
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}")
    answer = next(
        (b.text for b in response.content if b.type == "text"),
        "No answer generated.",
    )
    return AskResponse(answer=answer, session_id=body.session_id)


@app.delete("/session/{session_id}")
async def delete_legacy_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    del sessions[session_id]
    return {"message": "Session deleted."}


# ---------------------------------------------------------------------------
# Multi-doc sessions
# ---------------------------------------------------------------------------

class CreateSessionBody(BaseModel):
    name: str


@app.post("/sessions", response_model=MultiDocSession)
async def create_session(body: CreateSessionBody):
    return storage.create_session(body.name)


@app.get("/sessions", response_model=list[MultiDocSession])
async def list_sessions_endpoint():
    return storage.list_sessions()


@app.get("/sessions/{session_id}", response_model=MultiDocSession)
async def get_session_endpoint(session_id: str):
    s = storage.get_session(session_id)
    if not s:
        raise SessionNotFound()
    return s


@app.delete("/sessions/{session_id}")
async def delete_session_endpoint(session_id: str):
    if not storage.delete_session(session_id):
        raise SessionNotFound()
    return {"message": "Session deleted."}


@app.post("/upload-multi")
async def upload_multi(
    files: list[UploadFile] = File(...),
    session_id: Optional[str] = Form(default=None),
    session_name: Optional[str] = Form(default=None),
):
    """Upload several documents into one named session."""
    sid = session_id
    if not sid:
        sess = storage.create_session(session_name or "Multi-upload session")
        sid = sess.id
    elif not storage.get_session(sid):
        raise SessionNotFound()

    out = []
    for f in files:
        data = await f.read()
        if not data:
            continue
        doc_id, _, n = _ingest_bytes(f.filename or "document", data)
        storage.attach_document_to_session(sid, doc_id)
        out.append({"doc_id": doc_id, "filename": f.filename, "total_chunks": n})

    return {"session_id": sid, "documents": out}


# ---------------------------------------------------------------------------
# Cited Q&A
# ---------------------------------------------------------------------------

class AskCitedBody(BaseModel):
    session_id: str
    question: str


@app.post("/ask-with-citations", response_model=AskWithCitations)
async def ask_with_citations(body: AskCitedBody):
    """Cited Q&A — works for legacy in-memory sessions or DB-backed sessions."""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if body.session_id in sessions:
        store: VectorStore = sessions[body.session_id]["store"]
        q_emb = embed_query(question)
        hits = store.search_with_scores(q_emb, top_k=settings.TOP_K)
        citations = build_citations(hits)
        ctx_parts = [
            f"[{i+1}] {c.doc_filename}{(' p.' + str(c.page_number)) if c.page_number else ''}\n{c.excerpt}"
            for i, c in enumerate(citations)
        ]
        history = render_for_prompt(get_recent_turns(body.session_id, n=5))
        user_message = (
            f"{history}Context from document:\n\n"
            + "\n\n".join(ctx_parts)
            + f"\n\nQuestion: {question}"
        )
        response = client.messages.create(
            model=settings.MODEL,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": CITED_SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_message}],
        )
        answer = next((b.text for b in response.content if b.type == "text"), "")
        result = AskWithCitations(
            answer=answer.strip()
            or "I don't have enough information in the document to answer this.",
            citations=citations,
            session_id=body.session_id,
        )
        append_turn(body.session_id, question, result.answer, result.citations)
        return result

    sess = storage.get_session(body.session_id)
    if not sess:
        raise SessionNotFound()
    stores = {d_id: _load_store(d_id) for d_id in sess.document_ids}
    result = ask_across_docs(body.session_id, question, stores)
    append_turn(body.session_id, question, result.answer, result.citations)
    return result


class AskMultiBody(BaseModel):
    session_id: str
    question: str


@app.post("/ask-multi", response_model=AskWithCitations)
async def ask_multi(body: AskMultiBody):
    sess = storage.get_session(body.session_id)
    if not sess:
        raise SessionNotFound()
    stores = {d_id: _load_store(d_id) for d_id in sess.document_ids}
    result = ask_across_docs(body.session_id, body.question, stores)
    append_turn(body.session_id, body.question, result.answer, result.citations)
    return result


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@app.get("/documents")
async def get_documents():
    return [d.model_dump(mode="json") for d in storage.list_documents()]


@app.delete("/documents/{doc_id}")
async def delete_document_endpoint(doc_id: str):
    if not storage.get_document(doc_id):
        raise DocumentNotFound()
    storage.delete_document(doc_id)
    VectorStore.delete_session(_index_dir(doc_id))
    doc_stores.pop(doc_id, None)
    return {"message": "Document deleted."}


# ---------------------------------------------------------------------------
# Higher-level products
# ---------------------------------------------------------------------------

@app.post("/summarize/{doc_id}", response_model=SummaryResult)
async def summarize_doc(
    doc_id: str,
    style: str = Query(default="short", pattern="^(short|detailed|executive)$"),
):
    if not storage.get_document(doc_id):
        raise DocumentNotFound()
    store = _load_store(doc_id)
    return summarize(doc_id, store.get_chunks_with_metadata(), style)


@app.post("/outline/{doc_id}", response_model=OutlineResult)
async def outline_doc(doc_id: str):
    if not storage.get_document(doc_id):
        raise DocumentNotFound()
    store = _load_store(doc_id)
    return generate_outline(doc_id, store.get_chunks_with_metadata())


@app.post("/key-terms/{doc_id}", response_model=KeyTermsResult)
async def key_terms_doc(doc_id: str):
    if not storage.get_document(doc_id):
        raise DocumentNotFound()
    store = _load_store(doc_id)
    return extract_key_terms(doc_id, store.get_chunks_with_metadata())


class CompareBody(BaseModel):
    doc_a_id: str
    doc_b_id: str


@app.post("/compare", response_model=ComparisonResult)
async def compare_docs(body: CompareBody):
    if not storage.get_document(body.doc_a_id) or not storage.get_document(body.doc_b_id):
        raise DocumentNotFound()
    a = _load_store(body.doc_a_id).get_chunks_with_metadata()
    b = _load_store(body.doc_b_id).get_chunks_with_metadata()
    return compare_documents(body.doc_a_id, body.doc_b_id, a, b)


# ---------------------------------------------------------------------------
# Chat history & export
# ---------------------------------------------------------------------------

@app.get("/chat-history/{session_id}")
async def chat_history(session_id: str):
    return [t.model_dump(mode="json") for t in storage.get_chat_history(session_id)]


@app.delete("/chat-history/{session_id}")
async def chat_history_clear(session_id: str):
    n = clear_history(session_id)
    return {"deleted": n}


@app.post("/export/{session_id}/{fmt}")
async def export_session(session_id: str, fmt: str):
    sess = storage.get_session(session_id)
    name = sess.name if sess else session_id
    turns = storage.get_chat_history(session_id)
    try:
        data, media_type, filename = export(turns, fmt, session_name=name)  # type: ignore[arg-type]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def _dir_size(path: str) -> int:
    if not os.path.isdir(path):
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "active_sessions": len(sessions),
        "loaded_docs": len(doc_stores),
        "doc_count": len(storage.list_documents()),
        "index_dir_bytes": _dir_size(settings.INDEX_DIR),
        "db_healthy": storage.healthy(),
        "model": settings.MODEL,
    }
