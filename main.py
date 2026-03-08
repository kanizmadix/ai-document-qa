"""
FastAPI backend for Document Q&A (RAG) system.

Endpoints:
  POST /upload  — Accept a PDF, chunk it, embed it, store in FAISS per session.
  POST /ask     — Retrieve relevant chunks and answer via Claude.

Sessions are in-memory dicts keyed by session_id.
"""

import os
import uuid
from typing import Optional

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import build_index, retrieve
from vectorstore import VectorStore

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Document Q&A RAG System")

# In-memory session storage: session_id → {"store": VectorStore, "filename": str}
sessions: dict[str, dict] = {}

# Anthropic client (reads ANTHROPIC_API_KEY from environment)
client = anthropic.Anthropic()

SYSTEM_PROMPT = (
    "Answer only based on the provided context. "
    "If the answer is not in the context, say "
    "'I don't have enough information in the document to answer this.'"
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    session_id: str
    filename: str
    total_chunks: int
    message: str


class AskRequest(BaseModel):
    session_id: str
    question: str


class AskResponse(BaseModel):
    answer: str
    session_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend."""
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
):
    """
    Accept a PDF file, build a FAISS index from its contents, and store it in memory.
    Optionally reuse an existing session_id to replace its index.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Build the RAG index
    try:
        store: VectorStore = build_index(pdf_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}")

    if store.total_chunks == 0:
        raise HTTPException(
            status_code=422,
            detail="Could not extract any text from the PDF. "
                   "Ensure the file contains selectable text (not scanned images).",
        )

    # Assign / reuse session
    sid = session_id or str(uuid.uuid4())
    sessions[sid] = {"store": store, "filename": file.filename}

    return UploadResponse(
        session_id=sid,
        filename=file.filename,
        total_chunks=store.total_chunks,
        message=f"Successfully indexed '{file.filename}' into {store.total_chunks} chunks.",
    )


@app.post("/ask", response_model=AskResponse)
async def ask_question(body: AskRequest):
    """
    Retrieve relevant chunks from the indexed document and answer using Claude.
    Uses prompt caching on the system prompt.
    """
    if body.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a document first.",
        )

    session = sessions[body.session_id]
    store: VectorStore = session["store"]
    question = body.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Retrieve top-3 relevant chunks
    relevant_chunks = retrieve(store, question, top_k=3)

    if not relevant_chunks:
        return AskResponse(
            answer="I don't have enough information in the document to answer this.",
            session_id=body.session_id,
        )

    # Build context from retrieved chunks
    context = "\n\n---\n\n".join(relevant_chunks)
    user_message = (
        f"Context from document:\n\n{context}\n\n"
        f"Question: {question}"
    )

    # Call Claude with prompt caching on the system prompt
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {"role": "user", "content": user_message}
            ],
        )
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}")

    # Extract text from response
    answer = next(
        (block.text for block in response.content if block.type == "text"),
        "No answer generated.",
    )

    return AskResponse(answer=answer, session_id=body.session_id)


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Remove a session and free its memory."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    del sessions[session_id]
    return {"message": "Session deleted."}


@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": len(sessions)}
