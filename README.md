# AI Document Q&A — RAG System

Upload any PDF → ask questions in plain English → get answers grounded **only** in the document content. Powered by **FAISS + sentence-transformers + Claude claude-sonnet-4-6**.

## Features
- PDF text extraction via PyMuPDF
- Chunking with 500-char windows and 50-char overlap
- Local embeddings via sentence-transformers (no OpenAI needed)
- FAISS L2 similarity search — top-3 chunk retrieval per query
- Claude answers strictly from retrieved context (no hallucination)
- Prompt caching on system prompt
- Session-based: upload once, ask many times

## Project Structure
```
ai-document-qa/
├── main.py          # FastAPI — /upload, /ask, /session/{id}, /health
├── rag.py           # PDF extract → chunk → build_index → retrieve
├── embeddings.py    # sentence-transformers wrapper
├── vectorstore.py   # FAISS IndexFlatL2 wrapper
├── requirements.txt
└── templates/
    └── index.html   # Dark chat UI with upload dropzone
```

## Setup & Run
```bash
pip install -r requirements.txt
# First run downloads sentence-transformers model (~90 MB)
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --reload --port 8000
# Open http://localhost:8000
```

## API
| Method | Endpoint | Body | Returns |
|--------|----------|------|---------|
| GET | `/` | — | HTML UI |
| POST | `/upload` | `multipart/form-data` (file) | `{session_id, filename, total_chunks}` |
| POST | `/ask` | `{session_id, question}` | `{answer, session_id}` |
| DELETE | `/session/{id}` | — | `{message}` |
| GET | `/health` | — | `{status, active_sessions}` |

## RAG Pipeline
```
PDF bytes
  → PyMuPDF extract text
  → chunk_text (500 chars, 50 overlap)
  → sentence-transformers embed
  → FAISS IndexFlatL2.add()
  
Query
  → embed_query
  → FAISS.search top-3
  → build context string
  → Claude claude-sonnet-4-6 answer (context-only)
```

## Tech Stack
- **Backend:** FastAPI + Python 3.11+
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search:** FAISS (faiss-cpu)
- **PDF Parsing:** PyMuPDF (fitz)
- **AI:** Anthropic Claude claude-sonnet-4-6
