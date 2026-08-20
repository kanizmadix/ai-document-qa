# AI Document Q&A — Enterprise RAG

Upload PDFs / DOCX / TXT / MD / HTML → ask questions in natural language →
get answers grounded **only** in your documents, with citations, summaries,
outlines, comparisons, and exportable chat history. Powered by **FAISS +
sentence-transformers + Claude `claude-sonnet-4-6`** (with prompt caching).

## What's New (v2)

- Multi-format upload: pdf, docx, txt, md, html
- Multi-document sessions with cross-doc retrieval and citations
- Persistent SQLite store for documents, sessions, chat history
- On-disk FAISS persistence (`/indexes/<doc_id>/`)
- Citations with page / section provenance
- Document tools: short / detailed / executive **summaries**, **outlines**,
  **key terms**, side-by-side **comparisons**
- Conversation memory window per session (used as follow-up context)
- Optional cross-encoder reranker (graceful fallback)
- Export chat to Markdown / PDF / JSON
- Rate limiter, structured JSON logging, custom exception handlers
- Dockerfile + docker-compose + GitHub Actions CI + Makefile + pyproject

## Project Layout

```
ai-document-qa/
├── main.py            # FastAPI app — all endpoints
├── config.py          # pydantic-settings
├── logger.py          # JSON logger
├── models.py          # Pydantic schemas
├── rag.py             # legacy single-doc pipeline
├── chunking.py        # semantic + sentence-aware chunkers
├── loaders.py         # multi-format loaders
├── embeddings.py      # sentence-transformers wrapper
├── vectorstore.py     # FAISS + persistence + metadata
├── storage.py         # SQLite (documents, sessions, chat)
├── citations.py       # citation builder / formatter
├── memory.py          # per-session conversation window
├── llm.py             # Anthropic client w/ prompt caching
├── summarizer.py      # map-reduce summarizer (3 styles)
├── outliner.py        # structured outline generator
├── comparator.py      # two-document comparison
├── key_terms.py       # glossary extraction
├── multi_doc.py       # cross-document Q&A
├── reranker.py        # optional cross-encoder rerank
├── exporter.py        # markdown / pdf / json export
├── exceptions.py      # domain exceptions + handlers
├── rate_limiter.py    # in-memory rate limit middleware
├── templates/index.html
├── tests/             # pytest suite
├── Dockerfile         # multi-stage, model pre-warmed
├── docker-compose.yml
├── pyproject.toml
├── Makefile
├── .env.example
└── .github/workflows/ci.yml
```

## Setup

```bash
make install
cp .env.example .env
# edit .env, at minimum set ANTHROPIC_API_KEY
make dev
# open http://localhost:8000
```

Or with Docker:

```bash
make compose-up
```

## API (selected)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Single-file upload (legacy, multi-format) |
| POST | `/upload-multi` | Several files into one session |
| POST | `/ask` | Legacy Q&A (single session) |
| POST | `/ask-with-citations` | Cited answers (legacy or multi-doc) |
| POST | `/ask-multi` | Cross-doc Q&A in a session |
| POST | `/sessions` | Create named session |
| GET / DELETE | `/sessions[/id]` | Manage sessions |
| GET / DELETE | `/documents[/id]` | Manage documents |
| POST | `/summarize/{doc_id}?style=short\|detailed\|executive` | Summarize |
| POST | `/outline/{doc_id}` | Structured outline |
| POST | `/key-terms/{doc_id}` | Glossary |
| POST | `/compare` | `{doc_a_id, doc_b_id}` comparison |
| GET / DELETE | `/chat-history/{sid}` | Chat history |
| POST | `/export/{sid}/{markdown\|json\|pdf}` | Export |
| GET | `/health` | Liveness + metrics |

## Tests

```bash
make test
```

The test suite covers loaders, chunkers, citations, and the SQLite layer.

## Tech Stack

- **API:** FastAPI + Python 3.11+
- **Vector search:** FAISS (`faiss-cpu`) with on-disk persistence
- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Reranker (optional):** cross-encoder `ms-marco-MiniLM-L-6-v2`
- **Storage:** SQLite (stdlib `sqlite3`)
- **LLM:** Anthropic Claude `claude-sonnet-4-6` with `cache_control: ephemeral`
- **Format support:** PyMuPDF, python-docx, BeautifulSoup, lxml
- **Export:** reportlab (PDF), markdown, JSON

## Live Project Guide

Explore the ingestion and RAG pipeline, citations, document tools, API surface and verified local setup steps at **https://kanizmadix.github.io/ai-document-qa/**.

The hosted page is a static project overview. To upload and query documents, clone this repository and run the FastAPI application with your own `ANTHROPIC_API_KEY`; no private key or uploaded document is embedded in the hosted page.