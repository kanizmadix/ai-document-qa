"""
RAG pipeline: chunk → embed → retrieve.

Handles:
- PDF text extraction via PyMuPDF
- Text chunking with overlap
- Embedding via sentence-transformers
- Storage in FAISS
- Retrieval of top-k relevant chunks
"""

import fitz  # PyMuPDF
from embeddings import embed_texts, embed_query
from vectorstore import VectorStore


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # characters of overlap between consecutive chunks


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Args:
        pdf_bytes: Raw bytes of the PDF file.

    Returns:
        Concatenated text from all pages, pages separated by newlines.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text())
    doc.close()
    return "\n".join(pages_text)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping fixed-size chunks.

    Args:
        text: The input text to split.
        chunk_size: Approximate size of each chunk in characters.
        overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of text chunks. Empty list if text is empty.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap  # step forward, keeping overlap

    return chunks


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_index(pdf_bytes: bytes) -> VectorStore:
    """
    Full pipeline: extract text from PDF → chunk → embed → store in FAISS.

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF.

    Returns:
        A populated VectorStore ready for querying.
    """
    text = extract_text_from_pdf(pdf_bytes)
    chunks = chunk_text(text)

    if not chunks:
        return VectorStore()

    embeddings = embed_texts(chunks)
    store = VectorStore(embedding_dim=embeddings.shape[1])
    store.add(embeddings, chunks)
    return store


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(store: VectorStore, query: str, top_k: int = 3) -> list[str]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Args:
        store: A populated VectorStore.
        query: The user's question.
        top_k: How many chunks to retrieve.

    Returns:
        List of text chunks, most relevant first.
    """
    if store.total_chunks == 0:
        return []

    q_embedding = embed_query(query)
    return store.search(q_embedding, top_k=top_k)
