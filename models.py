"""
Pydantic models shared across the API and service layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Documents & chunks
# ---------------------------------------------------------------------------

class DocumentRecord(BaseModel):
    id: str
    filename: str
    uploaded_at: datetime
    total_chunks: int
    file_size: int
    content_type: Optional[str] = None


class SourceLocation(BaseModel):
    """Where in a document a chunk originated."""
    page_number: Optional[int] = None
    section_label: Optional[str] = None


class DocumentChunk(BaseModel):
    text: str
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    doc_id: str
    chunk_index: int


# ---------------------------------------------------------------------------
# Chat / Q&A
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    excerpt: str
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    doc_id: str
    doc_filename: str
    similarity: float
    chunk_index: int


class ChatTurn(BaseModel):
    id: Optional[int] = None
    session_id: str
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    created_at: Optional[datetime] = None


class AskWithCitations(BaseModel):
    answer: str
    citations: list[Citation]
    session_id: str


# ---------------------------------------------------------------------------
# Higher-level products
# ---------------------------------------------------------------------------

class SummaryRequest(BaseModel):
    style: str = Field(default="short", pattern="^(short|detailed|executive)$")


class SummaryResult(BaseModel):
    doc_id: str
    style: str
    summary: str
    bullets: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


class OutlineSection(BaseModel):
    title: str
    page_number: Optional[int] = None
    subsections: list["OutlineSection"] = Field(default_factory=list)


class OutlineResult(BaseModel):
    doc_id: str
    sections: list[OutlineSection]


class ComparisonResult(BaseModel):
    doc_a_id: str
    doc_b_id: str
    overlapping_themes: list[str]
    contradictions: list[str]
    unique_to_a: list[str]
    unique_to_b: list[str]
    side_by_side: str


class KeyTerm(BaseModel):
    term: str
    definition: str
    page_hint: Optional[int] = None


class KeyTermsResult(BaseModel):
    doc_id: str
    terms: list[KeyTerm]


class MultiDocSession(BaseModel):
    id: str
    name: str
    created_at: datetime
    document_ids: list[str] = Field(default_factory=list)


OutlineSection.model_rebuild()
