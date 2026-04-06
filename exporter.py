"""
Export session chat history to Markdown / JSON / PDF.
"""

from __future__ import annotations

import io
import json
from typing import Literal

from models import ChatTurn

ExportFormat = Literal["markdown", "json", "pdf"]


def export_markdown(turns: list[ChatTurn], session_name: str = "Session") -> bytes:
    lines: list[str] = [f"# Chat history — {session_name}", ""]
    for i, t in enumerate(turns, start=1):
        ts = t.created_at.isoformat() if t.created_at else ""
        lines.append(f"## Turn {i}  _{ts}_")
        lines.append("")
        lines.append(f"**Q:** {t.question}")
        lines.append("")
        lines.append(f"**A:** {t.answer}")
        if t.citations:
            lines.append("")
            lines.append("**Sources:**")
            for j, c in enumerate(t.citations, start=1):
                loc_parts = [c.doc_filename]
                if c.page_number:
                    loc_parts.append(f"p.{c.page_number}")
                lines.append(f"- [{j}] {' — '.join(loc_parts)}: {c.excerpt}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def export_json(turns: list[ChatTurn], session_name: str = "Session") -> bytes:
    payload = {
        "session_name": session_name,
        "turns": [t.model_dump(mode="json") for t in turns],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def export_pdf(turns: list[ChatTurn], session_name: str = "Session") -> bytes:
    """Render chat history as a basic styled PDF using reportlab."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
    )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    quote = ParagraphStyle(
        "Quote", parent=body, leftIndent=12, textColor="#555555", fontSize=9
    )

    story = [Paragraph(f"Chat history — {session_name}", h1), Spacer(1, 12)]
    for i, t in enumerate(turns, start=1):
        ts = t.created_at.isoformat() if t.created_at else ""
        story.append(Paragraph(f"Turn {i} — {ts}", h2))
        story.append(Paragraph(f"<b>Q:</b> {_escape(t.question)}", body))
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>A:</b> {_escape(t.answer)}", body))
        if t.citations:
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>Sources:</b>", body))
            for j, c in enumerate(t.citations, start=1):
                loc = c.doc_filename + (f" p.{c.page_number}" if c.page_number else "")
                story.append(
                    Paragraph(f"[{j}] {_escape(loc)}: {_escape(c.excerpt)}", quote)
                )
        story.append(Spacer(1, 12))
    doc.build(story)
    return buf.getvalue()


def _escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def export(turns: list[ChatTurn], fmt: ExportFormat, session_name: str = "Session") -> tuple[bytes, str, str]:
    """Returns (data, media_type, suggested_filename)."""
    fmt = fmt.lower()  # type: ignore[assignment]
    if fmt == "markdown":
        return export_markdown(turns, session_name), "text/markdown", "chat.md"
    if fmt == "json":
        return export_json(turns, session_name), "application/json", "chat.json"
    if fmt == "pdf":
        return export_pdf(turns, session_name), "application/pdf", "chat.pdf"
    raise ValueError(f"Unknown export format: {fmt}")
