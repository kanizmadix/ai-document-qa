"""
Conversation memory per session.

Wraps storage.chat_history with a small window-of-N helper used to prepend
recent turns into Claude prompts for follow-up context.
"""

from __future__ import annotations

from datetime import datetime

from models import ChatTurn, Citation
from storage import (
    clear_chat_history,
    get_chat_history,
    save_chat_turn,
)


def append_turn(
    session_id: str,
    question: str,
    answer: str,
    citations: list[Citation] | None = None,
) -> ChatTurn:
    turn = ChatTurn(
        session_id=session_id,
        question=question,
        answer=answer,
        citations=citations or [],
        created_at=datetime.utcnow(),
    )
    return save_chat_turn(turn)


def get_recent_turns(session_id: str, n: int = 5) -> list[ChatTurn]:
    history = get_chat_history(session_id, limit=10_000)
    return history[-n:] if history else []


def clear_history(session_id: str) -> int:
    return clear_chat_history(session_id)


def render_for_prompt(turns: list[ChatTurn]) -> str:
    """Format prior turns as a readable block for prompt injection."""
    if not turns:
        return ""
    lines = ["Previous conversation:"]
    for t in turns:
        lines.append(f"User: {t.question}")
        lines.append(f"Assistant: {t.answer}")
    lines.append("")
    return "\n".join(lines)
