"""
Thin Anthropic client helper with prompt caching.

All higher-level features (summarizer, outliner, comparator, key_terms,
multi_doc, main.py) call into this module so caching, model selection,
and error handling are uniform.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import anthropic

from config import settings


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    if settings.ANTHROPIC_API_KEY:
        return anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    return anthropic.Anthropic()


def call_claude(
    system_prompt: str,
    user_message: str,
    max_tokens: int = 1024,
    model: Optional[str] = None,
) -> str:
    """Call Claude with prompt caching on the system prompt."""
    client = get_client()
    response = client.messages.create(
        model=model or settings.MODEL,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )
    return next(
        (b.text for b in response.content if b.type == "text"),
        "",
    )
