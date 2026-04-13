"""
Shared pytest fixtures.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure project root is importable when pytest is invoked from elsewhere.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@pytest.fixture()
def tmp_db(monkeypatch, tmp_path: Path):
    """Point storage at an isolated SQLite file for the duration of a test."""
    db_file = tmp_path / "test.sqlite"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    # Force config + storage modules to pick up new env.
    import importlib

    import config as cfg
    importlib.reload(cfg)
    import storage as st
    importlib.reload(st)
    st.init_db()
    yield st


@pytest.fixture()
def sample_text() -> str:
    return (
        "Aivar Innovations builds enterprise AI accelerators. Convogent is "
        "a conversational AI platform. Velogent focuses on automation. "
        "Kubogent handles cloud-native deployments. The company supports "
        "many customers across the globe."
    )


@pytest.fixture()
def sample_md() -> str:
    return (
        "# Project Aurora\n\n"
        "This document describes Aurora.\n\n"
        "## Goals\n\n"
        "Make things faster and safer.\n\n"
        "## Risks\n\n"
        "Adoption may be slow.\n"
    )
