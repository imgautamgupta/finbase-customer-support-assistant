"""Command-line scripts for the FinBase backend.

The actual script modules live in the top-level ``backend/scripts`` folder (so
they can also be run directly). This package extends its search path so that
``python -m app.scripts.inspect_documents`` resolves to
``backend/scripts/inspect_documents.py`` without duplicating code.
"""

from __future__ import annotations

from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _BACKEND_DIR / "scripts"
if _SCRIPTS_DIR.is_dir() and str(_SCRIPTS_DIR) not in __path__:  # noqa: F821
    __path__.append(str(_SCRIPTS_DIR))  # noqa: F821
