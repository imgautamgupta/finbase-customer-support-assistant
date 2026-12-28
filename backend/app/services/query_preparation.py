"""Pure query-preparation helpers for Phase 5 semantic retrieval.

This module is deliberately small and LLM-free. It normalizes whitespace and
Unicode formatting characters for embedding and offers an explicit follow-up
composition helper. It never rewrites financial values or currency glyphs
(for example it does not convert the source's ``I`` prefix to ``₹``), and it
stores no conversational state or memory. Follow-up composition only happens
when a caller explicitly supplies the previous question.
"""

from __future__ import annotations

import unicodedata

from app.config import MAX_RETRIEVAL_QUERY_CHARS


class QueryPreparationError(ValueError):
    """Raised when a query is empty or exceeds the supported length."""


def normalize_query(
    raw_query: str,
    *,
    max_chars: int = MAX_RETRIEVAL_QUERY_CHARS,
) -> str:
    """Return a normalized query string without altering financial tokens.

    * Validates that the input is a string and within ``max_chars``.
    * Applies Unicode NFKC normalization (does not change ``₹`` or ``I``).
    * Replaces control/format characters (including zero-width characters) and
      all whitespace runs with single spaces, then trims the ends.
    * Raises :class:`QueryPreparationError` for empty/blank or overlong input.
    """

    if not isinstance(raw_query, str):
        raise QueryPreparationError("Query must be a string.")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise QueryPreparationError("max_chars must be a positive integer.")

    normalized = unicodedata.normalize("NFKC", raw_query)
    characters: list[str] = []
    for character in normalized:
        if character.isspace():
            characters.append(" ")
            continue
        if unicodedata.category(character).startswith("C"):
            # Zero-width and other control/format characters carry no reliable
            # embedding signal; preserve token separation with a space.
            characters.append(" ")
            continue
        characters.append(character)
    prepared = " ".join("".join(characters).split())
    if not prepared:
        raise QueryPreparationError("Query must not be empty or whitespace-only.")
    if len(prepared) > max_chars:
        raise QueryPreparationError(
            f"Query must be at most {max_chars} characters after normalization, "
            f"got {len(prepared)}."
        )
    return prepared


def compose_followup_query(
    current_query: str,
    previous_query: str | None = None,
) -> str:
    """Compose an explicit follow-up query with an optional previous question.

    This is an isolated helper only: it performs no pronoun resolution, no
    heuristic rewriting and no memory storage. When ``previous_query`` is
    provided by the caller, the two normalized questions are concatenated in
    chronological order so a follow-up can be embedded with prior context.
    """

    current = normalize_query(current_query)
    if previous_query is None:
        return current
    previous = normalize_query(previous_query)
    return normalize_query(f"{previous} {current}")


__all__ = [
    "QueryPreparationError",
    "compose_followup_query",
    "normalize_query",
]
