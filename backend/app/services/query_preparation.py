"""Pure query-preparation helpers for Phase 5 semantic retrieval.

This module is deliberately small and LLM-free. It normalizes whitespace and
Unicode formatting characters for embedding and offers an explicit follow-up
composition helper. It never rewrites financial values or currency glyphs
(for example it does not convert the source's ``I`` prefix to ``₹``), and it
stores no conversational state or memory. Follow-up composition only happens
when a caller explicitly supplies the previous question.
"""

from __future__ import annotations

import re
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


_FD_CONTEXT_RE = re.compile(r"\bfixed\s+deposit(?:s)?\b")
_FD_BROAD_RE = re.compile(r"\b(features?|benefits?|overview|details)\b")
_UPI_CONTEXT_RE = re.compile(r"\bupi\b")
_UPI_MISSING_CREDIT_RE = re.compile(
    r"\b(?:receiver|recipient|beneficiary)\b"
    r"|\b(?:does|did|has|have|is|was)(?:n['’]?t|\s+not)\s+"
    r"(?:receive|received|get|got|credit(?:ed)?)\b"
    r"|\bnot\s+(?:receive|received|credited)\b"
)
_CARD_CONTEXT_RE = re.compile(r"\b(cards?|credit|debit)\b")
_CARD_LOSS_RE = re.compile(
    r"\b(lost|stolen|los(?:e|ing)|freez(?:e|ing|en)|block(?:ed|ing|s)?|"
    r"report(?:ing|ed|s)?|unauthori[sz]ed|fraud(?:ulent)?)\b"
)
_CARD_STRONG_RE = re.compile(
    r"\b(fraud|zero\s+liability|helpline|unauthori[sz]ed(?:\s+(?:transaction|electronic|debit|card))?)\b"
)

_FD_VARIANTS = (
    (
        "fixed deposit features and benefits minimum deposit tenure interest rates "
        "senior citizen additional interest premature withdrawal penalty tax saving "
        "TDS Form 15G DICGC insurance"
    ),
    (
        "fixed deposit benefits interest rates tenure buckets senior citizen additional "
        "interest premature liquidation penalty tax saving TDS Form 15G"
    ),
)
_UPI_VARIANTS = (
    (
        "UPI transaction successful beneficiary does not receive credit failed "
        "transaction auto-reversal T+2 business days delayed reversal compensation"
    ),
    (
        "money debited from customer account transaction fails beneficiary does not "
        "receive credit mandatory auto-reversal TAT T+2 business days"
    ),
    (
        "UPI payment successful beneficiary does not receive money failed transaction "
        "dispute refund T+2 business days"
    ),
)
_CARD_VARIANTS = (
    (
        "credit card lost stolen lose freeze block card report unauthorized transaction "
        "fraud zero liability policy emergency card blocking protocols FinBase App "
        "Security Freeze All Cards"
    ),
    (
        "unauthorized electronic banking transactions zero liability fraud report "
        "customer liability card blocking emergency helpline"
    ),
    (
        "FinBase App Security toggle freeze all cards emergency account card blocking "
        "protocols report fraud helpline card controls FinBase App Cards Controls"
    ),
)


def expand_query_variants(
    query: str,
    previous_query: str | None = None,
) -> list[str]:
    """Return the original normalized query plus deterministic expansion variants.

    Expansion only adds retrieval vocabulary for a small set of policy intents.
    It preserves the original question as the first variant, never rewrites
    financial values, and never stores state. The original question is always
    embedded and returned first so callers can attribute results to it.
    """

    base = compose_followup_query(query, previous_query)
    lowered = base.casefold()
    variants = [base]

    def add(candidate: str) -> None:
        normalized = normalize_query(candidate)
        if normalized not in variants:
            variants.append(normalized)

    if _FD_CONTEXT_RE.search(lowered) and _FD_BROAD_RE.search(lowered):
        for variant in _FD_VARIANTS:
            add(variant)

    if _UPI_CONTEXT_RE.search(lowered) and _UPI_MISSING_CREDIT_RE.search(lowered):
        for variant in _UPI_VARIANTS:
            add(variant)

    card_loss_context = bool(_CARD_CONTEXT_RE.search(lowered) and _CARD_LOSS_RE.search(lowered))
    if card_loss_context or _CARD_STRONG_RE.search(lowered):
        for variant in _CARD_VARIANTS:
            add(variant)

    return variants


__all__ = [
    "QueryPreparationError",
    "compose_followup_query",
    "expand_query_variants",
    "normalize_query",
]
