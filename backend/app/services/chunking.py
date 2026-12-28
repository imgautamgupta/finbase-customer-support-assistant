"""Section-aware, deterministic chunking for processed FinBase page records.

Strategy
--------
* Chunks are built from the cleaned records produced by Phase 2; the PDFs are
  never re-read or modified here and values are copied verbatim.
* Narrative text is separated from preprocessed table renderings. Each table
  is kept as an atomic block (or split only on row boundaries when it exceeds
  the configured size), with the ``[Table N]`` marker and ``Heading: value`` /
  ``Row N: Column N: value`` labels preserved so heading-value relationships
  survive.
* Top-level ``Section ...`` headings and numbered subsections start new chunk
  groups. Each FAQ question starts its own group so distinct policy answers and
  clause references are not merged. Front matter (title, document code, TOC)
  is chunked separately from the first section.
* Small blocks in the same section/subsection/FAQ group are packed up to
  ``chunk_size`` characters. A trailing overlap of up to ``chunk_overlap``
  characters is carried into the next chunk of the same group, cut at a word
  boundary; overlap is never applied across section/FAQ/table boundaries.
* Oversized single blocks are split at line, sentence and word boundaries with
  the same bounded overlap. Every chunk is guaranteed to fit ``chunk_size``.

Nothing is invented: missing sections/policy codes stay ``None``, and
financial values, symbols, percentages and dates remain exactly as extracted
(including known source quirks such as ``I1,000``).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Sequence

from app.schemas.chunk_schema import (
    ChunkConfig,
    ChunkCorpusStats,
    ChunkRecord,
)
from app.schemas.document_schema import DocumentRecord, ExtractedTable
from app.services.preprocessing import render_table_text

CHUNKS_FILENAME = "chunks.jsonl"

_SECTION_HEADING_RE = re.compile(
    r"^Section\s+[A-Za-z0-9][A-Za-z0-9.\-]*(?::|\s+[-\u2013\u2014])"
)
_NUMBERED_HEADING_RE = re.compile(r"^\d+\.\d+\s+\S")
_FAQ_HEADING_RE = re.compile(r"^Q\d{3}:")
_CLAUSE_REFERENCE_RE = re.compile(r"\b[A-Z]{2,6}(?:-[A-Z0-9]{1,10}){2,}\b")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class _Unit:
    text: str
    kind: str  # "heading" | "content" | "table"
    section: str | None
    subsection: str | None
    policy_reference: str | None


@dataclass(slots=True)
class _Group:
    key: str
    page_number: int
    units: list[_Unit]


# ---------------------------------------------------------------------------
# Low-level text splitting helpers
# ---------------------------------------------------------------------------


def _tail_overlap(text: str, overlap: int) -> str:
    """Return up to ``overlap`` trailing characters, starting at a clean boundary."""

    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()
    window_start = len(text) - overlap
    # Prefer the earliest complete line that fits in the overlap window. This
    # avoids cutting markdown TOC entries or bullets mid-line while keeping the
    # overlap bounded by ``overlap`` characters.
    newline = text.find("\n", window_start - 1)
    if newline != -1 and newline < len(text) - 1:
        line_aligned = text[newline + 1 :].strip()
        if line_aligned and len(line_aligned) <= overlap:
            return line_aligned
    tail = text[window_start:]
    # Otherwise fall back to a word boundary: if the cut landed inside a word,
    # drop the partial token so the overlap never starts mid-word.
    if not text[window_start - 1].isspace():
        match = _WHITESPACE_RE.search(tail)
        if match is None:
            return ""
        tail = tail[match.end() :]
    tail = tail.strip()
    return tail if len(tail) <= overlap else tail[-overlap:].lstrip()


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """Split a single oversized line at whitespace (hard cut only as a last resort)."""

    pieces: list[str] = []
    remaining = line.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 3:
            cut = max_chars
        piece = remaining[:cut].rstrip()
        if piece:
            pieces.append(piece)
        remaining = remaining[cut:].lstrip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _segments_for_block(block: str, max_chars: int) -> list[tuple[str, str]]:
    """Break a block into (text, separator-before) pieces each <= ``max_chars``."""

    segments: list[tuple[str, str]] = []
    for line_index, raw_line in enumerate(block.split("\n")):
        line = raw_line.strip()
        if not line:
            continue
        line_sep = "\n" if line_index > 0 and segments else ""
        if len(line) <= max_chars:
            segments.append((line, line_sep))
            continue
        # Oversized line: prefer sentence boundaries, then word boundaries.
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", line)
            if sentence.strip()
        ]
        if len(sentences) == 1:
            for piece_index, piece in enumerate(_split_long_line(line, max_chars)):
                segments.append((piece, line_sep if piece_index == 0 else " "))
            continue
        first_piece_in_line = True
        for sentence in sentences:
            for piece in _split_long_line(sentence, max_chars):
                sep = line_sep if first_piece_in_line else " "
                segments.append((piece, sep))
                first_piece_in_line = False
    return segments


def _split_long_block(block: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized narrative block with bounded overlap."""

    block = block.strip()
    if len(block) <= max_chars:
        return [block] if block else []
    segments = _segments_for_block(block, max_chars)
    chunks: list[str] = []
    current = ""
    for text, sep_before in segments:
        if not current:
            current = text
            continue
        separator = sep_before if sep_before in {"\n", " "} else "\n"
        candidate = current + separator + text
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current.strip())
        overlap_text = _tail_overlap(current, overlap)
        if overlap_text and len(overlap_text) + len(separator) + len(text) <= max_chars:
            current = overlap_text + separator + text
        else:
            current = text
    if current.strip():
        chunks.append(current.strip())
    # Defensive guard: segments are capped, so this should already hold.
    safe: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            safe.append(chunk)
        else:
            safe.extend(_split_long_line(chunk, max_chars))
    return [chunk for chunk in safe if chunk]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _table_row_segments(table_text: str) -> tuple[str, list[str], str]:
    """Return (marker, row segments, row separator) for rendered table text."""

    lines = table_text.splitlines()
    if not lines:
        return "", [], "\n"
    marker = lines[0].strip()
    body = [line.rstrip() for line in lines[1:]]
    if any(not line.strip() for line in body):
        segments: list[str] = []
        current: list[str] = []
        for line in body:
            if line.strip():
                current.append(line)
            elif current:
                segments.append("\n".join(current))
                current = []
        if current:
            segments.append("\n".join(current))
        return marker, segments, "\n\n"
    segments = [line.strip() for line in body if line.strip()]
    return marker, segments, "\n"


def _split_table_text(table_text: str, max_chars: int) -> list[str]:
    """Split a long table on row boundaries, repeating its ``[Table N]`` marker.

    Rows are never split unless a single row alone exceeds ``max_chars``; even
    then the fallback splits only at whitespace and keeps the table marker.
    """

    table_text = table_text.strip()
    if len(table_text) <= max_chars:
        return [table_text] if table_text else []
    marker, segments, row_sep = _table_row_segments(table_text)
    if not segments:
        return _split_long_block(table_text, max_chars, 0)
    prefix = f"{marker}\n" if marker else ""
    pieces: list[str] = []
    current = ""
    for segment in segments:
        candidate = current + row_sep + segment if current else prefix + segment
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        single = prefix + segment
        if len(single) <= max_chars:
            current = single
        else:
            # A single giant row cannot be kept whole at this size; split at
            # whitespace while retaining the table marker on every piece.
            for piece in _split_long_block(single, max_chars, 0):
                pieces.append(piece)
    if current:
        pieces.append(current)
    return [piece for piece in pieces if piece.strip()]


# ---------------------------------------------------------------------------
# Record decomposition
# ---------------------------------------------------------------------------


def _narrative_and_tables(record: DocumentRecord) -> tuple[str, list[ExtractedTable]]:
    """Reconstruct the narrative prefix and table blocks of a processed record.

    Phase 2 preprocessing appends rendered tables at the end of the page text.
    Re-rendering from ``metadata["tables"]`` lets us separate them exactly
    without parsing ambiguous prose, so tables stay atomic.
    """

    text = record.text or ""
    tables: list[ExtractedTable] = []
    for raw_table in (record.metadata or {}).get("tables") or []:
        if isinstance(raw_table, ExtractedTable):
            tables.append(raw_table)
            continue
        try:
            tables.append(ExtractedTable.model_validate(raw_table))
        except Exception:
            # Do not discard unparseable table metadata; a marker record is
            # emitted later through ExtractedTable's normal failure path only
            # when it can be validated. Here we leave the raw text untouched.
            continue
    if not tables:
        return text.strip(), []

    rendered = "\n\n".join(
        render_table_text(table, index) for index, table in enumerate(tables, start=1)
    )
    if rendered and text.endswith(rendered):
        narrative = text[: -len(rendered)].rstrip()
    elif rendered and rendered in text:
        # Defensive fallback if a caller appended trailing text after tables.
        narrative = text.replace(rendered, "", 1).strip()
    else:
        narrative = text.strip()
    return narrative, tables


def _split_narrative_blocks(narrative: str) -> list[str]:
    if not narrative.strip():
        return []
    blocks = [
        block.strip()
        for block in re.split(r"\n\s*\n+", narrative)
        if block.strip()
    ]
    return blocks


def _heading_kind(line: str) -> str | None:
    first = line.strip()
    if not first or len(first) > 240:
        return None
    if _SECTION_HEADING_RE.match(first):
        return "section"
    if _NUMBERED_HEADING_RE.match(first):
        return "subsection"
    return None


def _split_heading_prefix(block: str) -> tuple[str, str, str] | None:
    first, separator, remainder = block.partition("\n")
    kind = _heading_kind(first)
    if kind is None:
        return None
    return kind, first.strip(), remainder.strip() if separator else ""


# ---------------------------------------------------------------------------
# Chunk assembly
# ---------------------------------------------------------------------------


def _pack_group(units: Sequence[_Unit], config: ChunkConfig) -> list[str]:
    """Pack the units of one logical group into chunks <= ``chunk_size``."""

    max_chars = config.chunk_size
    overlap = config.chunk_overlap
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for unit in units:
        text = unit.text.strip()
        if not text:
            continue
        if unit.kind == "table":
            flush()
            chunks.extend(_split_table_text(text, max_chars))
            continue
        if len(text) > max_chars:
            # Keep the section heading / preceding text with the start of an
            # oversized block instead of emitting a tiny heading-only chunk.
            combined = current + "\n\n" + text if current else text
            chunks.extend(_split_long_block(combined, max_chars, overlap))
            current = ""
            continue

        if not current:
            current = text
            continue
        candidate = current + "\n\n" + text
        if len(candidate) <= max_chars:
            current = candidate
            continue
        previous = current
        flush()
        overlap_text = _tail_overlap(previous, overlap)
        if overlap_text and len(overlap_text) + 2 + len(text) <= max_chars:
            current = overlap_text + "\n\n" + text
        else:
            current = text
    flush()
    return chunks


def _clause_references(text: str) -> list[str]:
    seen: set[str] = set()
    references: list[str] = []
    for match in _CLAUSE_REFERENCE_RE.findall(text):
        if match not in seen:
            seen.add(match)
            references.append(match)
    return references


def _chunk_id(
    *,
    source: str,
    page_number: int,
    chunk_index: int,
    section: str | None,
    policy_reference: str | None,
    text: str,
) -> str:
    payload = "\x1f".join(
        (
            source,
            str(page_number),
            str(chunk_index),
            section or "",
            policy_reference or "",
            text,
        )
    )
    return "chk_" + sha256(payload.encode("utf-8")).hexdigest()[:32]


def chunk_records(
    records: Sequence[DocumentRecord],
    config: ChunkConfig | None = None,
) -> list[ChunkRecord]:
    """Chunk the processed records of one document in page order."""

    config = config or ChunkConfig()
    ordered = sorted(records, key=lambda record: record.page)
    if not ordered:
        return []

    source = ordered[0].source
    category = ordered[0].category
    document_code: str | None = None
    if ordered[0].page == 1 and ordered[0].policy_reference:
        # A document code explicitly labelled on page 1 applies to every page.
        document_code = ordered[0].policy_reference

    groups: list[_Group] = []
    group_serial = 0
    active_section: str | None = None
    active_subsection: str | None = None
    faq_serial = 0

    def add_unit(group_key: str, page_number: int, unit: _Unit) -> None:
        if (
            groups
            and groups[-1].key == group_key
            and groups[-1].page_number == page_number
        ):
            groups[-1].units.append(unit)
        else:
            groups.append(_Group(key=group_key, page_number=page_number, units=[unit]))

    for record in ordered:
        page = record.page
        record_policy = record.policy_reference or document_code
        narrative, tables = _narrative_and_tables(record)
        blocks = _split_narrative_blocks(narrative)

        # Each page starts a fresh pack context (chunks never span pages);
        # active_section/active_subsection still carry forward when the page
        # begins mid-section before the next heading.
        current_key: str | None = None
        faq_open = False

        def new_group(prefix: str) -> str:
            nonlocal group_serial
            group_serial += 1
            return f"{prefix}:{page}:{group_serial}"

        for block in blocks:
            heading = _split_heading_prefix(block)
            if heading is not None:
                kind, heading_text, remainder = heading
                if kind == "section":
                    active_section = heading_text
                    active_subsection = None
                else:
                    active_subsection = heading_text
                faq_open = False
                current_key = new_group("heading")
                add_unit(
                    current_key,
                    page,
                    _Unit(
                        text=heading_text,
                        kind="heading",
                        section=active_section,
                        subsection=active_subsection,
                        policy_reference=record_policy,
                    ),
                )
                if not remainder:
                    continue
                block = remainder

            if _FAQ_HEADING_RE.match(block):
                faq_serial += 1
                faq_open = True
                current_key = new_group(f"faq{faq_serial}")
                add_unit(
                    current_key,
                    page,
                    _Unit(
                        text=block,
                        kind="content",
                        section=active_section,
                        subsection=active_subsection,
                        policy_reference=record_policy,
                    ),
                )
                continue

            if current_key is None or not faq_open and current_key.startswith("faq"):
                # A new content group: front matter, section continuation, or
                # the body following a heading. FAQ groups stay open only
                # until the next structural heading/question.
                if faq_open:
                    faq_open = False
                current_key = new_group("content")
            add_unit(
                current_key,
                page,
                _Unit(
                    text=block,
                    kind="content",
                    section=active_section,
                    subsection=active_subsection,
                    policy_reference=record_policy,
                ),
            )

        # Tables are emitted after the page narrative as their own isolated
        # groups so table rows never mix with unrelated prose or other tables.
        for table_index, table in enumerate(tables, start=1):
            table_text = render_table_text(table, table_index)
            if not table_text.strip():
                continue
            table_key = new_group(f"table{table_index}")
            add_unit(
                table_key,
                page,
                _Unit(
                    text=table_text,
                    kind="table",
                    section=active_section,
                    subsection=active_subsection,
                    policy_reference=record_policy,
                ),
            )

    chunks: list[ChunkRecord] = []
    for group in groups:
        if not group.units:
            continue
        pivot = group.units[0]
        for text in _pack_group(group.units, config):
            chunk_index = len(chunks)
            cleaned_text = text.strip()
            if not cleaned_text:
                continue
            references = _clause_references(cleaned_text)
            chunks.append(
                ChunkRecord(
                    chunk_id=_chunk_id(
                        source=source,
                        page_number=group.page_number,
                        chunk_index=chunk_index,
                        section=pivot.section,
                        policy_reference=pivot.policy_reference,
                        text=cleaned_text,
                    ),
                    text=cleaned_text,
                    source=source,
                    category=category,
                    page_number=group.page_number,
                    section=pivot.section,
                    subsection=pivot.subsection,
                    policy_reference=pivot.policy_reference,
                    clause_references=references,
                    chunk_index=chunk_index,
                    char_count=len(cleaned_text),
                )
            )
    return chunks


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def chunk_statistics(chunks: Sequence[ChunkRecord], max_chars: int) -> ChunkCorpusStats:
    if not chunks:
        return ChunkCorpusStats(
            document_count=0,
            chunk_count=0,
            total_chars=0,
            max_chunk_chars=0,
            min_chunk_chars=0,
            chunks_truncated=0,
        )
    lengths = [len(chunk.text) for chunk in chunks]
    return ChunkCorpusStats(
        document_count=len({chunk.source for chunk in chunks}),
        chunk_count=len(chunks),
        total_chars=sum(lengths),
        max_chunk_chars=max(lengths),
        min_chunk_chars=min(lengths),
        chunks_truncated=sum(1 for length in lengths if length > max_chars),
    )


def write_chunks_jsonl(chunks: Sequence[ChunkRecord], path: str | Path) -> int:
    """Atomically persist chunks, replacing prior output and de-duplicating IDs.

    Returns the number of unique chunks written. Re-running on unchanged inputs
    produces byte-identical output (no timestamps in the chunk file).
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    unique: dict[str, ChunkRecord] = {}
    for raw in chunks:
        chunk = raw if isinstance(raw, ChunkRecord) else ChunkRecord.model_validate(raw)
        unique[chunk.chunk_id] = chunk
    payload = "".join(
        json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        + "\n"
        for chunk in unique.values()
    )
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return len(unique)


def read_chunks_jsonl(path: str | Path) -> list[ChunkRecord]:
    source = Path(path)
    if not source.is_file():
        return []
    return [
        ChunkRecord.model_validate(json.loads(line))
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Inspection helper
# ---------------------------------------------------------------------------


def chunk_inspection_records(
    records: Sequence[DocumentRecord],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[ChunkRecord]:
    """Convenience wrapper with plain integer settings (used by the CLI/tests)."""

    return chunk_records(
        records,
        ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
    )


def chunk_documents(
    records_by_source: Iterable[Sequence[DocumentRecord]] | dict[str, Sequence[DocumentRecord]],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[ChunkRecord]:
    """Chunk several documents while preserving input order."""

    config = ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = (
        records_by_source.values()
        if isinstance(records_by_source, dict)
        else records_by_source
    )
    all_chunks: list[ChunkRecord] = []
    for records in documents:
        all_chunks.extend(chunk_records(records, config))
    return all_chunks


__all__ = [
    "CHUNKS_FILENAME",
    "chunk_documents",
    "chunk_inspection_records",
    "chunk_records",
    "chunk_statistics",
    "read_chunks_jsonl",
    "write_chunks_jsonl",
]
