# FinBase AI Customer Support Assistant

**Phases 1-4: Project Foundation, PDF Ingestion & Preprocessing, Dataset Validation + Section-Aware Chunking with Local Embeddings, and Persistent ChromaDB Vector Indexing.**

FinBase is an AI customer support assistant that will answer customer questions from FinBase's financial policy documents using Retrieval-Augmented Generation (RAG). **Phase 1** delivers the production-ready foundation: a FastAPI backend with a health check, CORS, validated environment configuration and consistent error handling, plus a React (Vite) landing screen that reports live backend connectivity. **Phase 2** adds a read-only PDF ingestion pipeline (PyMuPDF) that extracts, cleans and structures the FinBase policy PDFs into reviewable page records and ingestion reports. **Phase 3** validates the six supplied PDFs (Part A, overall status **PASS WITH WARNINGS**), then builds deterministic section-, FAQ- and table-aware chunks and computes local 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2`. **Phase 4** validates those persisted artifacts, reuses the existing embeddings unchanged and indexes all 1,083 chunks into a persistent local ChromaDB collection with original metadata and data-quality flags.

![FinBase landing screen showing a connected backend](docs/screenshots/backend-connected.png)

> **Phase 4 scope:** persistent vector indexing only. Chunks and embeddings are indexed into ChromaDB; there is no semantic retrieval, similarity-search endpoint, LLM integration, chat endpoint or chatbot answer logic yet. The supplied original PDFs are **not** included in this repository; they live locally and read-only in `pdfs/` at the project root (gitignored). Phase 3 defaults to `--data-dir ..\pdfs` in the commands below; `backend/data/` holds no PDFs. No sample or fake policy PDFs were created. See [Roadmap](#roadmap) for what comes next.

---

## Table of contents

- [What works in Phase 1](#what-works-in-phase-1)
- [PDF ingestion (Phase 2)](#pdf-ingestion-phase-2)
- [Dataset validation (Part A)](#dataset-validation-part-a)
- [Chunking and local embeddings (Phase 3)](#chunking-and-local-embeddings-phase-3)
- [Persistent ChromaDB indexing (Phase 4)](#persistent-chromadb-indexing-phase-4)
- [Technology stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the applications](#running-the-applications)
- [Testing](#testing)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Environment and security](#environment-and-security)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Documentation](#documentation)

---

## What works in Phase 1

- `GET /health` returns a JSON payload confirming the backend is running.
- CORS is restricted to an explicit allowlist of frontend origins.
- Configuration is read from environment variables via `python-dotenv`, kept separate from application logic and validated at startup.
- Consistent JSON error handling for HTTP errors, request validation errors and unexpected exceptions (no internal details leaked to clients).
- A React + Vite landing screen displays the project name and description.
- A **Backend connection** card calls `GET /health` using `fetch`, with the backend URL read from `VITE_API_BASE_URL` and clear loading, success and error states plus a retry button.
- Automated backend tests cover health, CORS, error handling, OpenAPI metadata and configuration loading.
- Frontend linting (ESLint) and a production build are verified.

## PDF ingestion (Phase 2)

Phase 2 extracts the six expected FinBase knowledge-base PDFs into structured page records. It does **not** call an LLM. The supplied originals are read-only in `pdfs/` at the project root; `backend/data/` stays free of PDFs.

| Expected file | Category | Topic |
| --- | --- | --- |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits & Wealth |
| `sample_2.pdf` | `payments_upi` | Payments, UPI & Refunds |
| `sample_3.pdf` | `credit_cards` | Credit Cards |
| `sample_4.pdf` | `savings_banking` | Savings & Banking |
| `sample_5.pdf` | `personal_loans` | Personal Loans |
| `sample_6.pdf` | `kyc_security` | KYC, Compliance & Security |

### Running ingestion

With the supplied PDFs in `pdfs/` at the project root, from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m app.scripts.inspect_documents --data-dir ..\pdfs
```

(`--data-dir` defaults to `backend/data/`; pass `..\pdfs` because the originals are kept at the project root.)

Optional arguments: `--data-dir PATH`, `--reports-dir PATH`, `--strict` (exit code 1 if any expected PDF is missing, fails to process or has extraction errors).

The command reads the PDFs without modifying them and writes (all gitignored, because previews contain extracted policy text):

- `backend/reports/ingestion_report.json` - machine-readable report.
- `backend/reports/ingestion_report.md` - human-readable report.
- `backend/reports/previews/<name>.preview.txt` - one readable text preview per PDF found, with page numbers, sections, flags and warnings.

The report includes expected/found/processed/missing document counts, pages per document, pages with extracted text, empty/near-empty/scanned/suspicious pages, extracted character totals, record counts, table counts, table extraction warnings, extraction errors, duplicate/broken-word flags and manual-review recommendations.

> **Current status in this workspace:** all six supplied originals are present read-only in `pdfs/` at the project root (none in `backend/data/`). Phase 2 ingestion processed all six cleanly (`found=6`, `processed=6`, 152 pages, 535,505 extracted chars, 110 tables, 0 empty/scanned pages, 0 extraction errors) and Part A validation returned **PASS WITH WARNINGS**. See [Dataset validation (Part A)](#dataset-validation-part-a) for the per-PDF results and source limitations. Synthetic PDFs are still generated only inside pytest temp directories and are never written to `backend/data/`.

### What the pipeline does

1. **Load (`app/services/document_loader.py`)** - opens each PDF safely with PyMuPDF, extracts every page one by one, keeps the one-based page number, source filename and mapped category, and records extraction statistics. Missing, corrupt, empty, encrypted and unreadable files return an explicit status instead of raising. A page that fails yields an `error` record plus an entry in `extraction_errors`; it is never silently skipped.
2. **Detect page anomalies** - flags fully empty pages, near-empty pages (fewer than 20 non-whitespace characters) and scanned-page candidates (no extractable text plus embedded images). Scanned pages are **not** OCR'd in Phase 2.
3. **Extract tables (vector-line PyMuPDF finder)** - detects bordered tables on every page. Column-header tables are rendered as `Heading: value` blocks per row; two-column label/value tables as `Label: value` lines; anything ambiguous uses positional `Column N: value` labels and is flagged `needs_manual_review` with a warning. Failed or empty tables produce an explicit marker - tables are never silently dropped.
4. **Preprocess (`app/services/preprocessing.py`)** - collapses repeated whitespace, removes excessive line breaks only for clear mid-sentence wraps, and preserves paragraphs, headings, bullets, numbered clauses, currency symbols (`₹`), percentages, dates, amounts, durations and identifiers exactly as extracted. Possible broken words from line wraps are **flagged, not rewritten**. Possible duplicate pages/lines are **flagged, not deleted or merged**.
5. **Sections (`app/services/preprocessing.py`, `app/services/metadata.py`)** - conservatively detects headings from `Section N:` and `N.N` numbering patterns plus bold/larger formatting hints, carries the most recent confidently identified heading into following pages, and leaves `section` as `null` when uncertain. `policy_reference` is populated only from an explicit labelled code containing a digit (for example `Policy Reference: FD-2024-07`).
6. **Report (`app/services/document_inspector.py`, `scripts/inspect_documents.py`)** - builds the JSON/Markdown reports and previews and lists manual-review recommendations.

Core record schema (`app/schemas/document_schema.py`): `text`, `source`, `page`, `category`, `section`, `policy_reference`, `extraction_type`, `metadata`.

### Data-integrity rules

- No financial value, rate, fee, date or policy code is invented, guessed, rounded or "corrected".
- Nothing from a table is discarded; ambiguous tables are flagged for manual review.
- Similar-looking sections are never merged or removed automatically - check the policy code and applicability manually.
- Extraction, cleaning and flagging are deterministic and separate from any future retrieval or chat logic.
- Extracted values are **not** verified against the original PDFs until a human compares them; automated tests only prove the pipeline preserves what the PDF text layer contains.

### Known limitations

- Scanned/image-only pages are flagged, not OCR'd (none were found in the supplied six PDFs).
- Table detection uses vector table borders. Borderless or unusual tables may be missed; the supplied PDFs yielded 110 tables, of which 10 are flagged for manual review.
- Section and policy-code detection are deliberately conservative; `null`/`-` means "not confidently identified", not "absent from the document".
- **Source encoding quirk:** the supplied PDFs extract amounts with a capital `I` before digits (for example `I1,00,000`) and contain **0** literal rupee signs (`₹`, U+20B9). This comes from the source PDF's ZapfDingbats glyph mapping. Extracted text and chunks preserve it verbatim; it is never rewritten or guessed.
- **Source table issues:** some cells/labels are clipped at the source (for example `I5,00,0` on `sample_4.pdf`, `I1,00,0` on `sample_5.pdf`), and 10 ambiguous tables render with positional `Column N:` labels. Compare those pages with the original PDFs before relying on the affected values.
- Large amounts of repeated boilerplate and near-duplicate content are flagged by Phase 2; nothing is deleted or merged.
- The real-PDF validation and Phase 3 chunking commands below document actual results on the supplied six PDFs.

## Dataset validation (Part A)

Before chunking, the supplied PDFs are validated read-only by `app/services/dataset_validator.py` (CLI: `python -m app.scripts.validate_dataset`). It runs on top of the Phase 2 loader/preprocessor, fingerprints each file (size, SHA-256, PDF header), checks presence/openability/encryption/corruption/page count/text/tables, detects the category from **actual page content** (not the filename), and checks topic evidence for each expected category. Missing, corrupt, empty, scanned-only, mis-mapped or extraction-failing documents return **FAIL** and block Phase 3.

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.scripts.validate_dataset --data-dir ..\pdfs
```

Outputs (gitignored):

- `backend/reports/dataset_validation.json` - complete machine-readable validation report.
- `backend/reports/dataset_validation.md` - human-readable per-PDF report with topic evidence, table warnings, truncated values and Phase 3 impact.
- `backend/reports/validation_previews/sample_1.preview.txt` ... `sample_6.preview.txt` - short text previews for manual inspection.

### Validation result on the supplied PDFs

**Overall status: PASS WITH WARNINGS** (all six present, openable, usable and content-matched; warnings need manual review but do not block chunking/embeddings).  
Location: `pdfs/sample_1.pdf` ... `pdfs/sample_6.pdf` at the project root (read-only, gitignored).

| File | Detected category (from content) | Pages | Extracted chars | Tables found / review | `I`-before-digit amounts | Topic checks | Warnings |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `sample_1.pdf` | `fixed_deposits_wealth` | 25 | 86,432 | 17 / 2 (p1, p6) | 121 | 5/5 | currency glyph, ambiguous tables, duplicates |
| `sample_2.pdf` | `payments_upi` | 25 | 85,789 | 20 / 2 (p3, p6) | 49 | 5/5 | currency glyph, ambiguous tables, duplicates |
| `sample_3.pdf` | `credit_cards` | 26 | 98,904 | 20 / 2 (p4, p6) | 145 | 5/5 | currency glyph, ambiguous tables, duplicates |
| `sample_4.pdf` | `savings_banking` | 25 | 86,766 | 22 / 4 (p2, p3, p8, p9) | 235 | 5/5 | currency glyph, ambiguous/truncated tables, duplicates |
| `sample_5.pdf` | `personal_loans` | 26 | 90,909 | 16 / 0 | 88 | 5/5 | currency glyph, truncated amount (p9), duplicates |
| `sample_6.pdf` | `kyc_security` | 25 | 86,705 | 15 / 0 | 48 | 6/6 | currency glyph, duplicates |

Totals: **6/6 found, openable and processed**, **0 missing**, **0 mis-mapped**, **152 pages / 152 with text**, **535,505 extracted chars (458,010 non-whitespace)**, **0 empty/near-empty/scanned page candidates**, **0 extraction errors**, **110 tables found and extracted**, **10 tables need manual review**, **272 duplicate findings flagged (nothing deleted)**. Per-PDF duplicate finding counts: 53 / 31 / 66 / 35 / 66 / 21.

#### Source and extraction warnings (manual review required)

1. **Currency glyph encoding defect (all 6 PDFs):** the extracted text layer has **0** literal rupee signs (`₹`, U+20B9) and **686** standalone `I` characters immediately before digits (e.g. `I1,00,000`). This originates in the supplied PDFs' ZapfDingbats glyph mapping. Values are preserved exactly as extracted; `I` is **never** silently replaced with `₹`. Chunking is unaffected because amounts remain intact inside their clause/table context, but a future query layer should handle this when matching queries typed with `₹`.
2. **Ambiguous tables (10 tables in 4 PDFs):** `sample_1.pdf` p1/p6, `sample_2.pdf` p3/p6, `sample_3.pdf` p4/p6, `sample_4.pdf` p2/p3/p8/p9. Column headings could not be reliably identified, so these tables are rendered with positional `Column N: value` labels and flagged `needs_manual_review`; no heading was guessed. `sample_4.pdf` p2/p3 even split one table across pages (header-only fragment on p2, data-only fragment on p3). Retrieve/answer confidence for these tables depends on manual comparison with the source PDFs.
3. **Truncated source amounts/labels:** 17 truncated amount-like values on `sample_4.pdf` pages 2, 3, 4, 5, 6, 7 and 8 (e.g. `I5,00,0` for Contactless Tap Daily Limit; clipped labels such as `Minimum Average Balance (MAB) Non-mainte`), and 1 on `sample_5.pdf` page 9 (`I1,00,0` in Loan Cancellation / Reversal Fee). These are clipped in the source's text layer itself; values are preserved verbatim and not repaired. A future answer layer must avoid presenting these cells as verified facts.
4. **Repeated boilerplate / near-duplicates (272 findings across all 6 PDFs):** nothing was removed or merged. Chunking isolates FAQ questions and keeps distinct policy references separate; a future retriever should add near-duplicate-aware ranking/diversity if needed.

Chunking and local embedding tests are not blocked by these warnings; the validation reports include an impact assessment table for chunking vs retrieval.

## Chunking and local embeddings (Phase 3)

Phase 3 turns the validated Phase 2 `DocumentRecord`s into deterministic retrieval-ready chunks and local embeddings. **Phase 3 itself stops at persisted chunks + embeddings**; Phase 4 (next section) indexes them into ChromaDB, while semantic retrieval, an LLM call and chat endpoints remain out of scope.

### Running Phase 3

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.scripts.build_chunks --data-dir ..\pdfs
```

Optional arguments: `--output-dir PATH` (default `PROCESSED_DATA_DIR`, i.e. `backend/data/processed/`), `--chunk-size N` (default 700), `--chunk-overlap N` (default 100), `--model NAME` (default `sentence-transformers/all-MiniLM-L6-v2`), `--batch-size N` (default 32), `--device cpu`, `--skip-embeddings` (chunks only).

Outputs under `backend/data/processed/` (all gitignored):

- `chunks.jsonl` - one JSON chunk record per line with metadata.
- `embeddings.npz` - `embeddings` (`float32`, shape `(N, 384)`) and `chunk_ids` (same order as `chunks.jsonl`).
- `embedding_manifest.json` - model name, dimension, chunk count, dtype, normalization flag and ordered chunk IDs.

Re-running on the same PDFs overwrites these files with identical chunks (deterministic IDs; verified byte-identical on rerun) so re-processing never duplicates records.

### Chunking strategy (`app/services/chunking.py`)

- **Page-grounded provenance:** each chunk comes from a single original PDF page (`page_number` is the one-based page number), and carries `source`, `category`, `section`, `subsection`, `policy_reference`, `clause_references`, `chunk_index` and `char_count`.
- **Section and subsection aware:** `Section N: ...` headings and `N.N ...` subsections start new logical groups; the active section/subsection carries across pages within that document. Front matter (title, document code, table of contents) stays separate from the first section. Missing metadata stays `null` - nothing is invented.
- **FAQ isolation:** each `Qnnn:` question starts its own group so a question's answer and `[Reference ...]` stay together and distinct FAQ answers/policy references are not mixed.
- **Tables stay isolated:** every `[Table N]` rendering is emitted in its own group (separate from narrative prose) so `Heading: value` relationships survive. Oversized tables split only on row boundaries, repeating the `[Table N]` marker; detected headings are repeated in each rendered row. Ambiguous positional `Column N:` labels and clipped values are copied verbatim.
- **Size and overlap:** small same-group blocks are packed up to `chunk_size` (default **700** characters). Within a group only, a trailing overlap of up to `chunk_overlap` (default **100**) characters is carried into the next chunk at a line/word boundary. Overlap is never applied across section, FAQ, page or table boundaries. Oversized paragraphs split at sentence, then word, boundaries (hard split only as a last resort) and still respect the limit.
- **Verbatim data:** all financial values, symbols, percentages, dates and codes remain exactly as extracted (including the source's `I1,00,000` glyph quirk); no value is rewritten, rounded or invented.

`ChunkRecord` (`app/schemas/chunk_schema.py`) fields: `chunk_id` (deterministic SHA-256-based ID from source, page, index, section, policy reference and text), `text`, `source`, `category`, `page_number`, `section`, `subsection`, `policy_reference`, `clause_references`, `chunk_index` (zero-based within the document), `char_count`.

### Verified Phase 3 results on the six PDFs

- **1,083 chunks** across 6 documents: `sample_1` 180, `sample_2` 182, `sample_3` 187, `sample_4` 180, `sample_5` 178, `sample_6` 176.
- **1,083 unique deterministic chunk IDs**; `chunk_index` contiguous per document; **0 chunks exceed 700 chars** (min 23, max 699, total 540,924 chars; median ~560).
- All 1,083 chunks carry `policy_reference`; 1,065 carry a `section`; 18 front-matter/TOC chunks correctly have `section=null`.
- 600 FAQ-leading chunks (100 FAQ questions per PDF) are isolated; 117 chunks are isolated `[Table N]` chunks covering the 110 detected tables (some longer tables split across row-boundary chunks).
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, **384 dimensions**, shape `(1083, 384)`, `float32`, unit-normalized (`norm_range=(1.0000, 1.0000)`), local CPU inference.

### Local embedding service (`app/services/embedding_service.py`)

- Default model `sentence-transformers/all-MiniLM-L6-v2` (free, runs locally; no paid API, no API key). It is loaded **lazily** on first embedding call and cached as a process-level reusable service; no download occurs at import time.
- First real run downloads the open model into the local Hugging Face cache outside the repository (already cached on subsequent runs). Inference is local; `requirements.txt` pins CPU-only PyTorch (`torch==2.16.0+cpu` via PyTorch's CPU index) and `sentence-transformers==6.3.0`.
- `EmbeddingService.embed_texts()` validates inputs (non-empty sequence of non-blank strings), batches inference (`embedding_batch_size`, default 32), checks output shape/dimension/finiteness/unit norms, and raises clear `EmbeddingInputError` / `EmbeddingError` exceptions instead of returning fake or zero vectors. Helpers `write_embeddings()` / `read_embeddings()` persist and verify `embeddings.npz` + manifest atomically.
- Unit tests use a deterministic in-process fake model (no network/download); the real-corpus integration test uses the actual six PDFs and checks persisted embeddings.

### Verification commands

```powershell
cd backend
# 1) Validate the supplied PDFs (read-only)
.\.venv\Scripts\python.exe -m app.scripts.validate_dataset --data-dir ..\pdfs
# 2) Build deterministic chunks and local embeddings
.\.venv\Scripts\python.exe -m app.scripts.build_chunks --data-dir ..\pdfs
# 3) Chunk-only rerun (fast idempotency check; leaves embeddings intact)
.\.venv\Scripts\python.exe -m app.scripts.build_chunks --data-dir ..\pdfs --skip-embeddings
# 4) Full test suite (includes real-corpus integration test when pdfs/ + processed artifacts exist)
.\.venv\Scripts\python.exe -m pytest
```

Quick inspection of the generated artifacts:

```powershell
@'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from app.services.chunking import read_chunks_jsonl
from app.services.embedding_service import read_embeddings
chunks = read_chunks_jsonl(Path("data/processed/chunks.jsonl"))
embeddings, ids, manifest = read_embeddings(Path("data/processed"))
print("chunks:", len(chunks), "unique IDs:", len({c.chunk_id for c in chunks}))
print("max chars:", max(c.char_count for c in chunks), "sources:", sorted({c.source for c in chunks}))
print("embeddings:", embeddings.shape, embeddings.dtype, "manifest dimension:", manifest["dimension"])
print(json.dumps(chunks[0].model_dump(), ensure_ascii=False, indent=2)[:1200])
'@ | .\.venv\Scripts\python.exe -
```

## Persistent ChromaDB indexing (Phase 4)

Phase 4 loads the existing Phase 3 artifacts (`chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json`) and the Part A `dataset_validation.json` report, validates their alignment, and stores every chunk, its original metadata, its existing embedding vector and derived data-quality flags in a persistent local ChromaDB collection. **Embeddings are not regenerated, no embedding model is loaded, no PDF or Phase 3 artifact is modified, and no retrieval, LLM or chat code exists yet.**

### Why ChromaDB and how it is pinned

- **ChromaDB `1.5.9`** is pinned in `backend/requirements.txt`. It runs as an embedded, local `PersistentClient` - no database server, Docker container, paid service or API key - and persists a SQLite catalog plus an HNSW vector index under `backend/data/chroma_db/`.
- Embeddings are indexed in the configured **cosine** distance space and stay in the local database, ready for future metadata-filtered similarity search without leaving the repository's offline, free-tooling setup.
- **`grpcio==1.76.0`** is pinned alongside ChromaDB. It is a transitive dependency whose default `1.86.1` release fails to import on this Windows host because an Application Control policy blocks its `cygrpc` DLL; `1.76.0` loads cleanly and satisfies ChromaDB's `grpcio>=1.58.0` requirement. `pip check` reports no broken requirements. The other Phase 1-3 pins (Python 3.13.14, NumPy 2.5.5, Pydantic 2.14.4) were left unchanged.

### Running Phase 4

From `backend/`, with the Phase 3 artifacts already built:

```powershell
# 1) Create or synchronise the persistent index (idempotent)
.\.venv\Scripts\python.exe -m app.scripts.index_documents
# 2) Inspect persisted collection statistics (read-only)
.\.venv\Scripts\python.exe -m app.scripts.index_documents --stats
# 3) Check that the index still matches the current source inputs (read-only)
.\.venv\Scripts\python.exe -m app.scripts.index_documents --check
# 4) Full verification, including reopening the database from disk
.\.venv\Scripts\python.exe -m app.scripts.verify_vector_db --expected-count 1083
# Optional: machine-readable verification report
.\.venv\Scripts\python.exe -m app.scripts.verify_vector_db --expected-count 1083 --json --output reports\phase4_vector_db_verification.json
# Explicit, destructive repair: delete and recreate ONLY the configured collection first
.\.venv\Scripts\python.exe -m app.scripts.index_documents --rebuild
```

Index defaults come from settings: processed inputs `backend/data/processed/`, database `backend/data/chroma_db/`, collection `finbase_policy_chunks`, validation report `backend/reports/dataset_validation.json`, model `sentence-transformers/all-MiniLM-L6-v2`, dimension `384`, batch size `100`. Every path/collection/model/dimension can be overridden with `--processed-dir`, `--db-dir`, `--collection`, `--validation-report`, `--model`, `--dimension` and `--batch-size`. `--rebuild` cannot be combined with `--stats` or `--check` (exit code 2). Exit code 0 means success/pass, 1 means validation/index/verification failure, and 2 means invalid CLI options.

### Input validation before any write

`app/services/vector_store.py::load_index_inputs()` stops indexing with a clear `VectorStoreInputError` (and the CLI exits 1 without creating the database) when:

- `chunks.jsonl`, `embeddings.npz` or `embedding_manifest.json` is missing, unreadable or malformed, or the chunks file is empty;
- chunk IDs are duplicated, `char_count` does not match the text, or the manifest does not describe the expected files/count/dimension/model;
- the embedding row count differs from the chunk count, its `chunk_ids` order differs from the chunks/manifest, its dimension is not the configured 384, or it fails the existing finite/unit-normalised embedding validation (`1,083 x 384`, `float32` for the real corpus);
- the Part A validation report is missing/malformed, has overall status `FAIL`, or does not cover every chunk source.

The model identity must match both the manifest and configured expected model. Embeddings are loaded from `embeddings.npz`; no model is instantiated or downloaded.

### Stored documents, metadata and data-quality flags

- **Document:** each chunk's original `text` is stored verbatim as the ChromaDB document. Financial values are never rewritten; the source's `I1,00,000`-style currency glyph quirk is preserved exactly (no silent `I` to `₹` conversion).
- **Embedding:** each row of `embeddings.npz` is associated with its deterministic Phase 3 `chunk_id` and stored unchanged. ChromaDB returns embeddings as float64; verification compares them back to the float32 source with `1e-6` absolute tolerance.
- **Metadata:** ChromaDB only accepts flat scalar metadata values and rejects `None`/lists, so nullable and array fields are encoded without inventing values:

| Field(s) | Representation |
| --- | --- |
| `chunk_id`, `source`, `page_number`, `chunk_index`, `char_count` | Original values. `chunk_id` is also the ChromaDB record ID, so upserts are deterministic. |
| `category`, `section`, `subsection`, `policy_reference` | Stored only when not `null`. When absent, the key is omitted; `has_category` / `has_section` / `has_subsection` / `has_policy_reference` are `false`, and `null_metadata_fields` is a JSON array of absent field names. |
| `clause_references` | JSON-encoded array string, plus integer `clause_reference_count`. |
| `content_type` | Syntactic classification: `table` when the text starts with `[Table N]`, `faq` when it starts with `Q<digits>:`, `front_matter` when `section` is absent and it is neither table nor FAQ, otherwise `narrative`. |
| `data_quality_flags` | Sorted JSON-encoded array of flag names derived from the validation report, plus integer `data_quality_flag_count`. |
| `needs_manual_review` | Boolean: `true` exactly when `data_quality_flags` is non-empty. |
| `source_validation_status` | Document-level `status` from the Part A report (`warning` for all six supplied PDFs). |

Data-quality flags come only from actual findings in `backend/reports/dataset_validation.json`:

| Flag | Mapping rule | Real corpus chunks |
| --- | --- | ---: |
| `ambiguous_table` | Chunk starts with `[Table N]` and its `(source, page_number, table index N)` matches a report table marked `needs_manual_review` or `extraction_failed`. | 11 |
| `truncated_amount` | Same source and page; text contains the exact clipped `value` from the report's `truncated_amount_matches`, with a non-alphanumeric boundary before it and not followed by another digit. | 18 |
| `currency_glyph_encoding` | The document's report `currency_encoding.defect_detected` is `true` and the chunk text contains a standalone `I` immediately before a digit (`(?<![A-Za-z0-9])I(?=\d)`). | 365 |
| `suspicious_text_page` | `page_number` appears in the document's report `suspicious_pages`. | 82 |

**Mapping limitations (intentional):** these are deterministic text/location heuristics, not semantic judgements. `truncated_amount` requires the exact reported clipped value on the same page; other clipped cells not listed in the report are not flagged, and a chunk containing the complete `I5,00,000` is deliberately **not** flagged just because the clipped prefix `I5,00,0` is a substring (the boundary guard avoids that false positive). `ambiguous_table` only recognizes chunks whose text begins with the `[Table N]` marker at the flagged page/index; prose mentioning a table is not flagged. `suspicious_text_page` is page-level, so every chunk on a suspicious page inherits it, including adjacent narrative. A chunk can carry several flags: in the real corpus, flag counts total 476 across **413 flagged chunks** (`needs_manual_review=true`; 670 chunks are clean). `source_validation_status=warning` on all 1,083 records reflects the document-level report status, not per-chunk severity - use `needs_manual_review` for chunk-level review.

### Idempotent indexing, persistence and rebuilds

- **Create/sync:** a missing collection is created with cosine space and indexed in batches (default 100; 11 batches for 1,083 chunks). Existing collection metadata must match the expected schema/model/dimension; an incompatible pre-existing collection is refused with a clear error rather than silently overwritten.
- **Fingerprint and no-op reruns:** the source fingerprint is a SHA-256 over schema version, model, dimension, chunk count, ordered chunk IDs/texts, canonical metadata and float32 embedding rows. If records, metadata and collection metadata already match, the run reports `status=unchanged`, `upserted=0`, `batches=0` and performs no writes.
- **Changed source:** each current record is upserted under its deterministic chunk ID (batched), IDs in the collection that are no longer in the source are deleted, and collection metadata is refreshed (`status=updated`). The whole collection is never deleted for a normal sync.
- **Collection metadata:** `index_schema_version=1`, `embedding_model`, `embedding_dimension`, `chunk_count`, `source_fingerprint`, `validation_status` and `distance_space="cosine"`.
- **Persistence:** the database is a directory on disk (`chroma.sqlite3` plus ChromaDB's HNSW segment files). Verification clears ChromaDB's in-process client cache, reopens the database from disk and compares records, IDs, metadata and vectors with the source to prove persistence.
- **Explicit rebuild:** `--rebuild` deletes and recreates **only the configured collection** before re-indexing (if it does not exist yet, it is simply created and `rebuilt=false`). Other collections in the same database, the original PDFs and the Phase 3 artifacts are untouched. ChromaDB may leave superseded HNSW segment directories inside the database directory after a rebuild; only segments referenced by the live collection are queried, and those internals should not be edited by hand.

### Verified Phase 4 results on the real corpus

- **1,083 records / 1,083 unique chunk IDs** in collection `finbase_policy_chunks` at `backend/data/chroma_db/`; embedding dimension **384**, cosine space, model `sentence-transformers/all-MiniLM-L6-v2`; source fingerprint `0fd4ee5966ad6ce6577a9e700b0a0ed7dcaa99f4e27fb4877a36f0971afbc85d`.
- Source distribution: `sample_1.pdf` 180, `sample_2.pdf` 182, `sample_3.pdf` 187, `sample_4.pdf` 180, `sample_5.pdf` 178, `sample_6.pdf` 176.
- Content types: `faq` 600, `front_matter` 18, `narrative` 348, `table` 117.
- Absent nullable metadata: `section` 18, `subsection` 1,065, `category` 0, `policy_reference` 0. Total indexed document characters: 540,924 (identical to the Phase 3 total).
- Data-quality flags: `ambiguous_table` 11, `currency_glyph_encoding` 365, `suspicious_text_page` 82, `truncated_amount` 18; 413 chunks flagged `needs_manual_review`, 670 clean.
- Rerunning `index_documents` returned `status=unchanged` with zero upserts/batches. `verify_vector_db --expected-count 1083` passed all **15 standard checks** (database initialized, collection exists/name, record count, unique IDs, ID agreement, embedding dimension/values, embeddings/documents/metadata match source, source distribution, data-quality flags, fingerprint, persistence after reopen) plus `expected_record_count` (**16/16 PASS**). A full `--rebuild` recreated only the configured collection and passed verification again; the original Phase 3 file hashes and `dataset_validation.json` hash were unchanged after all indexing/rebuild runs.
- Full backend test suite after Phase 4: **214 passed** (~67 s), including 72 new ChromaDB tests using temporary databases and one real-corpus test that indexes the 1,083 chunks into a temporary database.

## Technology stack

| Layer | Technology | Version / notes |
| --- | --- | --- |
| Backend language | Python | 3.11+ required; verified on 3.13.14 |
| Web framework | FastAPI | 0.168.4 (pinned) |
| ASGI server | Uvicorn (`[standard]`) | 0.58.0 (pinned) |
| Validation / schemas | Pydantic | 2.14.4 (pinned) |
| Environment loading | python-dotenv | 1.2.4 (pinned) |
| PDF extraction (Phase 2) | PyMuPDF | 1.28.2 (pinned) - text, formatting hints and vector-line tables; installs standalone without the heavy layout/onnxruntime extras of the 2.x line |
| Chunking (Phase 3) | Python standard library | Deterministic section/FAQ/table-aware chunker (`app/services/chunking.py`); 700-char chunks with 100-char bounded overlap |
| Embeddings (Phase 3) | Sentence Transformers + PyTorch (CPU) + NumPy | sentence-transformers 6.3.0, torch 2.16.0+cpu (PyTorch CPU index), numpy 2.5.5 (all pinned); local `sentence-transformers/all-MiniLM-L6-v2`, 384-dim, normalized; free, no paid API |
| Vector store (Phase 4) | ChromaDB (embedded `PersistentClient`) + grpcio | chromadb 1.5.9 (pinned, local persistence under `backend/data/chroma_db/`); grpcio 1.76.0 pinned because 1.86.1's `cygrpc` DLL is blocked by Application Control on this Windows host; cosine HNSW index, no server/Docker/API key |
| Duplicate-similarity support | RapidFuzz | 3.14.3 (pinned) with pure-difflib fallback; Phase 2 duplicate flags only |
| Backend testing | Pytest + HTTPX | 9.2.0 / 0.29.0 (pinned); HTTPX powers FastAPI's `TestClient` |
| Frontend library | React | 19.3.x |
| Frontend build tool | Vite | 8.4.x |
| Frontend language | JavaScript (JSX) | ES modules |
| Styling | Plain CSS | No UI framework |
| Frontend linting (dev) | ESLint + React Hooks / Refresh plugins | ESLint 10.17.x |
| Runtime versions tested | Node.js 24.17.0, npm 11.13.0 | Node 20.19+ or 22.12+ recommended for Vite 8 |

**Planned for later phases (not installed, not implemented):**

- Semantic similarity retrieval over the indexed collection, reranking, LangChain utilities where useful, a configurable LLM provider (selected in a later phase), chat/retrieval APIs and evaluation tooling

The project uses free and open-source tools only and **does not use Docker**. Phases 3-4 embeddings/indexing run locally with the free open model `sentence-transformers/all-MiniLM-L6-v2` and an embedded ChromaDB database; no paid API is used.

## Prerequisites

- **Python 3.11 or newer** with `pip` and `venv`
- **Node.js 20.19+ or 22.12+** with `npm`
- A modern browser (Chrome, Edge, Firefox)
- No Docker, database server, GPU or API key is required for Phases 1-4. The first Phase 3 embedding run downloads the open `all-MiniLM-L6-v2` model into the local Hugging Face cache unless it is already cached; inference runs on CPU. Phase 4 reuses the persisted Phase 3 embeddings and needs no model download or network access.

## Installation

Run all commands from the project root (`finbase-customer-support-assistant/`).

### 1. Backend setup

**Windows (PowerShell):**

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Frontend setup

```powershell
cd frontend
npm install
Copy-Item .env.example .env    # macOS/Linux: cp .env.example .env
```

> **Windows PowerShell note:** if you see `npm.ps1 cannot be loaded because running scripts is disabled on this system`, use `npm.cmd` (for example `npm.cmd install`, `npm.cmd run dev`) or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. The same policy can block `.venv\Scripts\Activate.ps1`; the commands in this README call `.venv\Scripts\python.exe` directly, so activation is optional.

## Configuration

Real `.env` files are **gitignored** and must never be committed. Commit only the `.env.example` templates.

### Backend (`backend/.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `FinBase AI Customer Support Assistant API` | API title shown in docs/OpenAPI and the health payload |
| `APP_VERSION` | `0.1.0` | API version |
| `APP_ENVIRONMENT` | `development` | Environment label returned by `/health` |
| `APP_DEBUG` | `false` | Enables debug logging and FastAPI debug mode |
| `APP_HOST` | `127.0.0.1` | Host used by `python -m app` |
| `APP_PORT` | `8000` | Port used by `python -m app`; also update `VITE_API_BASE_URL` if changed |
| `CORS_ORIGINS` | `http://localhost:5555,http://127.0.0.1:5555` | Comma-separated allowlist of frontend origins |
| `CHUNK_SIZE` | `700` | Phase 3 maximum characters per chunk (100-8000) |
| `CHUNK_OVERLAP` | `100` | Phase 3 overlap characters within a section/FAQ group; must be smaller than `CHUNK_SIZE` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Sentence Transformer model name/path (free, cached locally) |
| `EMBEDDING_DIMENSION` | `384` | Expected embedding dimension; model output is validated against it |
| `EMBEDDING_BATCH_SIZE` | `32` | Embedding batch size (1-1024) |
| `EMBEDDING_DEVICE` | `cpu` | Torch device for local inference |
| `EMBEDDING_CPU_THREADS` | `1` | CPU threads for torch/OpenMP/MKL embedding inference (1-64); lower values reduce per-thread memory on small containers |
| `EMBEDDING_PRELOAD` | `false` | When `true`, load the embedding model and open the existing ChromaDB collection once during startup instead of on the first request |
| `PROCESSED_DATA_DIR` | `data/processed` | Output directory for `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json` (relative paths resolve against `backend/`; gitignored) |
| `CHROMA_DB_DIR` | `data/chroma_db` | Phase 4 persistent ChromaDB database directory (resolved against `backend/`; kept outside the PDF directory; gitignored) |
| `CHROMA_COLLECTION_NAME` | `finbase_policy_chunks` | Phase 4 ChromaDB collection name: 3-512 chars from `[A-Za-z0-9._-]`, alphanumeric start/end, no `..`, not an IPv4 address |
| `RETRIEVAL_TOP_K` | `5` | Phase 5 maximum ranked chunks returned per retrieval request (1-20) |
| `RETRIEVAL_MIN_RELEVANCE` | `0.35` | Phase 5 retrieval floor (`relevance_score = 1 - cosine_distance`); candidates below it are not returned (0.0-1.0) |
| `RETRIEVAL_MAX_DISTANCE` | unset | Optional absolute cosine-distance cap (`0.0-2.0`); effective cap is the smaller of this and `1 - RETRIEVAL_MIN_RELEVANCE` |
| `RETRIEVAL_CANDIDATE_POOL_SIZE` | `20` | Candidate pool queried before ranking/deduplication (1-100, at least `RETRIEVAL_TOP_K`) |
| `RETRIEVAL_FLAGGED_PENALTY` | `0.02` | Ranking penalty applied to chunks with data-quality warnings (0.0-1.0) |
| `RETRIEVAL_DUPLICATE_THRESHOLD` | `0.92` | Similarity threshold used to collapse repeated FAQ/boilerplate variants (0.5-1.0) |
| `ANSWER_MIN_RELEVANCE` | `0.45` | Phase 6 answer evidence relevance threshold (0.0-1.0); must be greater than or equal to `RETRIEVAL_MIN_RELEVANCE` |
| `LLM_PROVIDER` | `none` | Phase 6 provider: `none`, `openai_compatible`, or `ollama` |
| `LLM_MODEL` | empty | Required when a real LLM provider is enabled |
| `LLM_API_KEY` | empty | Provider API key (never commit real secrets) |
| `LLM_BASE_URL` | empty | Required base URL for `openai_compatible`; optional override for `ollama` |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (0.0-2.0) |
| `LLM_MAX_TOKENS` | `700` | Maximum generated tokens (1-4096) |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Provider request timeout in seconds (1-120) |

How loading works (`backend/app/config.py`):

1. python-dotenv loads `backend/.env` **without overriding** variables already set in the process environment, so shell/CI/deployment values win.
2. Values are validated (port range, booleans, comma-separated origins, numeric chunk/embedding bounds, non-blank model/device, valid collection name/directory) and stored in a frozen `Settings` dataclass. All Phase 3 and Phase 4 variables have defaults, so existing `.env` files keep working.
3. Invalid values fail fast at startup with a clear message (for example `CHROMA_COLLECTION_NAME must be ...`).

### Frontend (`frontend/.env`)

| Variable | Example | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL of the FastAPI backend; the app calls `${VITE_API_BASE_URL}/health` |

Only `VITE_`-prefixed variables are exposed to the browser by Vite. If the variable is missing, the UI shows a configuration error instead of guessing a URL. **Restart the Vite dev server after changing `.env`.**

## Running the applications

Open two terminals from the project root.

### Terminal 1 - backend

**Windows:**

```powershell
cd backend
.\.venv\Scripts\python.exe -m app --reload
```

**macOS / Linux (virtual environment activated):**

```bash
cd backend
python -m app --reload
```

`python -m app` is a small Uvicorn runner (`backend/app/__main__.py`) that reads `APP_HOST` and `APP_PORT` from configuration. `--reload` restarts on code changes and is for development only.

Once running:

- API base URL: <http://127.0.0.1:8000>
- Health check: <http://127.0.0.1:8000/health>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

Prefer raw Uvicorn? This works too, but then `--host`/`--port` must match your `.env`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 - frontend

```powershell
cd frontend
npm run dev
```

(On PowerShell with script execution disabled, use `npm.cmd run dev`.)

Open <http://localhost:5555>. The landing screen loads and the **Backend connection** card should settle on **Connected** and show the service name, version, environment and endpoint returned by `/health`.

If the backend is not running, the card shows **Unavailable** with a readable error and a **Retry connection** button. Start the backend and press retry.

| Connected | Unavailable |
| --- | --- |
| ![Connected state](docs/screenshots/backend-connected.png) | ![Unavailable state](docs/screenshots/backend-unavailable.png) |

### If port 8000 or 5555 is already in use

Vite is configured with `strictPort: true`, so it fails clearly instead of silently moving to a port the backend CORS allowlist would reject. To run on different ports:

1. In `backend/.env`, set `APP_PORT` (for example `8010`).
2. In the same file, set `CORS_ORIGINS` to the frontend origin(s) you will use (for example `http://localhost:5180,http://127.0.0.1:5180`). Include the exact scheme, host and port.
3. In `frontend/.env`, set `VITE_API_BASE_URL=http://127.0.0.1:8010`.
4. Start the backend normally (`python -m app --reload`); it listens on `APP_PORT`.
5. Start the frontend with the matching port: `npm run dev -- --port 5180 --strictPort`.
6. Open <http://localhost:5180>.

To find what is holding a port on Windows:

```powershell
Get-NetTCPConnection -LocalPort 8000 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess
Get-Process -Id <OwningProcess>
```

## Testing

### Backend automated tests (Pytest)

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

Expected result: **214 passed** (~67 s) with the supplied PDFs and generated Phase 3 artifacts present (`pdfs/` + `backend/data/processed/`). The real-corpus integration tests are skipped automatically when those inputs are absent, and all other tests run offline. The suite includes Phase 4 tests that create ChromaDB databases only in pytest temporary directories; they do not touch `backend/data/chroma_db/`.

- `tests/test_health.py`: health payload, JSON content type, CORS for allowed origin, CORS preflight, rejection of unconfigured origins, JSON 404, OpenAPI metadata, and generic JSON 500 without leaking exception details.
- `tests/test_config.py`: defaults, `.env` loading, process-environment precedence, blank-value fallbacks, validation errors for invalid port/boolean values, Phase 3 chunk/embedding settings, and Phase 4 ChromaDB settings (`CHROMA_DB_DIR`, `CHROMA_COLLECTION_NAME` defaults, dotenv/relative paths, blank fallbacks and invalid collection names).
- `tests/test_document_loader.py`: valid extraction, one-based page-number preservation, source filename preservation, category mapping, empty/near-empty/scanned page detection, invalid/corrupt/empty/encrypted/unreadable PDF handling, table header and label/value extraction, ambiguous-table flagging, table detection failure recording, and inspection-report/preview/CLI output.
- `tests/test_preprocessing.py`: whitespace cleanup, paragraph/bullet/numbered-clause separation, heading detection and section carry-over, preservation of currency (`₹`), percentages, amounts, dates, durations and identifiers, broken-word flagging without rewriting, table rendering, policy-reference extraction, and duplicate flagging without deletion.
- `tests/test_dataset_validator.py`: content-based category detection (filename-independent), failure on missing/empty documents, and PASS WITH WARNINGS behaviour for source currency-glyph/table warnings.
- `tests/test_chunking.py`: normal section/subsection/FAQ chunking, page and metadata preservation, missing-metadata non-invention, verbatim financial symbols/values, long-section and oversized-paragraph splitting, bounded overlap, zero-overlap config, table row-boundary splitting and positional-label preservation, empty content, deterministic/idempotent persistence, batched embeddings, invalid input/config/output handling, dimension mismatch, singleton caching, and embedding persistence validation. Also includes one integration test against all six supplied PDFs (checks chunk limits, IDs, categories, pages, preserved `I`-prefix values, table isolation and persisted 384-dim embeddings when present).
- `tests/test_vector_store.py`: 72 Phase 4 tests covering input alignment/validation (missing/invalid/empty files, duplicate IDs, `char_count`, embedding order/dimension/NaN/inf/unit norms, manifest mismatch, FAIL/malformed/partial validation reports), metadata preservation and ChromaDB-compatible null/array encoding, exact data-quality flag mapping and boundary cases, fingerprints, read-only missing-store behavior, batch creation, idempotent no-op reruns, changed-source upserts and stale-record deletion, persistence after reopening, tamper/missing-record detection and repair, explicit rebuild isolation, config/argument validation, both CLI scripts (modes, exit codes, JSON/output reports), and one real-corpus test indexing all 1,083 chunks into a temporary ChromaDB database (expects dimension 384, the source distribution, content types and flag counts). No embedding model is loaded or downloaded, and no test deletes ChromaDB files mid-process on Windows.

The unit tests use isolated `Settings` instances and temporary `.env`/PDF/ChromaDB files in pytest's `tmp_path`, so your local `backend/.env`, `backend/data/` databases, `backend/reports/` output and reference PDFs do not affect them. Phase 2 and chunking unit tests use small synthetic PDFs/text created only at test time; they are not FinBase policy content and never replace the real PDFs. The real-corpus integration tests read the supplied PDFs/processed artifacts read-only and index the real corpus only into temporary databases; `backend/data/chroma_db/` is created by the Phase 4 CLI, not by pytest.

### Frontend checks

```powershell
cd frontend
npm run lint
npm run build
```

- `lint` runs ESLint (including React Hooks rules).
- `build` produces a production bundle in `frontend/dist/` (generated, gitignored).

### End-to-end verification (manual)

Phase 1 does not add a frontend unit-test runner; connectivity was verified with a real browser and HTTP checks:

1. Start the backend, then the frontend.
2. Open the frontend and confirm the card shows **Connected** and the `/health` details.
3. Stop the backend, reload the page and confirm **Unavailable** appears with an explanatory message and a retry button.
4. Restart the backend, click **Retry connection** and confirm **Connected** returns.

## API reference

Phase 1 exposes one application endpoint. Full details and schemas are in [`docs/api.md`](docs/api.md) and the interactive docs at `/docs`.

### `GET /health`

**Response `200 OK`** (`application/json`):

```json
{
  "status": "ok",
  "service": "FinBase AI Customer Support Assistant API",
  "version": "0.1.0",
  "environment": "development",
  "message": "FinBase backend is running."
}
```

**Error responses** use a consistent envelope:

```json
{ "detail": "Not Found" }
```

```json
{ "detail": "An unexpected internal server error occurred." }
```

Unexpected exception details are logged on the server only.


## Retrieval API (Phase 5)

`POST /api/retrieval/search` performs semantic retrieval over the existing persistent ChromaDB collection. It returns cited policy evidence only (no LLM answer, no chat memory).

Request:

```json
{
  "question": "What is the interest rate for a senior citizen on a 1-year fixed deposit?",
  "top_k": 5,
  "source": "sample_1.pdf",
  "category": "fixed_deposits_wealth"
}
```

`source` and `category` are optional exact filters. The endpoint validates empty/invalid input and returns safe errors (no stack traces) when the index is unavailable.

Response shape (summary):

```json
{
  "original_query": "...",
  "prepared_query": "...",
  "expanded_queries": [],
  "relevant_evidence_found": true,
  "has_quality_warnings": false,
  "only_uncertain_evidence": false,
  "evidence_status": "clean_evidence",
  "uncertainty_notice": null,
  "duplicates_collapsed": 0,
  "retrieval_config": {
    "top_k": 5,
    "min_relevance": 0.35,
    "effective_max_distance": 0.65,
    "distance_space": "cosine",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "results": [
    {
      "rank": 1,
      "chunk_id": "chk_...",
      "text": "original chunk text...",
      "source": "sample_1.pdf",
      "category": "fixed_deposits_wealth",
      "page_number": 11,
      "section": "3. FAQ",
      "policy_reference": "FINBASE-WLTH-001",
      "data_quality_flags": [],
      "needs_manual_review": false,
      "distance": 0.18,
      "relevance_score": 0.82,
      "ranking_score": 0.82,
      "is_reliable_for_exact_amount": true,
      "citation": "sample_1.pdf, page 11 | section: 3. FAQ | policy ref: FINBASE-WLTH-001"
    }
  ]
}
```

Notes:
- `distance` is ChromaDB cosine distance (`0` identical, `2` opposite). `relevance_score` is `1 - distance`; it is a ranking signal, not a confidence score and not factual correctness.
- Chunks keep original text and metadata; no `I`->`₹` rewriting is performed.
- Flagged evidence (`truncated_amount`, `ambiguous_table`, `currency_glyph_encoding`, `suspicious_text_page`) is returned with warnings and `is_reliable_for_exact_amount=false` (conservative metadata guard).
- No-evidence responses return `relevant_evidence_found=false` and an explicit notice; the system must not guess.
- Deterministic query expansion adds extra variants for fixed-deposit features/benefits, UPI missing-credit, and card loss/fraud intents. The original normalized question is always preserved as `prepared_query` and embedded first; additional variants are listed in `expanded_queries`. Matches from all variants are merged by `chunk_id` (best relevance kept), then ranked, filtered, deduplicated so repeated FAQ variants do not crowd out distinct policy sections, and domain-filtered so expansion vocabulary cannot pull in unrelated policy areas.
- **Threshold policy:** `RETRIEVAL_MIN_RELEVANCE` (default `0.35`) is the retrieval floor for returning candidates. `ANSWER_MIN_RELEVANCE` (default `0.45`, validated to be `>= RETRIEVAL_MIN_RELEVANCE`) is the answer-evidence threshold: supporting evidence must meet it before an answer is generated. Chunks between the two thresholds remain visible as retrieval context but cannot authorize an answer alone. Neither threshold is silently lowered.
- Chunks that are only headings/front matter, question-only FAQ stubs, or orphan lead-in fragments remain retrievable for context/transparency but are classified as non-supporting evidence; they are excluded from prompt answer evidence and can never satisfy or validate a citation.

Example curl:

```bash
curl -X POST http://127.0.0.1:8000/api/retrieval/search \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the minimum balance for a FinBase Digital Savings Account?","top_k":3}'
```

## Chat Answer API (Phase 6)

`POST /api/chat/ask` returns one grounded answer for one question (no conversation memory).

- Retrieves evidence via existing Phase 5 retrieval service.
- Assesses evidence quality against supporting evidence that actually meets `ANSWER_MIN_RELEVANCE` (not an unrelated lower-ranked chunk), while keeping conservative abstention for exact-amount questions whose only supporting evidence has data-quality warnings.
- Builds a constrained prompt with retrieved supporting chunks only (headings/front matter/question-only FAQ/orphan lead-ins are excluded as answer evidence).
- Calls configured LLM provider (disabled by default; no paid API calls in tests/default config).
- Validates every citation against the currently retrieved chunks: the `chunk_id` must exist exactly, the quote must match the cited chunk (tolerating harmless whitespace/newline/quotation/markdown differences and comparing `I`/`₹` equivalently while displaying original source text), and the citation cannot rely on a heading/question-only/orphan fragment.
- Allows at most one bounded citation-repair attempt using only the currently retrieved chunks and exact IDs. Failures return a safe structured diagnostic (`reason_code`, `stage`, `repair_attempted`) without exposing prompts, secrets, or raw model output.
- Computes final warning/evidence status from cited evidence, blocks unexplained LLM downgrades from `answered` to `partially_answered` on clean evidence, and abstains on no-evidence, insufficient/uncertain exact-amount evidence, conflicting evidence, or provider unavailability.

Example request:

```json
{"question":"When will my failed UPI refund be credited?","top_k":5}
```

Example response fields: `answer`, `answer_status`, `evidence_status`, `citations[]`, `has_conflicting_evidence`, `has_quality_warnings`, `abstained`, `disclaimer`, `provider`, `model`, `retrieval`.

Run Phase 6 tests:

```powershell
cd backend
$env:PYTHONPATH='.'
.venv\Scripts\python.exe -m pytest tests/test_answer_generation.py -q
```
## Project structure

```text
finbase-customer-support-assistant/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── __main__.py          # `python -m app` Uvicorn runner (APP_HOST / APP_PORT)
│   │   ├── config.py            # Environment-driven Settings via python-dotenv (Phases 1, 3 & 4)
│   │   ├── main.py              # FastAPI app factory, CORS, exception handlers, lifespan
│   │   ├── evaluation/
│   │   │   └── __init__.py      # Placeholder for the future evaluation harness
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   └── health.py        # GET /health router
│   │   ├── scripts/
│   │   │   └── __init__.py       # Lets `python -m app.scripts.*` resolve to `backend/scripts/`
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── chunk_schema.py  # Phase 3 ChunkConfig/ChunkRecord/EmbeddingManifest models
│   │   │   ├── common.py        # ErrorResponse
│   │   │   ├── document_schema.py  # Phase 2 document/table/heading/duplicate Pydantic models
│   │   │   ├── health.py        # HealthResponse
│   │   │   └── vector_store_schema.py  # Phase 4 index/stats/consistency/verification result models
│   │   └── services/
│   │       ├── __init__.py      # Service exports
│   │       ├── metadata.py      # Expected documents, category mapping, policy-code extraction
│   │       ├── document_loader.py      # Safe PyMuPDF loader, tables, scanned/empty page detection
│   │       ├── preprocessing.py        # Cleaning, headings/sections, table rendering, flags
│   │       ├── document_inspector.py   # Ingestion report (JSON/Markdown) and previews
│   │       ├── dataset_validator.py    # Part A dataset validation reports/previews
│   │       ├── chunking.py             # Phase 3 section/FAQ/table-aware deterministic chunker
│   │       ├── embedding_service.py    # Local all-MiniLM-L6-v2 wrapper, validation, persistence
│   │       └── vector_store.py         # Phase 4 ChromaDB indexing, metadata/quality mapping, verification
│   ├── scripts/
│   │   ├── build_chunks.py      # `python -m app.scripts.build_chunks` (chunks + embeddings)
│   │   ├── index_documents.py   # `python -m app.scripts.index_documents` (Phase 4 index/stats/check/rebuild)
│   │   ├── inspect_documents.py # `python -m app.scripts.inspect_documents`
│   │   ├── validate_dataset.py  # `python -m app.scripts.validate_dataset` (Part A)
│   │   └── verify_vector_db.py  # `python -m app.scripts.verify_vector_db` (Phase 4 15-check verification)
│   ├── data/
│   │   ├── .gitkeep             # No PDFs kept here (originals live in ../pdfs, gitignored)
│   │   ├── chroma_db/           # Generated Phase 4 ChromaDB store (gitignored, not in repo)
│   │   └── processed/           # Generated chunks/embeddings/manifest (gitignored)
│   ├── reports/                 # Generated reports/previews + phase4_vector_db_verification.json (gitignored)
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_chunking.py             # Phase 3 chunking, embedding and real-corpus integration tests
│   │   ├── test_config.py
│   │   ├── test_dataset_validator.py    # Part A validation logic tests
│   │   ├── test_document_loader.py      # Phase 2 loader + inspection tests (synthetic temp PDFs)
│   │   ├── test_health.py
│   │   ├── test_preprocessing.py        # Phase 2 preprocessing tests
│   │   └── test_vector_store.py         # Phase 4 ChromaDB tests (synthetic + temp-DB real corpus)
│   ├── vector_store/
│   │   └── .gitkeep             # Legacy empty placeholder; Phase 4 database lives in data/chroma_db/
│   ├── .env.example
│   ├── .env                     # Local only, gitignored
│   ├── .venv/                   # Local virtual environment, gitignored
│   ├── pytest.ini
│   └── requirements.txt
├── docs/
│   ├── api.md
│   └── screenshots/
│       ├── backend-connected.png
│       └── backend-unavailable.png
├── frontend/
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── api/
│   │   │   └── health.js        # fetch wrapper for GET /health (timeout, errors, abort)
│   │   ├── components/
│   │   │   ├── BackendStatus.css
│   │   │   └── BackendStatus.jsx
│   │   ├── App.css
│   │   ├── App.jsx              # FinBase landing screen
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env.example
│   ├── .env                     # Local only, gitignored
│   ├── eslint.config.js
│   ├── index.html
│   ├── node_modules/            # Local, gitignored
│   ├── package-lock.json
│   ├── package.json
│   └── vite.config.js
├── pdfs/                        # Supplied original PDFs, read-only (gitignored, not in repo)
├── .gitignore
├── README.md
└── architecture.md
```

## Environment and security

- `.env` files are gitignored (`.gitignore` covers `.env`, `.env.*`, and re-includes `.env.example`). Only templates are tracked.
- No API keys, credentials or secrets are hardcoded anywhere. Phases 1-4 need no secrets at all; the Phase 3 embedding model is free and local and Phase 4 uses the embedded local ChromaDB store.
- Reserved LLM variables are commented out in `backend/.env.example`; future provider keys must stay backend-only environment variables, never `VITE_` variables (which are shipped to the browser).
- CORS uses an explicit origin allowlist, not `*`, because credentials are allowed.
- Unhandled exceptions return a generic JSON 500 while the stack trace is logged server-side only.
- Virtual environments, `node_modules`, caches, build output and generated vector database files are gitignored.
- Supplied original FinBase PDFs (`pdfs/` at project root and `backend/data/**/*.pdf`) and generated reports/previews (`backend/reports/`) are gitignored so policy content is not committed to a public repository. Keep the real PDFs local.
- Phase 3 generated artifacts (`backend/data/processed/chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json`) are gitignored because chunks contain extracted policy text. The Hugging Face model cache lives outside the repository.
- Phase 4 stores its generated ChromaDB database at `backend/data/chroma_db/` (gitignored, including `chroma.sqlite3` and its HNSW segment files, which contain documents, metadata and embedding vectors). It lives outside the PDF directory and is never committed. Indexing reads Phase 3 artifacts/validation reports and never modifies the original PDFs or Phase 3 files; it makes no network calls and uses no credentials.
- Phases 2-4 never modify the original PDFs. Phase 2 has no network calls or credentials; Phase 3 downloads only the open embedding model on first use if it is not already cached, then runs inference locally; Phase 4 loads existing embeddings only, with no paid APIs or credentials.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `npm.ps1 cannot be loaded...` in PowerShell | Use `npm.cmd ...`, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and reopen PowerShell. |
| `.venv\Scripts\Activate.ps1` is blocked | Skip activation and call `.\.venv\Scripts\python.exe` directly, as shown in this README. |
| Backend exits with `[Errno 10048]` / address already in use | Another process is using `APP_PORT`. Free it, or change `APP_PORT`, `CORS_ORIGINS` and `VITE_API_BASE_URL` as described in [If port 8000 or 5555 is already in use](#if-port-8000-or-5555-is-already-in-use). |
| Vite says `Port 5555 is already in use` | Use another frontend port (`npm run dev -- --port 5180 --strictPort`) and add that origin to `CORS_ORIGINS`. |
| UI shows "Could not reach the backend..." | Confirm the backend is running on the host/port in `frontend/.env`, then click **Retry connection**. Check the browser console/network tab for the failed request. |
| Browser console shows a CORS error | `CORS_ORIGINS` in `backend/.env` must contain the exact origin shown in the address bar (scheme, host, port), then restart the backend. |
| UI shows `VITE_API_BASE_URL is not configured` | Create `frontend/.env` from `.env.example` and restart the Vite dev server. |
| Changed `frontend/.env` but nothing happened | Vite reads env variables at startup; stop and restart `npm run dev`. |

| `backend/data/` is empty or reports `missing=6` when running ingestion | The six supplied PDFs live read-only in `pdfs/` at the project root, not `backend/data/`. Pass `--data-dir ..\pdfs` to `python -m app.scripts.inspect_documents`, `validate_dataset` and `build_chunks` (keep the exact `sample_1.pdf` ... `sample_6.pdf` filenames). |
| Ingestion report shows scanned-page candidates | Those pages have images but no extractable text. OCR is not part of Phase 2; review visually or add OCR before relying on them (none in the supplied six PDFs). |
| Ingestion report shows table warnings / `needs_manual_review` | The table structure was ambiguous. Compare the rendered table in the preview and report with the original PDF; values were not guessed. See [Dataset validation (Part A)](#dataset-validation-part-a) for the 10 flagged tables. |
| Validation reports currency glyph `I1,000` instead of `₹` | Known source-PDF glyph mapping in all six supplied PDFs. Extracted text, chunks and reports preserve it verbatim; `I` is never silently replaced. Handle query/display normalization only in a later, explicit retrieval layer. |
| `validate_dataset` returns FAIL / exit code 1 | Fix the listed fatal items (missing, corrupt/encrypted, empty/page-without-text, mis-mapped or extraction-failing PDF) before running `build_chunks`; Phase 3 refuses to build on missing/unusable PDFs. |
| `build_chunks` fails with `Embedding error` | Chunks may already be written; the embedding model could not load (first-run download/network or cache issue). Check connectivity/Hugging Face cache, or run with `--skip-embeddings` to produce chunks only, then rerun the same command. |
| Real-corpus pytest integration tests are skipped | They require all six PDFs in `pdfs/`, generated `backend/data/processed/` artifacts (`build_chunks`) and `backend/reports/dataset_validation.json` (`validate_dataset`). All other tests remain offline. |
| `import chromadb` or `grpc` fails with a blocked `cygrpc` DLL on Windows | Keep the pinned `grpcio==1.76.0` from `requirements.txt` (newer default `1.86.1` can be blocked by Windows Application Control). Reinstall with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, then confirm with `.\.venv\Scripts\python.exe -m pip check`. |
| `index_documents` exits 1 with `Cannot index` | The Phase 3 artifacts or validation report are missing/mismatched, the report is `FAIL`, or the existing collection is incompatible (for example a different embedding dimension/model). Fix Phase 3 with `build_chunks` rather than regenerating embeddings by hand; inspect with `index_documents --stats` / `--check`. Use `--rebuild` only when you intentionally want to delete and recreate the configured collection. |
| `index_documents --stats` prints `NOT INDEXED` / `--check` prints `MISMATCH` | Run `index_documents` once to create the collection; after rebuilding Phase 3 artifacts, rerun `index_documents` (without `--rebuild`) to upsert changed records and remove stale IDs. `--check` is read-only and never writes. |
| `verify_vector_db` reports a failed check or `expected_record_count` mismatch | Read the `[FAIL]` detail: run `index_documents --check` to compare source vs index, then sync with `index_documents` (or `--rebuild` if the collection is corrupt/incompatible), and rerun verification. Verification does not modify the database. |
| A database file is locked / permission denied on Windows (`WinError 32`) | Another Python process (or an open ChromaDB client in the same process) is holding `chroma.sqlite3`/HNSW files. Stop the other index/verify process before deleting or moving the database directory; never delete files inside `chroma.sqlite3`/segment directories manually while ChromaDB is running. |

## Roadmap

Phase 1 (Project Setup and Foundation), Phase 2 (PDF Document Ingestion and Preprocessing), Phase 3 (Dataset Validation, Section-Aware Chunking and Local Embeddings) and Phase 4 (Persistent ChromaDB Vector Indexing) are complete. Later phases require explicit approval before work starts:

- **Phase 5 and beyond (not implemented):** semantic similarity search/retrieval and reranking over the Phase 4 collection, LangChain utilities where useful, a configurable LLM answer provider with source citations, retrieval/chat HTTP endpoints, a chat UI, document upload if needed, and evaluation tooling. Phase 4 intentionally stops after persistent indexing - there is no semantic retrieval, LLM call or chat logic yet.

## Documentation

- [`architecture.md`](architecture.md) - current architecture (Phases 1-4), component responsibilities, ingestion/validation/chunking/embedding design, persistent ChromaDB indexing/metadata/verification design, request lifecycle, configuration and the planned Phase 5+ RAG design.
- [`docs/api.md`](docs/api.md) - endpoint reference, response schemas, error format and CORS behavior (unchanged in Phases 2-4; both are CLI/offline only).
