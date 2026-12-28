# Architecture - FinBase AI Customer Support Assistant

This document describes the architecture of the FinBase AI Customer Support Assistant. It separates **what exists today (Phases 1-4)** from **what is planned (Phase 5+)**. Nothing in the planned sections is implemented yet.

## 1. Purpose and design principles

FinBase will eventually answer customer support questions from FinBase's own financial policy documents using Retrieval-Augmented Generation (RAG). The project is built incrementally so each phase can be reviewed, tested and extended independently.

Principles applied from Phase 1:

- **Separate configuration from logic.** Environment handling lives in `backend/app/config.py`; the app factory consumes an immutable `Settings` object.
- **Modular boundaries.** Routes, schemas, services and evaluation are separate packages. Phase 1 implements health routing and schemas; Phase 2 adds offline ingestion services under `app/services/`; `evaluation/` remains a placeholder.
- **Read-only, verified ingestion.** Phase 2 opens PDFs read-only, never fabricates or "corrects" financial values, never silently drops tables or pages, and flags anything ambiguous for manual review.
- **Fail clearly, never leak internals.** Invalid configuration stops startup with a precise message; unexpected runtime errors return a generic JSON 500 and are logged server-side. Ingestion failures become explicit statuses/errors in results and reports instead of being skipped.
- **Explicit trust boundaries.** CORS is an allowlist; secrets live only in gitignored backend environment files; only `VITE_`-prefixed variables reach the browser. Original PDFs and extracted previews/reports are gitignored.
- **No fake data.** No sample PDFs, policies or canned chatbot answers exist in the repository; Phase 2 and Phase 3 unit tests generate tiny synthetic PDFs/text only in temporary pytest directories. Supplied real PDFs live read-only in `pdfs/` at the project root and are gitignored.
- **Deterministic, local, free processing (Phase 3).** Chunk IDs and chunking output are deterministic and idempotent; embeddings are computed locally with the free open `all-MiniLM-L6-v2` model (CPU, no paid API, no API key). Chunk text is copied verbatim from Phase 2 records - no value rewriting (including the source's `I` currency glyph quirk). Generated chunks/embeddings are persisted outside version control.
- **Persistent, idempotent local indexing (Phase 4).** ChromaDB runs embedded (`PersistentClient`) on local disk with no server, Docker or API key. Indexing reuses the persisted Phase 3 embedding vectors without regenerating them, stores chunk text verbatim as documents, preserves nullable metadata without invention, and records only validation-report-derived quality flags. Deterministic chunk IDs plus a source fingerprint make reruns no-ops and changed-source syncs batched upserts with stale-record cleanup; a destructive rebuild is explicit and scoped to the configured collection.
- **Simple, open tooling.** Free and open-source libraries only; no Docker.

## 2. Phase 1 architecture (implemented)

```mermaid
flowchart LR
    subgraph Browser["Browser - http://localhost:5555"]
        UI["App.jsx + App.css<br/>FinBase landing screen"]
        Status["BackendStatus.jsx<br/>loading / success / error + retry"]
        API["api/health.js<br/>fetch + timeout + abort"]
        UI --> Status --> API
    end

    subgraph Backend["FastAPI backend - http://127.0.0.1:8000"]
        CORS["CORSMiddleware<br/>explicit origin allowlist"]
        Router["routes/health.py<br/>GET /health"]
        Schema["schemas/health.py<br/>HealthResponse"]
        Handlers["Exception handlers<br/>HTTP / validation / unhandled"]
        Config["config.py<br/>load_settings() -> frozen Settings"]
        CORS --> Router --> Schema
        Config -. "title, version, CORS origins, host/port" .-> CORS
        Config -.-> Handlers
    end

    API -- "GET {VITE_API_BASE_URL}/health<br/>Accept: application/json" --> CORS
    Schema -- "200 JSON health payload" --> API

    BEnv["backend/.env + process env"] -. "python-dotenv" .-> Config
    FEnv["frontend/.env<br/>VITE_API_BASE_URL"] -. "Vite at startup" .-> API
```

### 2.1 Backend components

| Path | Responsibility |
| --- | --- |
| `backend/app/main.py` | `create_app(settings)` factory, FastAPI metadata, lifespan logging, CORS middleware, exception handlers, router registration. Module-level `app` is the Uvicorn target (`app.main:app`). |
| `backend/app/config.py` | Frozen `Settings` dataclass, validation helpers, `load_settings()` (python-dotenv + environment variables), cached `get_settings()`. Includes Phase 3 chunk/embedding settings and `processed_data_dir`, plus Phase 4 `chroma_db_dir` (`data/chroma_db`) and `chroma_collection_name` (`finbase_policy_chunks`) with validation (all have defaults). |
| `backend/app/__main__.py` | `python -m app [--reload]` runner that starts Uvicorn on `APP_HOST:APP_PORT` from configuration. |
| `backend/app/routes/health.py` | `GET /health` route returning the backend status payload. |
| `backend/app/schemas/health.py` | Pydantic `HealthResponse` model (`status`, `service`, `version`, `environment`, `message`). |
| `backend/app/schemas/common.py` | Pydantic `ErrorResponse` model used to document error responses. |
| `backend/app/schemas/` | Pydantic models: Phase 1 `HealthResponse`/`ErrorResponse`; Phase 2 document/table/heading/duplicate models (`document_schema.py`); Phase 3 `ChunkConfig`, `ChunkRecord`, `ChunkCorpusStats`, `EmbeddingManifest` (`chunk_schema.py`); Phase 4 `IndexResult`, `IndexConsistency`, `CollectionStats`, `VerificationCheck`, `VerificationReport` (`vector_store_schema.py`). |
| `backend/app/services/` | Phase 2: `metadata.py`, `document_loader.py`, `preprocessing.py`, `document_inspector.py`; Part A: `dataset_validator.py`; Phase 3: `chunking.py`, `embedding_service.py`; Phase 4: `vector_store.py` (ChromaDB indexing, metadata/quality mapping, stats/consistency/verification). No semantic retrieval or chat services exist yet. |
| `backend/app/scripts/` | Package that extends its module path to `backend/scripts/`, enabling `python -m app.scripts.<script>`. |
| `backend/scripts/` | CLI entry points: `inspect_documents.py` (Phase 2), `validate_dataset.py` (Part A), `build_chunks.py` (Phase 3 chunks + embeddings), `index_documents.py` (Phase 4 index/stats/check/rebuild), `verify_vector_db.py` (Phase 4 verification). |
| `backend/app/evaluation/` | Placeholder only - reserved for the future evaluation harness. |
| `backend/tests/` | Pytest suite: Phase 1 API/config tests, Phase 2 loader/preprocessing/inspection tests using temporary synthetic PDFs, Part A validator tests, Phase 3 chunking/embedding tests (fake local model), Phase 4 vector-store tests (temporary ChromaDB directories). Includes real-corpus integration tests where supplied inputs/artifacts exist. |
| `backend/data/` | Holds no PDFs; supplied originals live in project-root `pdfs/` (read-only, gitignored). |
| `backend/data/processed/` | Phase 3 generated `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json` (gitignored). |
| `backend/data/chroma_db/` | Phase 4 generated ChromaDB store: `chroma.sqlite3` + HNSW segment directories containing documents, metadata and vectors (gitignored). |
| `backend/reports/` | Generated ingestion/validation reports, text previews and Phase 4 verification JSON (gitignored). |
| `backend/vector_store/` | Legacy empty placeholder tracked via `.gitkeep`; Phase 4 storage is configured at `backend/data/chroma_db/` instead (not inside the PDF directory). |

### 2.2 Request lifecycle: `GET /health`

1. The browser's `fetchHealthStatus()` reads `VITE_API_BASE_URL` and sends `GET {base}/health` with `Accept: application/json`.
2. Vite's dev server serves the React app on the frontend origin; the browser treats the API call as cross-origin and attaches an `Origin` header.
3. FastAPI's `CORSMiddleware` checks the origin against `settings.cors_origins`. If allowed, it adds `Access-Control-Allow-Origin`; otherwise the browser blocks the response.
4. `routes/health.py::get_health` reads `request.app.state.settings` and returns a `HealthResponse`.
5. The frontend validates `response.ok`, JSON parsing and `payload.status === 'ok'`, then shows **Connected** with the returned service, version, environment and endpoint.
6. If the request times out (8 s), the backend is unreachable, CORS blocks it, or the payload is invalid, the UI shows **Unavailable** with a readable message and a retry button.

### 2.3 Exception handling

| Situation | Handler | Client response |
| --- | --- | --- |
| HTTP error (e.g. unknown route) | `StarletteHTTPException` handler | Original status code with `{"detail": "<message>"}` |
| Request validation error (future request bodies) | `RequestValidationError` handler | `422` with a safe summary and encoded error list |
| Any unhandled exception | `Exception` handler | `500` with `{"detail": "An unexpected internal server error occurred."}`; stack trace is logged server-side only |

### 2.4 Configuration flow

- `load_settings()` calls `load_dotenv(backend/.env, override=False)`, so real environment variables always take precedence over the file.
- Values are parsed and validated into a frozen `Settings` instance: port range 1-65535, boolean parsing (`true/false/1/0/yes/no/on/off`), comma-separated CORS origins with trailing slashes stripped, Phase 3 chunk/embedding bounds and non-blank model/device, and Phase 4 `chroma_db_dir`/`chroma_collection_name` (collection-name format and directory validation).
- `get_settings()` is cached (`lru_cache`) for the process lifetime.
- `create_app(settings=...)` accepts explicit settings, which keeps tests deterministic and independent of the developer's `.env`.
- The frontend reads only `import.meta.env.VITE_API_BASE_URL` at build/dev-server start. Missing values produce a visible configuration error rather than a hardcoded fallback URL.

### 2.5 Frontend components

| Path | Responsibility |
| --- | --- |
| `frontend/src/App.jsx` | Landing layout: eyebrow, project name, short description, `BackendStatus`, footer. |
| `frontend/src/components/BackendStatus.jsx` | Connection state machine (`loading` -> `success` or `error`), retry action, accessible status/alert regions. |
| `frontend/src/api/health.js` | Env reading/normalisation, `fetch` call, 8 s timeout, caller `AbortSignal` support, error translation (timeout, network failure, HTTP/JSON errors, missing config). |
| `frontend/src/index.css`, `App.css`, `BackendStatus.css` | Design tokens, layout and status styling; no UI framework. |
| `frontend/vite.config.js` | React plugin; dev server pinned to port 5555 with `strictPort: true` so port conflicts fail loudly instead of drifting to an origin CORS would reject. |
| `frontend/eslint.config.js` | ESLint flat config: recommended JS rules, React Hooks rules and React Refresh rule. |

Connection state machine:

```text
        mount / retry
             |
             v
        +---------+   fetch ok, valid payload   +-----------+
        | loading | ---------------------------> |  success  |
        +---------+                              +-----------+
             |
             | fetch fails / times out / invalid payload
             v
        +---------+   click "Retry connection"  +---------+
        |  error  | ---------------------------> | loading |
        +---------+                              +---------+
```

In React StrictMode (development only), the effect mounts twice; the first request is aborted by cleanup and the second completes. The abort is handled silently.

## 3. Phase 2 architecture: PDF ingestion and preprocessing (implemented)

Phase 2 is an **offline, read-only** pipeline run from the CLI. It is deliberately separate from the FastAPI app: no HTTP endpoint, frontend change, chunking, embedding, vector store or LLM call is involved.

```mermaid
flowchart LR
    PDF["Original PDFs<br/>backend/data/sample_1..6.pdf<br/>(read-only, gitignored)"] --> Loader["document_loader.py<br/>PdfDocumentLoader (PyMuPDF)<br/>pages, text, formatting hints, tables,<br/>empty / scanned / error detection"]
    Loader --> Raw["DocumentLoadResult + DocumentRecord list<br/>source, page, category, extraction_type,<br/>raw text, metadata.tables, flags"]
    Raw --> Pre["preprocessing.py<br/>whitespace cleanup, heading detection,<br/>section carry-over, table rendering,<br/>broken-word + duplicate flagging"]
    Pre --> Processed["Processed DocumentRecord list<br/>clean text incl. Heading: value tables,<br/>section, policy_reference, flags"]
    Processed --> Inspector["document_inspector.py<br/>inspect_documents / run_inspection<br/>+ cross-document duplicate check"]
    Inspector --> JSON["reports/ingestion_report.json"]
    Inspector --> MD["reports/ingestion_report.md"]
    Inspector --> Previews["reports/previews/<name>.preview.txt"]
    Meta["metadata.py<br/>expected files, category map,<br/>policy-code regex"] -.-> Loader
    Meta -.-> Inspector
    Schema["schemas/document_schema.py<br/>Pydantic contracts"] -.-> Loader
    Schema -.-> Pre
    Schema -.-> Inspector
```

### 3.1 Components

| Path | Responsibility |
| --- | --- |
| `backend/app/schemas/document_schema.py` | Pydantic models: `DocumentRecord` (`text`, `source`, `page`, `category`, `section`, `policy_reference`, `extraction_type`, `metadata`), `ExtractedTable`, `DetectedHeading`, `BrokenWordCandidate`, `DuplicateFinding`, `DocumentLoadResult`. |
| `backend/app/services/metadata.py` | The six expected documents and their fixed category mapping; filename helpers; conservative policy-reference extraction (explicit label + code containing a digit only). |
| `backend/app/services/document_loader.py` | `PdfDocumentLoader.load(path)`: safe PyMuPDF open, per-page dict/plain text extraction with font-size/bold hints, vector-line table detection (PyMuPDF 1.28.2), conservative header vs label/value classification, table-region text dedupe with token-coverage check, empty/near-empty/scanned detection, explicit statuses for missing/invalid/encrypted/unreadable files, per-page error records. |
| `backend/app/services/preprocessing.py` | Pure, deterministic functions: inline whitespace normalisation, `clean_page_text`, `detect_headings`, `assign_sections`, `detect_broken_words`, `render_table_text`, `detect_duplicate_content`, `preprocess_records`. Never edits financial values; ambiguous content is flagged only. |
| `backend/app/services/document_inspector.py` | `inspect_documents` (expected + extra PDFs in data dir, per-document preprocessing, cross-document duplicate merge), `write_previews`, `build_report`, `render_markdown_report`, `run_inspection`. |
| `backend/app/scripts/__init__.py`, `backend/scripts/inspect_documents.py` | CLI resolved by `python -m app.scripts.inspect_documents`; accepts `--data-dir`, `--reports-dir`, `--strict`. |

### 3.2 Record lifecycle

1. `PdfDocumentLoader.load()` maps the filename to a category (`sample_1.pdf` → `fixed_deposits_wealth`, ..., `sample_6.pdf` → `kyc_security`) and opens the file. Any open failure returns a `DocumentLoadResult` with status `not_found`, `invalid_pdf`, `encrypted`, `unreadable` or `error` - nothing is raised to the caller.
2. For each page, narrative text lines are extracted with formatting hints. Tables are located with PyMuPDF 1.28.2's default vector-line finder. The 2.x line was avoided on purpose: it switched the default to a slow ML layout pass that produced phantom empty columns on test tables and pulled in heavy `pymupdf-layout`/`onnxruntime` dependencies. The loader still passes `use_layout=False` (ignored by 1.28, needed by 2.x) so it behaves consistently if upgraded later.
3. A table's column headers are accepted only when every non-empty header cell is text-only and at least one data cell contains a digit/currency/percent value. Two-column tables with unique text labels are treated as label/value pairs. Everything else stays positional (`Column N: value`) and is marked `needs_manual_review`.
4. Text lines lying inside a table region are removed from the narrative **only if** every alphanumeric token in those lines appears in the extracted table cells. Otherwise the lines are kept and the table is flagged, so extraction loss is surfaced rather than hidden.
5. Each page becomes a `DocumentRecord`: raw narrative `text`, `source`, one-based `page`, `category`, `section=None`, `policy_reference` (if explicitly labelled), `extraction_type` (`text`, `text_and_tables`, `tables_only`, `scanned`, `empty`, `error`) and metadata (tables, flags, image count/coverage, page size, formatted lines, table warnings).
6. `preprocess_records()` cleans whitespace, joins only clear mid-sentence line wraps, keeps headings/paragraphs/bullets/numbered clauses separate, detects headings from `Section N:` / `N.N` patterns plus bold/large formatting hints, carries the latest confidently identified heading forward as `section` (and records `parent_section` for subsections), renders every table as `Heading: value` text, flags possible broken words after line-end hyphens, extracts policy codes if still missing, and records possible duplicates in metadata.
7. `inspect_documents()` runs the same preprocessing per document, adds a cross-document duplicate comparison, and writes per-PDF previews plus JSON/Markdown reports. Missing expected files appear as `not_found` entries and manual-review recommendations.

### 3.3 Flags and manual-review signals

`metadata["flags"]` values include: `empty_page`, `near_empty_page`, `scanned_page_candidate`, `tables_detected`, `table_needs_manual_review`, `table_extraction_failed`, `table_detection_failed`, `plain_text_fallback`, `headings_detected`, `broken_word_candidates`, `possible_duplicate_content`, `extraction_error`. Table warnings, broken-word candidates and duplicate findings are stored as structured lists in metadata and surfaced in previews and reports. None of these flags triggers automatic text changes or deletion.

### 3.4 Verification state with the supplied PDFs

The six supplied originals are read-only in `pdfs/` at the project root (not `backend/data/`). Phase 2 ingestion processed all six cleanly: `found=6`, `processed=6`, 152 pages with extracted text, 535,505 extracted chars, 110 tables found/extracted, 0 empty/near-empty/scanned pages, 0 extraction errors. Ten ambiguous tables, the source's `I`-prefixed currency glyph mapping and flagged duplicate boilerplate require the manual review documented in Section 4 and in `backend/reports/dataset_validation.md`. Synthetic PDFs in unit tests remain independent of these files.

## 4. Phase 3 architecture: validation, chunking and local embeddings (implemented)

Phase 3 is an **offline CLI pipeline** that consumes Phase 2 processed records. It adds no HTTP endpoint or frontend change and stops after persisting chunks and embedding vectors - Phase 4 (Section 5) later indexes those artifacts; semantic retrieval, LLM and chat logic remain unimplemented.

```mermaid
flowchart TB
    PDF["Supplied originals<br/>pdfs/sample_1..6.pdf<br/>(read-only, gitignored)"] --> Validate["validate_dataset.py +<br/>dataset_validator.py<br/>presence, readability, content-based category,<br/>topic evidence, tables, currency/truncation checks"]
    Validate --> Reports["reports/dataset_validation.json/.md<br/>validation_previews/*.preview.txt"]
    Validate --> Inspect["document_inspector.inspect_documents()<br/>Phase 2 loader + preprocessing"]
    Inspect --> Records["DocumentRecord list<br/>(one cleaned record per page,<br/>rendered tables in metadata)"]
    Records --> Chunk["chunking.chunk_records()<br/>section/subsection/FAQ/table-aware groups,<br/>packing + bounded overlap, deterministic IDs"]
    Chunk --> JSONL["backend/data/processed/chunks.jsonl<br/>(gitignored)"]
    Chunk --> Embed["embedding_service.EmbeddingService<br/>lazy local all-MiniLM-L6-v2 (CPU, 384-dim),<br/>batched, validated, unit-normalized"]
    Embed --> NPZ["embeddings.npz + embedding_manifest.json<br/>(gitignored)"]
```

### 4.1 Components

| Path | Responsibility |
| --- | --- |
| `backend/app/schemas/chunk_schema.py` | `ChunkConfig` (validated `chunk_size` 100-8000, `0 <= chunk_overlap < chunk_size`), `ChunkRecord` persisted chunk metadata contract, `ChunkCorpusStats`, `EmbeddingManifest`. |
| `backend/app/services/dataset_validator.py` | Part A validation: file fingerprints (size/SHA-256/PDF header), content-based category classification (title phrases + capped keyword evidence, never filename-based), per-category topic-evidence checks, table review aggregation, currency-glyph/truncated-amount checks, PASS / PASS WITH WARNINGS / FAIL decision, Markdown renderer and short previews. |
| `backend/scripts/validate_dataset.py` | CLI `python -m app.scripts.validate_dataset --data-dir ..\pdfs`; exit 0 for PASS / PASS WITH WARNINGS, 1 for FAIL. |
| `backend/app/services/chunking.py` | Deterministic chunker over processed `DocumentRecord`s; narrative/table separation, heading/FAQ grouping, section carry-over, size packing, bounded line/word-boundary overlap, row-boundary table splitting, JSONL read/write, corpus stats. |
| `backend/app/services/embedding_service.py` | `EmbeddingService` with lazy reusable Sentence Transformer, input validation, batch encoding, output shape/dimension/finiteness/unit-norm checks, clear `EmbeddingInputError`/`EmbeddingError`, cached service factory, embedding matrix validation and atomic `.npz` + manifest persistence. |
| `backend/scripts/build_chunks.py` | CLI `python -m app.scripts.build_chunks --data-dir ..\pdfs`; refuses missing/unusable expected PDFs, runs chunking + optional embeddings, writes outputs, prints counts/limits/shape. |
| `backend/app/config.py` | Phase 3 settings with defaults: `chunk_size=700`, `chunk_overlap=100`, `embedding_model="sentence-transformers/all-MiniLM-L6-v2"`, `embedding_dimension=384`, `embedding_batch_size=32`, `embedding_device="cpu"`, `processed_data_dir` (`backend/data/processed`); Phase 4 adds `chroma_db_dir` and `chroma_collection_name`. |
| `backend/tests/test_dataset_validator.py`, `backend/tests/test_chunking.py` | Part A tests, chunking/embedding unit tests with synthetic fixtures and a deterministic fake model, plus one real-corpus integration test. |

### 4.2 Part A validation flow and findings

For each expected file, `validate_document()` uses the Phase 2 inspection result as the source of truth for openability/extraction and adds: existence/size/SHA-256/PDF `%PDF-` header, content-based category vs expected mapping, category-specific topic-evidence groups, table review counts/reasons, currency encoding counts (`₹` U+20B9 literal count vs standalone `I` before digits), truncated amount regex hits, heading/section/subsection/FAQ/policy-code counts and duplicate findings. Any fatal condition (missing, corrupt/unopenable/encrypted, zero pages, no/empty pages, scanned-only, extraction errors, topic evidence missing, content mis-mapped) makes the status `FAIL` and Phase 3 must not start. Warnings produce `PASS WITH WARNINGS`.

Supplied dataset result: **PASS WITH WARNINGS** - 6/6 present, openable, processed and content-matched; 152 pages / 152 with text; 535,505 extracted chars; 110 tables (10 need manual review on `sample_1` p1/p6, `sample_2` p3/p6, `sample_3` p4/p6, `sample_4` p2/p3/p8/p9); **0** literal `₹` signs and **686** `I`-before-digit amounts across all six; truncated source amounts in `sample_4` (17 hits, pages 2-8) and `sample_5` (1 hit, page 9); 272 duplicate findings flagged, none deleted. None of the warnings blocks chunking/embedding; they remain manual-review items for answer quality and later retrieval. Reports: `backend/reports/dataset_validation.json`, `backend/reports/dataset_validation.md`, `backend/reports/validation_previews/`.

### 4.3 Chunking strategy

- **Reconstruct narrative vs tables:** Phase 2 appends rendered tables after the narrative. `chunking.py` re-renders each table from `metadata["tables"]` and strips the identical rendered suffix from the page narrative, so tables are handled atomically and never silently dropped or merged with prose.
- **Grouping:** blocks are split on Phase 2 blank-line boundaries. `Section N: ...` starts a new group and updates active `section`; `N.N ...` updates active `subsection`; the active section/subsection carries forward to subsequent pages until changed. Front matter/TOC stays in `section=None` chunks. Each `Qnnn:` FAQ heading starts its own group so the question, its answer and references stay together without mixing adjacent FAQ entries. Each table is emitted as its own group (metadata still carries active section/subsection/policy reference).
- **Packing and overlap:** within one group, blocks are packed with `\n\n` up to `chunk_size` (default 700 chars). When a new block does not fit, the next chunk is prefixed with up to `chunk_overlap` (default 100) trailing chars of the prior chunk, chosen at a complete line boundary when possible or otherwise a word boundary. Overlap never crosses section, FAQ, page or table boundaries. Oversized narrative blocks are split at sentence boundaries, then words, with hard splitting only for a single token larger than the limit; preceding heading text is kept with the first piece where possible. Oversized tables split only at row boundaries, repeating the `[Table N]` marker; detected `Heading: value` rows repeat their own headings.
- **Metadata / provenance:** `ChunkRecord` stores `chunk_id`, `text`, `source`, `category`, `page_number` (one-based original page, single page per chunk), `section`, `subsection`, `policy_reference` (page/document code; `None` if absent), `clause_references` (regex-derived codes present in the chunk text), `chunk_index` (zero-based contiguous within document), `char_count`. Nothing is guessed: unknown metadata stays `None`.
- **Determinism / idempotency:** `chunk_id = "chk_" + sha256(source, page, chunk_index, section, policy_reference, text)[:32]`. `write_chunks_jsonl()` writes atomically and de-duplicates by `chunk_id`, so reprocessing unchanged inputs produces byte-identical `chunks.jsonl` without duplicate records.
- **Data integrity:** chunk text is copied verbatim from Phase 2 output; no currency-symbol rewrite (source `I1,00,000` stays `I1,00,000`), no value rounding or label repair, and clipped/ambiguous table cells remain exactly as extracted and flagged upstream.

### 4.4 Local embedding service and persistence

- `EmbeddingService` validates configuration (`model_name`, `device`, `batch_size >= 1`, `expected_dimension >= 1`) and input sequences (must be a sequence of non-blank strings; bare `str`/`bytes`, empty lists, non-strings and whitespace-only values raise `EmbeddingInputError` before inference).
- The Sentence Transformer is loaded lazily on first embedding call and guarded by a lock; `get_embedding_service(...)` is cached with `lru_cache` so the same configuration reuses one service/model instance. The module never downloads a model at import time.
- `embed_texts()` splits inputs into batches of `embedding_batch_size` (default 32), validates each batch's output shape `(len(batch), expected_dimension)`, finite values and unit norms (when normalization is enabled), and raises `EmbeddingError` with a clear message on shape/dimension mismatch, non-finite values, non-normalized vectors or model/load failures. `embed_chunks()` embeds `ChunkRecord.text` in order; `embed_query()` is provided for later retrieval phases.
- `validate_embeddings()` checks 2-D shape, non-empty rows, unique/equal-length `chunk_ids`, expected dimension, finiteness and unit norms. `write_embeddings()` atomically stores `embeddings.npz` (`embeddings` float32, `chunk_ids` in chunk order) and `embedding_manifest.json` (model name, dimension, chunk count, dtype, normalized flag, ordered chunk IDs, file names). `read_embeddings()` verifies both files exist and returns the matrix, chunk IDs and manifest.
- Model: `sentence-transformers/all-MiniLM-L6-v2` (open, free, 384-dimensional, CPU); backed by `torch==2.16.0+cpu` installed from PyTorch's CPU wheel index and `sentence-transformers==6.3.0`. First run downloads model files into the user's local Hugging Face cache outside the repository; later runs use the cache. No paid API calls are made.

### 4.5 Verified results and commands

From `backend/`:

```powershell
.\.venv\Scripts\python.exe -m app.scripts.validate_dataset --data-dir ..\pdfs
.\.venv\Scripts\python.exe -m app.scripts.build_chunks --data-dir ..\pdfs
.\.venv\Scripts\python.exe -m app.scripts.build_chunks --data-dir ..\pdfs --skip-embeddings
.\.venv\Scripts\python.exe -m pytest
```

Verified on the six supplied PDFs: **1,083 chunks** (`sample_1` 180, `sample_2` 182, `sample_3` 187, `sample_4` 180, `sample_5` 178, `sample_6` 176), 1,083 unique IDs, 0 chunks over 700 chars (min 23, max 699, total 540,924 chars), all chunks carry `policy_reference`, 1,065 carry `section` (18 front-matter chunks correctly `None`), 600 FAQ-leading chunks, 117 table chunks. Embeddings shape `(1083, 384)`, `float32`, unit norm `(1.0000, 1.0000)`. A full rebuild followed by `--skip-embeddings` produced a byte-identical `chunks.jsonl` (SHA-256 unchanged), confirming idempotent reprocessing. At the end of Phase 3, the backend suite had **130 passed** (80 Phase 1-2 tests + 8 Phase 3 config assertions + 4 validator + 38 chunking/embedding/integration tests); it is now **214 passed** after Phase 4 (Section 9).

### 4.6 Warnings and impact on Phase 3 / retrieval

- **Currency glyph (`I` vs `₹`):** preserved verbatim; chunking is unaffected because amounts remain intact in context. Semantic embeddings tolerate spelling, but a future lexical/query layer comparing a user's literal `₹` against `I`-prefixed text could miss exact matches; handle that in the later retrieval design, never by mutating chunks.
- **Ambiguous tables (`Column N:` labels, 10 tables):** isolated and preserved with metadata; retrieval context may contain ambiguous/clipped cells (e.g. `sample_4` p2/p3 split table, `I5,00,0`) and must not present them as verified facts until manually checked against the source PDFs.
- **Truncated source values:** cannot be recovered by chunking or embedding; the value is clipped in the source PDF itself. A later answer layer should surface uncertainty/citations and avoid definitive answers on those cells.
- **Repeated boilerplate / duplicate flags:** chunks keep distinct FAQ/policy references separate; a future retriever should consider near-duplicate-aware top-k selection or reranking.

## 5. Phase 4 architecture: persistent ChromaDB indexing (implemented)

Phase 4 is an **offline indexing pipeline with no HTTP endpoint, frontend change or LLM call**. It consumes the already-persisted Phase 3 chunks and embeddings plus the Part A validation report, and writes a persistent local ChromaDB database at `backend/data/chroma_db/` (configurable via `CHROMA_DB_DIR`/`CHROMA_COLLECTION_NAME`). It reuses existing embeddings without loading the embedding model and never modifies the PDFs or Phase 3 artifacts. Semantic retrieval, reranking and answer generation are **not** part of this phase.

### 5.1 Why ChromaDB

- **Embedded and local:** `chromadb.PersistentClient(path=...)` needs no server, Docker container, account or API key, matching the free/local/no-Docker constraints.
- **Persistent vector + metadata storage:** ChromaDB maintains a local SQLite catalog (`chroma.sqlite3`) and an on-disk HNSW index. Each record stores the original chunk text as its document, the existing embedding as its vector and flat scalar metadata for future filtering (source, page, content type, review flags).
- **Cosine space + batch upserts:** the collection uses cosine distance (`hnsw:space="cosine"` at creation) and batched `upsert` by deterministic chunk ID, which supports idempotent create/sync without rewriting the whole collection.
- **Pinned and verified:** `chromadb==1.5.9` is pinned in `requirements.txt` alongside `grpcio==1.76.0`. `grpcio` is transitive through ChromaDB's OTLP gRPC exporter; the default `1.86.1` fails to import on this Windows host (`Application Control policy has blocked` its `cygrpc` DLL), while `1.76.0` loads and satisfies `grpcio>=1.58.0`. Existing NumPy 2.5.5, Pydantic 2.14.4 and Python 3.13.14 pins were verified unchanged with `pip check`.
- **Lazy import:** `vector_store.py` imports ChromaDB only when a client is first needed, so Phase 1-3 code paths and tests do not pay ChromaDB import cost.

```mermaid
flowchart TB
    JSONL["data/processed/chunks.jsonl<br/>1,083 ChunkRecord lines"] --> Load["vector_store.load_index_inputs()<br/>validate files, counts, IDs, char_count,<br/>manifest model/dimension, alignment"]
    NPZ["data/processed/embeddings.npz<br/>float32 (1083, 384) + chunk_ids"] --> Load
    MAN["data/processed/embedding_manifest.json<br/>model, dimension, count, IDs"] --> Load
    Report["reports/dataset_validation.json<br/>PASS WITH WARNINGS"] --> Load
    Load --> Inputs["IndexInputs<br/>chunks, embeddings, metadatas,<br/>quality findings, source_fingerprint"]
    Inputs --> Service["VectorStoreService.index_inputs()<br/>validate existing collection,<br/>no-op / upsert batches / stale delete"]
    Service --> DB[("backend/data/chroma_db/<br/>chroma.sqlite3 + HNSW segment<br/>collection: finbase_policy_chunks")]
    DB --> Inspect["index_documents --stats / --check<br/>verify_vector_db (15 checks + reopen)"]
```

### 5.2 Components

| Path | Responsibility |
| --- | --- |
| `backend/app/config.py` | Phase 4 settings: `chroma_db_dir` (default `backend/data/chroma_db`), `chroma_collection_name` (default `finbase_policy_chunks`); validates directory strings and collection names (3-512 chars, `[A-Za-z0-9._-]`, alphanumeric ends, no `..`, not IPv4). Relative paths resolve against `backend/`. |
| `backend/app/schemas/vector_store_schema.py` | Pydantic result contracts (`extra="forbid"`): `IndexResult` (`status` created/updated/rebuilt/unchanged, upserted/batch/stale counts, collection totals, fingerprint, review count), `IndexConsistency`, `CollectionStats`, `VerificationCheck`, `VerificationReport`. |
| `backend/app/services/vector_store.py` | Input loading/validation, validation-report parsing, metadata + data-quality flag derivation, fingerprinting, ChromaDB collection lifecycle, batched upsert/stale deletion, stats, consistency check, 15-check verification with reopen; explicit error classes (`VectorStoreInputError`, `VectorStoreInitError`, `VectorStoreWriteError`). ChromaDB is imported lazily. |
| `backend/scripts/index_documents.py` | CLI modes: default create/sync index; `--stats` (read-only persisted statistics); `--check` (read-only source-vs-index consistency); `--rebuild` (delete/recreate only the configured collection, then index); overrides for processed dir, DB dir, collection, validation report, model, dimension, batch size. Exit codes 0/1/2. |
| `backend/scripts/verify_vector_db.py` | CLI verification (`verify_index(reopen=True)`) with optional `--expected-count`, `--json` stdout and `--output PATH` UTF-8 report; exit 0 only if all checks pass. |
| `backend/tests/test_vector_store.py` | 72 tests using synthetic fixtures/temporary databases plus one temp-DB integration test on the real 1,083-chunk corpus. No model load/download. |

### 5.3 Input validation and preservation rules

`load_index_inputs()` reads and validates **before any database write** (the DB directory is not created on failure):

- `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json` must exist and parse; chunk records are validated by the existing `ChunkRecord` schema; empty chunk files and duplicate chunk IDs are rejected; `char_count` must equal `len(text)`.
- The manifest must describe `chunks.jsonl` and `embeddings.npz`, have the expected count/dimension/model and ordered `chunk_ids`; `embeddings.npz` must contain `chunk_ids` in the same order and an embedding matrix of shape `(chunk_count, D)`.
- `D` must equal the configured expected dimension (384); the matrix must pass existing finite/unit-normalised validation (`validate_embeddings`).
- `dataset_validation.json` must exist/parse, have `overall_status != "FAIL"`, and include a document entry for every chunk source with the required findings fields. `FAIL` or malformed reports stop indexing; no flags are guessed.
- Original chunk text is kept verbatim as the Chroma document; the `I`-prefixed source currency glyphs are never rewritten to `₹`. Embeddings are stored as provided (no re-embedding). Metadata is derived deterministically from the chunk and validation report.

### 5.4 Metadata preservation and ChromaDB encoding

ChromaDB 1.5.x metadata accepts only flat scalar values (`str`, `int`, `float`, `bool`); `None` values are rejected/dropped and lists are not valid metadata values. The index therefore stores:

| Source/derived field | ChromaDB representation |
| --- | --- |
| `chunk_id` | Chroma record ID (deterministic Phase 3 ID) and metadata field. |
| `source`, `page_number`, `chunk_index`, `char_count` | Scalar metadata with original values. |
| `category`, `section`, `subsection`, `policy_reference` | Present only when not `None`. Absence is explicit via `has_<field>` booleans and `null_metadata_fields` (JSON array of absent names); no placeholder value is invented. |
| `clause_references` | JSON-encoded array string plus `clause_reference_count`. |
| `text` | Chroma document (not metadata), verbatim. |
| `embedding` | Chroma vector, from `embeddings.npz`. |

Derived fields:

- `content_type`: deterministic syntactic class - `table` if `text.lstrip().startswith("[Table N]")`, `faq` if it starts with `Q<digits>:`, `front_matter` if `section is None` and neither of those, else `narrative`. It is not a semantic topic classifier.
- `source_validation_status`: the per-document report `status` value (all six real documents are `warning`; lower-case as stored in the report).
- `data_quality_flags`, `data_quality_flag_count`, `needs_manual_review = bool(flags)`.

Data-quality flags derive **only** from actual Part A report findings for the chunk's source:

| Flag | Rule (per chunk) | Real corpus chunks |
| --- | --- | ---: |
| `ambiguous_table` | Text starts with `[Table N]` and `(page_number, N)` is in the document's report table entries marked `needs_manual_review` or `extraction_failed`. | 11 |
| `truncated_amount` | Chunk page has a report `truncated_amount_matches` entry whose exact clipped `value` occurs in the text with a non-alphanumeric preceding boundary and not followed by another digit (`(?<![A-Za-z0-9])<value>(?!\d)`). | 18 |
| `currency_glyph_encoding` | Document report `currency_encoding.defect_detected` is true and text matches `(?<![A-Za-z0-9])I(?=\d)` (standalone `I` before a digit). | 365 |
| `suspicious_text_page` | `page_number` is in the document report's `suspicious_pages`. | 82 |

**Documented mapping limitations:**

- The rules are deterministic text/location heuristics, not a semantic verdict. They do not add review flags beyond the report's actual findings.
- `truncated_amount` is same-page and exact-value based: other clipped values absent from the report are not flagged. The boundary guard intentionally prevents flagging a complete amount such as `I5,00,000` merely because the clipped prefix `I5,00,0` is a substring; one real narrative chunk containing the complete amount is therefore flagged only for `currency_glyph_encoding`. Conversely a chunk containing other truncated amounts is flagged only when the report lists that exact value for that page.
- `ambiguous_table` recognizes only the `[Table N]` marker at the chunk start; prose mentions or a table split into multiple chunks inherit the flag only on chunks that start with the flagged marker and page/index match.
- `suspicious_text_page` is a **page-level** rule: every chunk whose page appears in `suspicious_pages` is flagged, including prose adjacent to the table(s) that triggered review. In the real report the suspicious pages coincide with ambiguous-table pages.
- `currency_glyph_encoding` flags affected-document chunks whose text actually contains the `I`-before-digit pattern, not every chunk in those documents.
- `needs_manual_review` is exactly `true` when a chunk has at least one flag. Flags overlap; real corpus totals are `ambiguous_table=11`, `currency_glyph_encoding=365`, `suspicious_text_page=82`, `truncated_amount=18` (476 flag assignments across 413 flagged chunks; 670 chunks have no flag). `source_validation_status` is document-level and does not indicate that every chunk of that document needs review.

### 5.5 Indexing lifecycle, idempotency and rebuild

- **Collection creation:** a new collection is created with cosine space and collection metadata: `index_schema_version=1`, `embedding_model`, `embedding_dimension`, `chunk_count`, `source_fingerprint`, `validation_status`, `distance_space="cosine"`. To keep later metadata updates uniform, `hnsw:space` is supplied at creation only and the configured space is recorded as `distance_space`.
- **Source fingerprint:** SHA-256 over schema version, model, dimension, chunk count, and for each ordered record its chunk ID, text, canonical JSON metadata and float32 embedding bytes (`0fd4ee5966ad6ce6577a9e700b0a0ed7dcaa99f4e27fb4877a36f0971afbc85d` on the real corpus).
- **Existing collection guard:** if the collection already exists, its stored model, dimension and distance space must match the service configuration; an incompatible collection raises a clear error before writing. `--rebuild` is the explicit escape hatch.
- **No-op rerun:** `index_inputs()` loads existing records in pages, compares IDs, documents, metadata and embeddings with the current inputs plus collection metadata/fingerprint. If everything matches, it returns `status="unchanged"` with `upserted_count=0`, `batch_count=0`, `deleted_stale_count=0` and performs no ChromaDB writes. The guard also returns unchanged after reopening the persisted database.
- **Changed source sync:** for changed inputs, all current records are written via batched `upsert` (default batch size 100; never an empty batch), IDs in the collection absent from the current source set are deleted, collection metadata is updated, and the result is `status="updated"`. This detects source chunk-set changes (new/removed IDs, changed text/embeddings/metadata) without deleting the whole collection.
- **Explicit rebuild:** `index_inputs(..., rebuild=True)` deletes and recreates **only the named configured collection**, then indexes all current records (`status="rebuilt"`, `rebuilt=True`). If the configured collection does not exist, it is simply created (`status="created"`, `rebuilt=False`). Other collections in the same database, PDFs and processed artifacts are untouched. ChromaDB may leave old HNSW segment directories on disk after deletion; only segments referenced by the live collection are queried and these internal directories should not be hand-edited.
- **Errors:** missing/invalid inputs raise `VectorStoreInputError` before writes; initialization/import/collection errors raise `VectorStoreInitError`; ChromaDB write failures raise `VectorStoreWriteError`; all surface as readable CLI messages and non-zero exit codes.

### 5.6 Persistence and collection inspection

- The database is a directory on disk (`chroma.sqlite3` plus HNSW segment files). `clear_chroma_system_cache()` drops ChromaDB's in-process client cache; `verify_index(reopen=True)` clears it, reopens the DB from disk, and checks the reopened data against a snapshot, proving persistence across process restarts.
- Read-only probes (`collection_exists()`, `stats()`, `check_consistency()`, `verify_index()`) do **not** create a database when absent; they report missing/exists=false and exit non-zero from the CLIs.
- `index_documents --stats` prints collection name, DB path, exists flag, record and unique-ID counts, model, dimension, distance space, validation status, fingerprint, total chars, source distribution, content types, `needs_manual_review` count, data-quality flag counts, absent nullable metadata counts and source validation statuses.
- `index_documents --check` is read-only and compares source count/IDs/texts/metadata/embeddings/fingerprint with the index, printing `CONSISTENT` (exit 0) or `MISMATCH` with canonical reasons (exit 1).
- `verify_vector_db` runs the 15 ordered checks: `database_initialized`, `collection_exists`, `collection_name`, `record_count`, `unique_chunk_ids`, `chunk_id_agreement`, `embedding_dimension`, `embedding_values`, `embeddings_match_source`, `documents_match_source`, `metadata_completeness`, `source_distribution`, `data_quality_flags`, `index_fingerprint`, `persistence_after_reopen`. With `--expected-count N`, `expected_record_count` is appended (16 checks). `--json` prints the report; `--output PATH` writes the same UTF-8 JSON.

### 5.7 Verified Phase 4 result on the real corpus

Ran from `backend/` on the six supplied PDFs' persisted Phase 3 outputs:

- Created collection `finbase_policy_chunks` under `backend/data/chroma_db/` with **1,083 records** (1,083 unique IDs), dimension **384**, model `sentence-transformers/all-MiniLM-L6-v2`, cosine space, 11 batches at batch size 100. Source distribution: `sample_1` 180, `sample_2` 182, `sample_3` 187, `sample_4` 180, `sample_5` 178, `sample_6` 176. Content types: `faq` 600, `front_matter` 18, `narrative` 348, `table` 117. Absent nullable fields: `section` 18, `subsection` 1,065, `category` 0, `policy_reference` 0. Total chars 540,924. `needs_manual_review` 413; flags `ambiguous_table` 11, `currency_glyph_encoding` 365, `suspicious_text_page` 82, `truncated_amount` 18. Source validation status distribution: `warning=1083`.
- Second `index_documents` run: `status=unchanged`, `upserted=0`, `batches=0`, zero writes. `index_documents --check`: CONSISTENT, fingerprints equal. `verify_vector_db --expected-count 1083`: **PASS 16/16** (15 standard checks + expected count), including reopening from disk; JSON report saved to `backend/reports/phase4_vector_db_verification.json`.
- `index_documents --rebuild` recreated only the configured collection (`status=rebuilt`, `rebuilt=True`, 11 batches) and verification passed again. SHA-256 hashes of `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json` and `dataset_validation.json` were unchanged before vs after indexing/rebuild.

## 6. Planned RAG architecture (Phase 5+ - NOT implemented)

The following is a design direction only. Phase 4 indexing exists (Section 5), but no semantic retrieval, reranking, LangChain integration, LLM, chat API or chat UI code exists yet, and those dependencies are not installed.

```mermaid
flowchart TB
    subgraph Index["Implemented indexing chain (Phases 3-4)"]
        Chunks["chunks.jsonl (Phase 3)<br/>1,083 chunks + metadata"] --> Store[("ChromaDB<br/>backend/data/chroma_db/<br/>vectors + documents + metadata")]
        Emb["embeddings.npz + manifest<br/>(Phase 3, local all-MiniLM-L6-v2)"] --> Store
    end

    subgraph Query["Planned query flow (Phase 5+)"]
        ChatUI["Chat interface"] --> Ask["POST question endpoint"]
        Ask --> QEmbed["Query embedding<br/>all-MiniLM-L6-v2 (local)"]
        QEmbed --> Retrieve["Semantic similarity search + top-k retrieval<br/>(metadata filters, duplicate-aware ranking)"]
        Store -.-> Retrieve
        Retrieve --> Prompt["Grounded prompt with retrieved context<br/>(warnings for ambiguous/truncated source cells)"]
        Prompt --> LLM["Configurable LLM provider<br/>(backend-only API key env vars)"]
        LLM --> Answer["Answer + source citations<br/>(filename, page, section)"]
        Answer --> ChatUI
    end

    Eval["Planned evaluation harness<br/>backend/app/evaluation/"] -.-> Query
```

Planned module placement (subject to change in a later design review):

- `backend/app/routes/` - future retrieval/chat endpoints (and document upload if added).
- `backend/app/services/` - future retriever/reranker that queries the existing Phase 4 `VectorStoreService` / ChromaDB collection, prompt builder and LLM provider adapter.
- `backend/app/services/vector_store.py` - extend with a clean retrieval interface (similarity query with metadata filters) without changing indexing semantics; no retrieval method exists yet.
- `backend/app/schemas/` - Pydantic request/response models for chat and citations.
- `backend/app/config.py` - additional validated settings for retrieval `top_k`, reranking/filters and provider credentials (no secrets in code).
- `frontend/src/` - chat interface, reusing the API layer pattern from `src/api/health.js`.
- `backend/app/evaluation/` - question/answer test sets and retrieval/answer quality metrics.

## 7. Phase boundaries

| Capability | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Later phases (Phase 5+) |
| --- | --- | --- | --- | --- | --- |
| FastAPI app, `/health`, CORS, error handling, env config | Implemented | Unchanged | Extended with Phase 3 settings (defaults preserve behavior) | Extended with `CHROMA_DB_DIR` / `CHROMA_COLLECTION_NAME` validation (defaults) | Extended |
| React + Vite landing screen with backend status | Implemented | Unchanged | Unchanged (no frontend changes) | Unchanged (no frontend changes) | Extended |
| Pytest health/config tests, ESLint, production build check | Implemented | Unchanged | Extended (same frontend) | Extended (config + vector-store tests; same frontend) | Extended |
| PDF loading, cleaning, table rendering, flags, inspection CLI/reports | Not started | Implemented | Validated on supplied six PDFs (PASS WITH WARNINGS) | Unchanged (inputs only) | Extended if needed |
| Dataset validation (Part A) reports/previews | Not started | Not started | Implemented | Report consumed to derive quality flags | Extended |
| Section-aware chunking + deterministic persistence | Not started | Not started | Implemented (1,083 chunks) | Consumed unchanged | Used by indexing |
| Local embeddings (`all-MiniLM-L6-v2`, 384-dim) | Not started | Not started | Implemented (CPU, persisted) | Consumed unchanged (no re-embedding) | Used by retrieval |
| Persistent ChromaDB vector index (1,083 records, 384-dim) | Not started | Not started | Not started (explicitly out of scope) | Implemented (index/stats/check/rebuild/verify CLIs) | Used by retrieval |
| Semantic retrieval, reranking, LangChain utilities, LLM answers, chat API/UI | Not started | Not started | Not started | Not started (explicitly out of scope) | Planned |
| Evaluation harness | Empty package only | Unchanged | Unchanged | Unchanged | Planned |

## 8. Security and operational considerations

- Real `.env` files are gitignored; `.env.example` files hold only placeholders and defaults. Phase 3 and Phase 4 settings have safe defaults and require no secrets.
- CORS uses explicit origins with credentials allowed; wildcard origins are intentionally avoided.
- Error responses never include stack traces or exception text; those are logged server-side.
- The frontend bundle must never receive secrets. Only `VITE_`-prefixed values are exposed by Vite, so future provider keys belong in backend-only variables.
- Generated vector-store files are gitignored: the Phase 4 ChromaDB store lives at `backend/data/chroma_db/` (`chroma.sqlite3` and HNSW segment directories containing documents, metadata and vectors). `backend/vector_store/` is an unused legacy placeholder containing only `.gitkeep`.
- Supplied originals (`pdfs/` at project root, `backend/data/**/*.pdf`), generated reports/previews (`backend/reports/`) and Phase 3 outputs (`backend/data/processed/`: `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json`) are gitignored because they contain extracted policy text or derived data. PDFs are opened read-only. The Hugging Face model cache lives outside the repository.
- Phase 2 makes no network calls and handles no credentials. Phase 3 uses the free local embedding model; the only network access is the first-time model download into the local Hugging Face cache when it is not already present, after which inference runs locally. Phase 4 uses embedded local ChromaDB, loads only persisted embeddings/artifacts, makes no network calls and uses no credentials. No paid API is used.
- Chunks, embeddings and the ChromaDB store are generated artifacts and never committed; deterministic output allows rebuilding them from the originals and pinned dependencies. Phase 4 indexing/rebuild runs only write inside the configured DB directory and never modify source PDFs or Phase 3 artifacts.
- `pip check` passes with pinned `chromadb==1.5.9` and `grpcio==1.76.0` on Python 3.13.14 / NumPy 2.5.5 / Pydantic 2.14.4. On Windows, keep `grpcio==1.76.0` unless a newer release is verified to load under the host's Application Control policy.
- Logging is configured once in `create_app` without overriding existing handlers; startup and shutdown are logged through the FastAPI lifespan.

## 9. Testing strategy

- **Phase 1 unit/integration (implemented):** Pytest + `TestClient` covers the health endpoint, CORS allow/deny and preflight behavior, JSON 404, generic 500 handling without leakage, OpenAPI metadata, and configuration parsing/precedence/validation. Tests never depend on the local `.env`.
- **Phase 2 unit/integration (implemented):** Pytest builds small synthetic PDFs (text pages, bordered header and label/value tables, ambiguous tables, image-only and empty pages, corrupt/encrypted files) only inside temporary directories. Coverage includes valid extraction, page-number and filename preservation, category mapping, error handling, whitespace cleanup, heading/section carry-over, currency/percentage/numeric preservation, broken-word flagging, duplicate flagging without deletion, inspection JSON/Markdown/previews and the CLI. `monkeypatch` simulates a table-finder failure.
- **Part A validator (implemented):** `tests/test_dataset_validator.py` covers filename-independent content classification, missing/empty failures and PASS WITH WARNINGS behavior for currency/table source warnings. The real validation report was generated from the six supplied PDFs (`PASS WITH WARNINGS`, 6/6).
- **Phase 3 chunking/embeddings (implemented):** `tests/test_chunking.py` uses synthetic `DocumentRecord`/`ExtractedTable` fixtures and a deterministic in-process fake embedding model (no network/download) to cover normal section/subsection/FAQ chunking, metadata/page preservation, non-invention, verbatim financial tokens, long section/paragraph splitting, bounded overlap, zero overlap, tables (row-boundary split, heading repetition, ambiguous positional labels, truncated values), empty input, deterministic/idempotent persistence, batched embeddings, invalid inputs/outputs/config, dimension mismatch, singleton caching, and embedding persistence validation. One integration test reads the six supplied PDFs when present, chunks all 152 pages, and validates the persisted 1,083×384 artifacts when built (skipped only when inputs/artifacts are absent).
- **Phase 4 vector store (implemented):** `tests/test_vector_store.py` (72 tests) uses synthetic chunk/embedding/validation-report fixtures and temporary ChromaDB databases, with no embedding model load/download and no writes to the real `backend/data/chroma_db/`. It covers input alignment/validation (missing/invalid/empty files, duplicate IDs, `char_count`, embedding order/dimension/NaN/inf/unit norms, manifest mismatch, FAIL/malformed/partial reports), metadata schema and Chroma-compatible null/JSON encoding, exact data-quality flag mapping and boundary cases, fingerprints, read-only probes not creating a DB, batched create/index results, unchanged no-op reruns, stale-record cleanup, changed-source upserts, persistence after reopening, tamper/missing-record detection and repair, explicit rebuild isolation and incompatible-collection escape hatch, config/argument validation, CLI behavior/exit codes/JSON reports, and one temporary-database integration test over the real 1,083-chunk corpus. Windows file locking is handled by letting pytest `tmp_path` clean up ChromaDB directories out-of-process rather than deleting them mid-process. `tests/test_config.py` additionally covers the Phase 4 settings and validation.
- **Full backend suite:** **214 passed** (~67 s) on this host with supplied PDFs/artifacts present; real-corpus tests skip when those inputs are absent.
- **Frontend (implemented checks):** ESLint with React Hooks rules and `vite build` for compile/bundle correctness.
- **Manual end-to-end verification (performed for Phase 1):** real browser confirmed loading -> Connected, backend stopped -> Unavailable with retry, backend restarted -> retry -> Connected; network tab confirmed the `/health` response and CORS headers.
- **Remaining manual review on real data:** compare the validation previews, all 10 ambiguous tables, the clipped values on `sample_4`/`sample_5`, the currency-glyph rendering and the 413 flagged chunks against the original PDFs. Automated tests prove extraction/chunking/indexing preserves the text layer and metadata; they do not verify that the source policy values themselves are current or correct.
- **Future:** frontend component tests, retrieval/chat API tests, and an evaluation suite in `backend/app/evaluation/` measuring retrieval and answer quality once Phase 5+ is approved.


## Phase 5 - Semantic Retrieval (Implemented)

Phase 5 adds a **read-only semantic retrieval layer** over the existing persistent ChromaDB collection (`finbase_policy_chunks`, cosine space, 1,083 vectors, 384 dims). It does **not** add LLM calls, answer generation, chat memory, frontend chat wiring, deployment, or any re-ingestion/re-embedding.

### Components

- `app/services/query_preparation.py` - small isolated query normalization/follow-up composition utility (no LLM, no memory). Normalizes whitespace/unicode control chars only; preserves financial tokens/currency glyphs (no global `I`->`₹` rewrite).
- `app/services/retrieval_service.py` - embeds the query using the existing `EmbeddingService` (`all-MiniLM-L6-v2`, local CPU), queries ChromaDB by cosine distance, applies relevance threshold + quality-aware ranking + duplicate-aware collapse, and returns cited evidence with explicit uncertainty/no-evidence states.
- `app/services/vector_store.py` - adds read-only `query_similarity(...)` (no writes, no model load). Missing collection raises a clear "build the index" error.
- `app/schemas/retrieval_schema.py` - Pydantic request/response contracts.
- `app/routes/retrieval.py` - `POST /api/retrieval/search`; maps validation/index errors to safe HTTP responses (no stack traces).
- `app/config.py` / `.env.example` - retrieval defaults and validation.

### Query flow

```text
question (+ optional explicit previous_question for isolated utility only)
  -> normalize_query() / compose_followup_query()
  -> EmbeddingService.embed_query()  [existing local all-MiniLM-L6-v2, 384-dim]
  -> VectorStoreService.query_similarity() on existing Chroma collection
     (cosine distance, optional exact metadata where: source/category)
  -> rank: relevance_score = 1 - distance
  -> filter: effective_max_distance = min(1-min_relevance, configured_max_distance?)
  -> quality-aware adjustment: ranking_score = relevance - flagged_penalty (if needs_manual_review)
  -> conservative dedupe: exact normalized-text collapse + near-duplicate collapse for repetitive FAQ variants
  -> top_k evidence results + citations + quality/uncertainty summary
```

### Distance / relevance

- Chroma cosine distance: `0.0` identical, `2.0` opposite (`distance = 1 - cosine_similarity`).
- `relevance_score = 1 - distance` is exposed as a ranking signal only; it is **not** a confidence score and not factual correctness.
- Default `RETRIEVAL_MIN_RELEVANCE=0.35` => default max distance `0.65`. `RETRIEVAL_MAX_DISTANCE` (optional) can tighten this.

### Quality-aware evidence rules

- Original chunk text and metadata are preserved verbatim.
- Flags come from stored Phase 4 metadata (`ambiguous_table`, `currency_glyph_encoding`, `suspicious_text_page`, `truncated_amount`).
- `is_reliable_for_exact_amount` is a conservative metadata guard: `false` when any data-quality flag is present (especially truncated amounts / ambiguous tables). It is not a factual-verification guarantee.
- Flagged chunks are not dropped blindly; clean evidence is preferred when relevance is comparable (`RETRIEVAL_FLAGGED_PENALTY`, default 0.02).
- If only uncertain evidence is found, response sets `only_uncertain_evidence=true`, `evidence_status="uncertain_evidence_only"`, and an explicit warning.
- No-evidence returns `relevant_evidence_found=false` with a "must not guess" notice.

### API

- `POST /api/retrieval/search` - request: `question`, optional `top_k`, optional `source`, optional `category`.
- Response includes original/prepared query, ranked cited results, evidence/uncertainty flags, duplicates collapsed, and retrieval config used.

### Tests

- `tests/test_retrieval.py` - mocked embedding + temporary ChromaDB synthetic corpus (relevant FD/UPI queries, unsupported/no-evidence, ambiguous low-relevance, duplicate collapse, truncated/ambiguous/currency/suspicious flag handling, category/source filters, API 200/422/503/no-stack-trace) plus a real-corpus read-only integration test covering all six PDFs.
- Existing Phase 1-4 tests remain passing.


## Phase 6 - Grounded Answer Generation (Implemented)

- `POST /api/chat/ask` answers a single question using existing Phase 5 retrieval evidence (no chat memory).
- `app/services/llm/` provides provider abstraction (`none` default, `openai_compatible`, `ollama`), env-configured model/base URL/key/temperature/max tokens/timeout. No hardcoded keys; no provider calls in default config/tests.
- `app/services/answer_generation_service.py` orchestrates: retrieve -> assess evidence (no-evidence/insufficient/conflict/uncertain-amount) -> constrained prompt -> LLM -> JSON/citation validation -> structured abstention/answer.
- Citation validation rejects unknown chunk IDs and quotes not present in retrieved evidence.
- Conflict handling is deterministic/conservative (e.g. conflicting timeline values like T+1 vs T+5) and abstains rather than guessing; limitations documented.
- Data-quality safeguards: truncated/ambiguous/currency-glyph/suspicious evidence cannot support confident exact-amount claims; original text preserved.
