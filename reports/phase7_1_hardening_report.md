# Phase 7.1 – Integration Hardening & Final AI Validation

## Final verdict
- **PASS WITH WARNINGS**
- Backend tests: **279 passed, 5 warnings**
- Frontend tests: **9 passed**
- Frontend build: **PASS**
- Chroma logical integrity: **PASS (1083 records, fingerprint unchanged)**
- Live real-model LLM generation: **BLOCKED / NOT TESTED** (no Ollama installed, no external credentials configured)

## Original warnings (root cause / resolution)

| Warning | Root cause | Resolution | Status |
|---|---|---|---|
| AUDIT-001 Chroma sqlite hash changed on read-only audit | Opening `backend/data/chroma_db/chroma.sqlite3` via Chroma `PersistentClient`/stats during audit performs normal SQLite open/checkpoint/metadata updates; journal mode is `delete` (no `-wal`/`-shm` seen). | No reset/rebuild/restore. Verified logical integrity only: collection `finbase_policy_chunks`, count=1083, unique_chunk_ids=1083, dim=384, model=`sentence-transformers/all-MiniLM-L6-v2`, source_fingerprint unchanged. Byte hash differs across opens; logical state unchanged. | Resolved (explained) / warning |
| AUDIT-002 No real LLM provider smoke test | Ollama not installed; no permitted external provider credentials configured. | Executed real local HTTP adapter smoke (actual requests) for `openai_compatible` and `ollama`: success path + invalid response + timeout + connection failure returned controlled errors. Existing pytest covers grounded answers/citations/conflicts/uncertain amounts/provider failures. | Partial; live model generation BLOCKED/NOT TESTED |
| AUDIT-003 No frontend automated tests | No test runner configured. | Added lightweight Vitest + React Testing Library + jsdom (existing Vite stack). Added 9 tests (welcome, backend status, successful answer+citations, abstention, error+retry, loading, empty submit, conflict+quality warning, API base URL/health call). | Resolved |
| AUDIT-004 Embedding runtime may contact HuggingFace | No settings-level local-only loading control. | Added `EMBEDDING_LOCAL_FILES_ONLY` (default false) wired through Settings -> `get_embedding_service_from_settings()` -> `EmbeddingService(local_files_only=...)`. Preserves model/dimension; no embedding regeneration/download. | Resolved (configurable) |
| AUDIT-005 Dev CORS/debug defaults | No production guardrails. | Added production validation: debug must be false; CORS must be explicit (no default localhost, no wildcard, no localhost/127.0.0.1); placeholder LLM API key rejected. Added `.env.production.example`. Dev defaults preserved. | Resolved |

## Changes made
- `backend/app/config.py` — added `EMBEDDING_LOCAL_FILES_ONLY`; production config hardening validation.
- `backend/app/services/embedding_service.py` — pass `local_files_only` from settings.
- `backend/.env.example` / `backend/.env.production.example` — documented offline/local-only and production-safe config.
- `.gitignore` — allow `.env.production.example`.
- `frontend/src/App.jsx` — safe `scrollIntoView` guard (jsdom/test-safe, no browser behavior change).
- `frontend/src/App.test.jsx`, `frontend/src/test/setup.js`, `frontend/vite.config.js`, `frontend/package.json` — lightweight frontend tests.
- `backend/tests/test_phase7_1_hardening.py` — config hardening tests.

## Test commands and actual results

| Test | Command | Result |
|---|---|---|
| Backend full pytest | `cd backend; $env:PYTHONPATH='.'; .\.venv\Scripts\python.exe -m pytest -q` | **PASS — 279 passed, 5 warnings** |
| Frontend tests | `cd frontend; npm.cmd run test` | **PASS — 9 passed** |
| Frontend build | `cd frontend; npm.cmd run build` | **PASS** |
| Health smoke | `GET /health` via TestClient (real app) | **PASS (200)** |
| Retrieval 6 categories | `/api/retrieval/search` real-corpus smoke (FD, UPI refund, credit card forex markup, savings min balance, personal loan foreclosure, Video KYC) | **PASS (relevant cited evidence)** |
| Unsupported question | weather + CEO salary smoke | **PASS (no-evidence / evidence-only non-answering; abstention covered by tests)** |
| Real provider adapter smoke (executed) | local mock HTTP server + real `OpenAICompatibleProvider`/`OllamaProvider` calls | **PASS (controlled):** openai success, ollama success, invalid response -> `LLMProviderUnavailableError`, timeout -> `LLMTimeoutError`, connection failure -> `LLMTimeoutError` |
| Live real-model generation | Ollama/openai-compatible with real model | **BLOCKED / NOT TESTED** (Ollama not installed; no configured credentials) |
| Citation validation | pytest answer-generation cases | **PASS** |
| Config/security hardening | `tests/test_phase7_1_hardening.py` + full suite | **PASS** |

## Data integrity (no rebuild/reset)
- Original PDFs: unchanged.
- `chunks.jsonl`, `embeddings.npz`, `embedding_manifest.json`, `dataset_validation.json`: **SHA256 unchanged** vs pre-audit baseline.
- ChromaDB: **no reset/delete/recreate/rebuild/re-embed**.
- Logical Chroma state verified: count=1083, unique_chunk_ids=1083, dim=384, model=sentence-transformers/all-MiniLM-L6-v2, fingerprint `0fd4ee5966ad6ce6577a9e700b0a0ed7dcaa99f4e27fb4877a36f0971afbc85d`.
- Chroma sqlite byte hash changed across normal opens (pre-audit `0C73...` -> post-audit `AA3E...` -> post-7.1 `EA93...`, size constant 10035200). This is treated as **byte-level metadata/checkpoint variance**, not logical data mutation.

## Production security readiness
- **PASS WITH WARNINGS**.
- Production guards added for debug/CORS/placeholder key. Secrets remain server-side env vars.
- Before deployment: set explicit `CORS_ORIGINS` to real frontend origin(s), `APP_DEBUG=false`, `APP_ENVIRONMENT=production`, configure LLM provider/model/credentials only in secret env, keep Chroma/processed artifacts persistent/read-only, and ensure embedding model is locally available when `EMBEDDING_LOCAL_FILES_ONLY=true`.

## Remaining limitations
- Live real LLM model answer generation not executed (blocked by missing local Ollama / external credentials).
- No browser E2E automation; frontend tests are mocked API unit/integration tests.
- Chroma sqlite byte hash is not a stable integrity signal after normal opens; use logical stats/fingerprint.
- Offline embedding mode requires pre-cached local model.

## How to configure real provider (for local validation)
- **Ollama (preferred local):** install Ollama, pull a model (e.g. `ollama pull llama3.2`), set `LLM_PROVIDER=ollama`, `LLM_MODEL=<model>`, `LLM_BASE_URL=http://127.0.0.1:11434` (or leave default), keep key empty.
- **OpenAI-compatible:** set `LLM_PROVIDER=openai_compatible`, `LLM_MODEL=<model>`, `LLM_BASE_URL=<provider base URL>`, `LLM_API_KEY=<secret env only>`. Do not commit keys.

**Stop after Phase 7.1. No Phase 8/deployment started.**
