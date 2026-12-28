# API Reference - Phase 1

Base URL (local default): `http://127.0.0.1:8000`

Interactive documentation is generated automatically by FastAPI:

- Swagger UI: `/docs`
- ReDoc: `/redoc`
- OpenAPI 3 schema: `/openapi.json`

Phase 1 exposes `GET /health`. Phase 2 adds no HTTP endpoints (ingestion is a CLI pipeline). Phase 3/4 add offline chunking/embedding/indexing scripts only. **Phase 5 adds** `POST /api/retrieval/search` for semantic evidence retrieval over the existing ChromaDB index (no LLM answer generation, no chat memory). **Phase 6 adds** `POST /api/chat/ask` for grounded single-question answers over retrieved evidence (provider disabled by default; safe abstention/citation validation; no chat memory).

---

## `GET /health`

Reports that the FinBase backend is running and returns non-sensitive service metadata. Used by the frontend connection indicator and suitable for uptime probes.

### Request

```http
GET /health HTTP/1.1
Host: 127.0.0.1:8000
Accept: application/json
```

No parameters, headers or body are required.

### Response `200 OK`

`Content-Type: application/json`

| Field | Type | Description |
| --- | --- | --- |
| `status` | `"ok"` | Always `"ok"` while the backend is healthy |
| `service` | string | Configured service name (`APP_NAME`) |
| `version` | string | Configured API version (`APP_VERSION`) |
| `environment` | string | Configured environment (`APP_ENVIRONMENT`) |
| `message` | string | Human-readable status message |

Example:

```json
{
  "status": "ok",
  "service": "FinBase AI Customer Support Assistant API",
  "version": "0.1.0",
  "environment": "development",
  "message": "FinBase backend is running."
}
```

### Error responses

Errors use a consistent JSON envelope with a `detail` field.

| Status | When | Example body |
| --- | --- | --- |
| `404` | Unknown route | `{"detail": "Not Found"}` |
| `422` | Request validation failure (applies to future endpoints with inputs) | `{"detail": "Request validation failed.", "errors": [...]}` |
| `500` | Unhandled server exception | `{"detail": "An unexpected internal server error occurred."}` |

For `500` responses the full stack trace is written to the server log only; internal details are not returned to clients.

---

## CORS policy

Cross-origin requests are allowed only from the origins listed in `CORS_ORIGINS` (comma-separated in `backend/.env`). Defaults:

```text
http://localhost:5555
http://127.0.0.1:5555
```

| Request | Result |
| --- | --- |
| `GET /health` with `Origin: http://localhost:5555` | Allowed; response includes `Access-Control-Allow-Origin: http://localhost:5555` and `Access-Control-Allow-Credentials: true` |
| `OPTIONS /health` preflight from an allowed origin | `200 OK` with `Access-Control-Allow-Origin` and `Access-Control-Allow-Methods: GET, POST, OPTIONS` |
| Request from an origin not in the allowlist | No `Access-Control-Allow-Origin` header is returned, so browsers block the response |

If you change the frontend port (for example to `5180`), add that exact origin to `CORS_ORIGINS` and restart the backend. See the README section "If port 8000 or 5555 is already in use".

---

## Frontend usage

The frontend reads the backend base URL from `VITE_API_BASE_URL` and calls `${VITE_API_BASE_URL}/health` in `frontend/src/api/health.js` with an 8-second timeout. A response is treated as healthy only when:

1. the HTTP status is `2xx`,
2. the body is valid JSON, and
3. `status === "ok"`.

Anything else produces the **Unavailable** state with a readable error message and a retry action.
