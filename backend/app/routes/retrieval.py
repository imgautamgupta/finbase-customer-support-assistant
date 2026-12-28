"""Semantic retrieval endpoint for Phase 5.

This route exposes evidence-only retrieval over the persistent ChromaDB index.
It does not call an LLM, generate a final answer, or store chat memory.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.common import ErrorResponse
from app.schemas.retrieval_schema import RetrievalRequest, RetrievalResponse
from app.services.retrieval_service import (
    RetrievalError,
    RetrievalIndexUnavailableError,
    RetrievalInputError,
    RetrievalService,
)

router = APIRouter(prefix="/api/retrieval", tags=["Retrieval"])


@router.post(
    "/search",
    response_model=RetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Search indexed policy evidence",
    description=(
        "Embeds the question with the configured local SentenceTransformer model, "
        "searches the existing persistent ChromaDB collection, applies relevance and "
        "data-quality-aware ranking, and returns cited policy chunks only. This "
        "endpoint does not generate a final answer."
    ),
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": "Invalid retrieval request.",
        },
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "Request validation failed.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "Retrieval index or embedding runtime is unavailable.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Unexpected server error.",
        },
    },
)
def search_policy_evidence(request: Request, payload: RetrievalRequest) -> RetrievalResponse:
    """Return ranked, cited policy evidence for a natural-language question."""

    settings = request.app.state.settings
    service = RetrievalService.from_settings(settings)
    try:
        return service.search(
            question=payload.question,
            top_k=payload.top_k,
            source=payload.source,
            category=payload.category,
        )
    except RetrievalInputError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RetrievalIndexUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RetrievalError as exc:
        # Controlled service errors; avoid leaking internal runtime details.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval service is temporarily unavailable.",
        ) from exc
