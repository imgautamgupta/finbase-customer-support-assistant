"""Phase 6 grounded answer endpoint (single question, no chat memory)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.answer_schema import AnswerRequest, AnswerResponse
from app.schemas.common import ErrorResponse
from app.services.answer_generation_service import (
    AnswerGenerationService,
    AnswerProviderUnavailableError,
    AnswerCitationValidationError,
)
from app.services.llm.base import LLMResponseFormatError
from app.services.retrieval_service import (
    RetrievalError,
    RetrievalIndexUnavailableError,
    RetrievalInputError,
)

router = APIRouter(prefix="/api/chat", tags=["Chat"])
logger = logging.getLogger(__name__)


@router.post(
    "/ask",
    response_model=AnswerResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
def ask_question(request: Request, payload: AnswerRequest) -> AnswerResponse:
    settings = request.app.state.settings
    service = AnswerGenerationService.from_settings(settings)
    try:
        return service.answer_question(question=payload.question, top_k=payload.top_k)
    except RetrievalInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RetrievalIndexUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except AnswerProviderUnavailableError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The answer provider is unavailable or returned an invalid response.")
    except AnswerCitationValidationError as exc:
        reason_code = getattr(exc, "reason_code", "citation_validation_failed")
        stage = getattr(exc, "stage", "initial")
        repair_attempted = bool(getattr(exc, "repair_attempted", False))
        logger.warning(
            "chat_answer_citation_validation_failed reason_code=%s stage=%s repair_attempted=%s",
            reason_code,
            stage,
            str(repair_attempted).lower(),
        )
        detail = (
            "The generated answer failed citation validation "
            f"(reason_code={reason_code}, stage={stage}, "
            f"repair_attempted={str(repair_attempted).lower()})."
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        ) from exc
    except LLMResponseFormatError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The answer provider returned an invalid response.")
    except RetrievalError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Retrieval service is temporarily unavailable.")
