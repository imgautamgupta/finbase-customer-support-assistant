"""FastAPI application entry point for the FinBase Customer Support Assistant.

Run locally from the ``backend`` directory with::

    .venv\\Scripts\\python.exe -m uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.routes.health import router as health_router
from app.routes.retrieval import router as retrieval_router
from app.routes.chat import router as chat_router

logger = logging.getLogger(__name__)

GENERIC_ERROR_DETAIL = "An unexpected internal server error occurred."


def _configure_logging(debug: bool) -> None:
    """Configure application logging without overriding existing handlers."""

    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("app").setLevel(level)


def _preload_runtime(settings: Settings) -> None:
    """Load the embedding model and open the existing index once per worker.

    Preloading keeps the first chat request fast (no request-time model load
    or download) and surfaces configuration/memory problems during startup.
    Failures are logged and deferred to the lazy request-time load so the
    health endpoint remains available.
    """

    from app.services.embedding_service import get_embedding_service_from_settings
    from app.services.vector_store import get_vector_store_service_from_settings

    try:
        embedding_service = get_embedding_service_from_settings(settings)
        embedding_service.preload()
        logger.info(
            "Embedding model preloaded: %s (dimension=%s, cpu_threads=%s)",
            settings.embedding_model,
            embedding_service.dimension,
            settings.embedding_cpu_threads,
        )
    except Exception:
        logger.exception(
            "Embedding model preload failed; the first embedding request will retry loading."
        )
    try:
        vector_store = get_vector_store_service_from_settings(settings)
        if vector_store.warm_up():
            logger.info(
                "Vector store collection preloaded: %s", settings.chroma_collection_name
            )
        else:
            logger.warning(
                "Vector store collection %s was not found under %s; retrieval will report unavailable.",
                settings.chroma_collection_name,
                settings.chroma_db_dir,
            )
    except Exception:
        logger.exception(
            "Vector store preload failed; the first retrieval request will retry opening it."
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Log application startup and shutdown for operational visibility."""

    settings: Settings = app.state.settings
    logger.info(
        "Starting %s v%s (environment=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    if settings.embedding_preload:
        logger.info("Preloading embedding model and vector store...")
        _preload_runtime(settings)
    yield
    logger.info("Stopping %s", settings.app_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Accepting explicit settings keeps the app factory easy to test and keeps
    configuration separate from application logic.
    """

    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.debug)

    app = FastAPI(
        title=resolved_settings.app_name,
        description=resolved_settings.app_description,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    # Allow only the configured frontend origins (Vite dev server by default).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": detail},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Request validation failed.",
                "errors": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Log the full stack trace server-side, but never leak internals to clients.
        logger.exception(
            "Unhandled error while processing %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": GENERIC_ERROR_DETAIL},
        )

    app.include_router(health_router)
    app.include_router(retrieval_router)
    app.include_router(chat_router)
    return app


app = create_app()
