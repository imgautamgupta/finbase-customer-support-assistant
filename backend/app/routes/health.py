"""Health check route used by the frontend and deployment probes."""

from fastapi import APIRouter, Request, status

from app.schemas.common import ErrorResponse
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Check backend health",
    description=(
        "Returns a JSON payload confirming that the FinBase backend is running "
        "and reports the service name, version and environment."
    ),
    responses={
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Unexpected server error.",
        },
    },
)
def get_health(request: Request) -> HealthResponse:
    """Report that the backend is up and running."""

    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        message="FinBase backend is running.",
    )
