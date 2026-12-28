"""Response schema for the health check endpoint."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Payload returned by ``GET /health`` when the backend is running."""

    status: Literal["ok"] = Field(
        description="Health status of the API.",
        examples=["ok"],
    )
    service: str = Field(
        description="Display name of the running service.",
        examples=["FinBase AI Customer Support Assistant API"],
    )
    version: str = Field(description="Application version.", examples=["0.1.0"])
    environment: str = Field(
        description="Deployment environment the API is running in.",
        examples=["development"],
    )
    message: str = Field(
        description="Human-readable status message for clients.",
        examples=["FinBase backend is running."],
    )
