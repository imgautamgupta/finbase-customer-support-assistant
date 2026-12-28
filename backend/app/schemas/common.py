"""Shared error response schemas."""

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Consistent error envelope returned by the API exception handlers."""

    detail: str = Field(
        description="Human-readable description of the error.",
        examples=["An unexpected internal server error occurred."],
    )
