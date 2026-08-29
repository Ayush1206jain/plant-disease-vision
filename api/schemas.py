"""
schemas.py — Pydantic Request / Response Models for VisionServe API
====================================================================

Defines the typed data contracts for every API endpoint.  FastAPI uses
these models to:
  - Auto-generate OpenAPI / Swagger documentation.
  - Validate and serialize response data.
  - Provide clear, typed error messages.

Design decisions:
  - Separate response types for /health, /predict, and error payloads keep
    the Swagger docs readable: each endpoint shows exactly what it returns.
  - confidence is a float in [0, 1] (not 0-100%) to match the raw softmax
    output — consumers can multiply by 100 if they need a percentage string.
  - model is included in PredictionResponse so the caller knows which
    checkpoint produced the result, enabling easy A/B comparison in logs.
  - ErrorResponse mirrors FastAPI's default {"detail": ...} shape so that
    validation errors and explicit HTTPExceptions use a consistent schema.
"""

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Successful /predict response."""

    class_name: str = Field(
        ...,
        description="Human-readable class label (e.g. 'Tomato___Early_blight').",
        examples=["Tomato___Early_blight"],
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax confidence for the top-1 prediction, in [0, 1].",
        examples=[0.9432],
    )
    model: str = Field(
        ...,
        description="Architecture identifier of the model that produced this result.",
        examples=["resnet18"],
    )


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str = Field(
        ...,
        description="Service liveness indicator. Always 'healthy' when the model is loaded.",
        examples=["healthy"],
    )
    model: str = Field(
        ...,
        description="Architecture identifier of the currently loaded model.",
        examples=["resnet18"],
    )
    num_classes: int = Field(
        ...,
        description="Number of output classes the model was trained on.",
        examples=[38],
    )
    version: str = Field(
        ...,
        description="API version string.",
        examples=["1.0.0"],
    )


class ErrorResponse(BaseModel):
    """Error payload, mirroring FastAPI's default HTTPException shape."""

    detail: str = Field(
        ...,
        description="Human-readable error message.",
        examples=["Invalid or corrupted image file."],
    )
