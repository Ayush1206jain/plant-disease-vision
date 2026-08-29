"""
main.py — FastAPI Inference Service for VisionServe
====================================================

Exposes two endpoints:
  GET  /health  — liveness check; confirms model is loaded and ready.
  POST /predict — accepts a leaf image, returns the predicted disease class
                  and softmax confidence.

Design decisions:
  - Model loaded ONCE at startup (lifespan event), stored in app.state.
    Loading on every request would add 1-5 seconds of I/O and model
    initialisation latency per call, making the API unusable.  A shared
    in-memory model is safe because PyTorch inference with torch.no_grad()
    is stateless: it reads model weights but never modifies them.
  - Validation order: content-type check → size check → PIL decode.
    Content-type is the cheapest check (string comparison on a header) so
    it runs first.  Size is checked before full I/O to avoid reading a
    giant file into memory.  PIL decode is last because it's CPU-bound and
    can raise exceptions for corrupt files.
  - torch.no_grad() wraps the inference forward pass to disable autograd
    graph construction.  This saves ~20-30% memory and a small amount of
    compute that would otherwise be spent tracking gradients that are never
    used during inference.
  - Softmax is applied in the route handler, not baked into the model.
    Keeping the model head as raw logits (as trained) avoids double-softmax
    if the model is ever used in an ensemble, and matches PyTorch convention.
  - CORS is allowed for all origins: this is a portfolio demo project
    intended to be called from a browser-based front-end demo.
    TODO: restrict allowed origins to specific domains before production use.

Run locally:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI: http://localhost:8000/docs
"""

import io
import os
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

# ── Project root on sys.path ─────────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.dataset import get_eval_transforms
from api.model_loader import (
    API_VERSION,
    MODEL_ARCHITECTURE,
    build_model_for_inference,
)
from api.schemas import ErrorResponse, HealthResponse, PredictionResponse


# ─── Constants ───────────────────────────────────────────────────────────────

# Allowed MIME types for uploaded images.
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Maximum allowed upload size in bytes (10 MB).
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


# ─── Lifespan: load model once at startup ────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    FastAPI lifespan context manager — runs startup and shutdown logic.

    Model loading happens here so that:
      1. The server refuses to start if the checkpoint or DATA_ROOT are
         misconfigured, making the failure obvious at deploy time.
      2. The model lives in app.state, which is the FastAPI-idiomatic way to
         share request-scoped-but-process-global objects.
      3. There is exactly one model copy in memory regardless of how many
         concurrent requests are in flight.
    """
    print("[startup] Loading model...")
    model, class_names, device = build_model_for_inference()
    app.state.model       = model
    app.state.class_names = class_names
    app.state.device      = device
    print(
        f"[startup] Model ready — arch={MODEL_ARCHITECTURE} | "
        f"classes={len(class_names)} | device={device}"
    )
    yield
    # Shutdown hook (nothing to clean up for a stateless inference model)
    print("[shutdown] VisionServe shutting down.")


# ─── App setup ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="VisionServe API",
    description=(
        "Plant disease classification REST API. "
        "Upload a leaf image to POST /predict and receive the predicted "
        "disease class with confidence score. "
        "Trained on the PlantVillage dataset (38 classes, 14 crop species)."
    ),
    version=API_VERSION,
    lifespan=lifespan,
    # Swagger UI and ReDoc are enabled by default — do NOT set docs_url=None.
)

# ── CORS ─────────────────────────────────────────────────────────────────────
# TODO: restrict allow_origins to specific domains before production use.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description=(
        "Returns the service status, active model architecture, number of "
        "output classes, and API version. Use this to confirm the model "
        "loaded correctly before sending prediction requests."
    ),
    tags=["Monitoring"],
)
async def health(request: Request) -> HealthResponse:
    """
    Liveness check.

    Returns 200 with model metadata when the service is healthy.
    If the model failed to load at startup, the server will not have
    started and this endpoint will not be reachable.
    """
    return HealthResponse(
        status="healthy",
        model=MODEL_ARCHITECTURE,
        num_classes=len(request.app.state.class_names),
        version=API_VERSION,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid or corrupted image file."},
        413: {"model": ErrorResponse, "description": "File exceeds the 10 MB size limit."},
        422: {"model": ErrorResponse, "description": "Unsupported file type."},
    },
    summary="Predict plant disease from a leaf image",
    description=(
        "Upload a leaf photograph (JPEG, PNG, or WebP) as multipart/form-data "
        "with field name **image**. Returns the predicted disease class and "
        "softmax confidence. "
        "Constraints: max 10 MB; must be a valid image (not a renamed binary)."
    ),
    tags=["Inference"],
)
async def predict(
    request: Request,
    image: UploadFile = File(..., description="Leaf image file (JPEG, PNG, or WebP)."),
) -> PredictionResponse:
    """
    Run plant disease classification on an uploaded leaf image.

    Validation pipeline (order matters):
      1. Content-type check  — cheapest; rejects wrong MIME before any I/O.
      2. File-size check     — avoids reading oversized files into memory.
      3. PIL decode          — catches corrupt/truncated images.
      4. Preprocess          — apply eval transforms (resize, normalize).
      5. Inference           — forward pass under torch.no_grad().
      6. Softmax + argmax    — extract top-1 class and confidence.
    """
    # ── 1. Content-type validation ────────────────────────────────────────────
    # image.content_type is derived from the multipart Content-Type header.
    # Reject anything that isn't a supported image MIME type early so we
    # don't waste I/O on clearly wrong file types.
    content_type = (image.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Unsupported file type: '{content_type}'. "
                f"Accepted types: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}."
            ),
        )

    # ── 2. File-size validation ───────────────────────────────────────────────
    # Read the entire file into memory; check size before handing to PIL.
    # We cap at MAX_FILE_SIZE_BYTES (10 MB) to protect against accidentally
    # uploaded large files consuming server memory.
    raw_bytes = await image.read()
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size {len(raw_bytes) / (1024 * 1024):.1f} MB exceeds "
                f"the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit."
            ),
        )

    # ── 3. PIL decode ─────────────────────────────────────────────────────────
    # PIL.UnidentifiedImageError is raised for completely corrupt or
    # non-image binary files that slipped past the content-type check
    # (e.g., a renamed .exe with image/jpeg content-type).
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        )
    except Exception as exc:
        # Catch any other PIL decode errors (truncated JPEG, unsupported mode, etc.)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not decode image: {exc}",
        )

    # ── 4. Preprocess ─────────────────────────────────────────────────────────
    # get_eval_transforms() returns the EXACT same pipeline used during
    # training validation/test:  Resize(224×224) → ToTensor → ImageNet Normalize.
    # Using any other transform here would be a train/serve skew bug:
    # the model was calibrated on inputs normalised with these exact stats.
    transform = get_eval_transforms()
    input_tensor = transform(pil_image)          # shape: [3, 224, 224]
    input_tensor = input_tensor.unsqueeze(0)     # shape: [1, 3, 224, 224]

    # ── 5. Inference ──────────────────────────────────────────────────────────
    model  = request.app.state.model
    device = request.app.state.device

    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        logits = model(input_tensor)             # shape: [1, num_classes]

    # ── 6. Softmax + argmax ───────────────────────────────────────────────────
    probs      = F.softmax(logits, dim=1)        # shape: [1, num_classes]
    confidence = float(probs.max().item())
    class_idx  = int(probs.argmax(dim=1).item())

    class_names = request.app.state.class_names
    class_name  = class_names[class_idx]

    return PredictionResponse(
        class_name=class_name,
        confidence=round(confidence, 6),
        model=MODEL_ARCHITECTURE,
    )
