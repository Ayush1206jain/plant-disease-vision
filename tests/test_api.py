"""
test_api.py — Integration Tests for VisionServe FastAPI Endpoints
==================================================================

Uses FastAPI's TestClient (backed by httpx) to test the API without
running a live server.  The TestClient drives the full ASGI app including
the lifespan startup hook, so the model is genuinely loaded during tests.

Test coverage:
  - GET /health: 200, correct schema fields.
  - POST /predict (valid image): 200, correct response schema.
  - POST /predict (non-image file): 422 Unprocessable Entity.
  - POST /predict (no file): 422 (FastAPI required-field validation).
  - POST /predict (oversized file): 413 Request Entity Too Large.

Synthetic images vs real dataset images:
  Tests use PIL-generated synthetic RGB images rather than requiring the
  full PlantVillage dataset to be on disk.  This keeps tests fast, portable
  (no data dependency), and runnable in CI without a 650 MB dataset.
  The synthetic image is a valid JPEG that PIL can decode, so it exercises
  the full preprocessing pipeline — the only thing missing is realistic
  pixel content, which is irrelevant for schema/contract testing.

Run:
    pytest tests/test_api.py -v
"""

import io
import os
import sys

import pytest
from PIL import Image

# ── Ensure project root is on sys.path ───────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_jpeg_bytes(width: int = 64, height: int = 64) -> bytes:
    """
    Generate a minimal valid JPEG image as bytes using PIL.

    Creates a solid green 64×64 RGB image.  The content is synthetic but
    the encoding is valid, so PIL.Image.open() and the full preprocessing
    pipeline will succeed.

    Parameters
    ----------
    width, height : int
        Image dimensions (default 64×64 — small enough to be fast in tests).

    Returns
    -------
    bytes
        Raw JPEG-encoded image data.
    """
    img = Image.new("RGB", (width, height), color=(34, 139, 34))  # forest green
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    """Generate a minimal valid PNG image as bytes."""
    img = Image.new("RGB", (width, height), color=(100, 160, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """
    Module-scoped TestClient fixture.

    scope="module" means the FastAPI app is started (lifespan runs) once for
    all tests in this file, avoiding per-test model reload overhead.
    The model loads from the checkpoint configured in api/model_loader.py.
    """
    # Import here so sys.path is set up first
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as c:
        yield c


# ─── /health tests ───────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        """GET /health should always return HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_schema(self, client):
        """Response body must match the HealthResponse schema."""
        body = client.get("/health").json()
        assert "status" in body,      "Missing 'status' field"
        assert "model" in body,       "Missing 'model' field"
        assert "num_classes" in body, "Missing 'num_classes' field"
        assert "version" in body,     "Missing 'version' field"

    def test_health_status_value(self, client):
        """status field must be 'healthy' when the model is loaded."""
        body = client.get("/health").json()
        assert body["status"] == "healthy"

    def test_health_num_classes_positive(self, client):
        """num_classes must be a positive integer."""
        body = client.get("/health").json()
        assert isinstance(body["num_classes"], int)
        assert body["num_classes"] > 0

    def test_health_model_string(self, client):
        """model field must be a non-empty string."""
        body = client.get("/health").json()
        assert isinstance(body["model"], str)
        assert len(body["model"]) > 0


# ─── /predict tests ──────────────────────────────────────────────────────────

class TestPredict:

    def test_predict_valid_jpeg_returns_200(self, client):
        """A valid JPEG image upload must return HTTP 200."""
        jpeg_bytes = _make_jpeg_bytes()
        response = client.post(
            "/predict",
            files={"image": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert response.status_code == 200, response.text

    def test_predict_valid_jpeg_schema(self, client):
        """Response body must match PredictionResponse schema."""
        jpeg_bytes = _make_jpeg_bytes()
        body = client.post(
            "/predict",
            files={"image": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        ).json()
        assert "class_name"  in body, "Missing 'class_name'"
        assert "confidence"  in body, "Missing 'confidence'"
        assert "model"       in body, "Missing 'model'"

    def test_predict_confidence_in_range(self, client):
        """Confidence must be a float in [0.0, 1.0]."""
        jpeg_bytes = _make_jpeg_bytes()
        body = client.post(
            "/predict",
            files={"image": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        ).json()
        assert isinstance(body["confidence"], float)
        assert 0.0 <= body["confidence"] <= 1.0

    def test_predict_class_name_is_string(self, client):
        """class_name must be a non-empty string."""
        jpeg_bytes = _make_jpeg_bytes()
        body = client.post(
            "/predict",
            files={"image": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        ).json()
        assert isinstance(body["class_name"], str)
        assert len(body["class_name"]) > 0

    def test_predict_valid_png_returns_200(self, client):
        """PNG uploads should also be accepted and return 200."""
        png_bytes = _make_png_bytes()
        response = client.post(
            "/predict",
            files={"image": ("leaf.png", png_bytes, "image/png")},
        )
        assert response.status_code == 200, response.text

    def test_predict_non_image_file_returns_422(self, client):
        """
        A file with a non-image content-type must return 422.

        Simulates uploading a .txt file (or a misidentified binary) to
        confirm that content-type validation rejects it before PIL parsing.
        """
        response = client.post(
            "/predict",
            files={"image": ("document.txt", b"this is not an image", "text/plain")},
        )
        assert response.status_code == 422, (
            f"Expected 422 for text/plain upload, got {response.status_code}"
        )

    def test_predict_pdf_returns_422(self, client):
        """application/pdf must be rejected with 422."""
        response = client.post(
            "/predict",
            files={"image": ("file.pdf", b"%PDF-1.4 fake pdf content", "application/pdf")},
        )
        assert response.status_code == 422

    def test_predict_no_file_returns_422(self, client):
        """
        Omitting the 'image' field entirely must return 422.

        FastAPI automatically returns 422 for missing required File fields
        (via Pydantic/form validation), so no explicit check is needed in
        the route handler — this test confirms the behaviour is preserved.
        """
        response = client.post("/predict")
        assert response.status_code == 422

    def test_predict_oversized_file_returns_413(self, client):
        """
        A file exceeding MAX_FILE_SIZE_BYTES (10 MB) must return 413.

        We generate 11 MB of synthetic bytes with a valid image/jpeg
        content-type to confirm the size check runs after content-type
        validation and before PIL decode.
        """
        # Generate a real but large JPEG (11 MB worth of pixel data)
        large_image = Image.new("RGB", (3000, 3000), color=(100, 200, 100))
        buf = io.BytesIO()
        large_image.save(buf, format="BMP")        # BMP has no compression → large
        oversized_bytes = buf.getvalue()

        # Only run this test if the synthetic image is actually oversized
        max_bytes = 10 * 1024 * 1024
        if len(oversized_bytes) <= max_bytes:
            pytest.skip(
                "Synthetic image did not exceed 10 MB — increase dimensions."
            )

        response = client.post(
            "/predict",
            files={"image": ("big.bmp", oversized_bytes, "image/jpeg")},
        )
        assert response.status_code == 413, (
            f"Expected 413 for oversized file, got {response.status_code}"
        )

    def test_predict_corrupt_image_returns_400(self, client):
        """
        A file with image/jpeg content-type but corrupt binary data must
        return 400.  This tests the PIL decode error path.
        """
        corrupt_bytes = b"\xff\xd8\xff\xe0corrupt data that is not a valid jpeg"
        response = client.post(
            "/predict",
            files={"image": ("corrupt.jpg", corrupt_bytes, "image/jpeg")},
        )
        # PIL will raise UnidentifiedImageError or similar → 400
        assert response.status_code == 400, (
            f"Expected 400 for corrupt image, got {response.status_code}"
        )

    def test_predict_model_field_matches_health(self, client):
        """The 'model' field in /predict must match the one in /health."""
        health_model = client.get("/health").json()["model"]
        jpeg_bytes = _make_jpeg_bytes()
        predict_model = client.post(
            "/predict",
            files={"image": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        ).json()["model"]
        assert predict_model == health_model
