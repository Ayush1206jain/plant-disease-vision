# VisionServe API — README
# ========================

# VisionServe API

A FastAPI REST service that classifies plant diseases from leaf images using a
PyTorch model trained on the PlantVillage dataset (38 classes, 14 crop species).

---

## Running Locally

### Prerequisites

Install the API dependencies (adds to the existing `requirements.txt`):

```bash
pip install fastapi uvicorn[standard] python-multipart pillow
```

### Start the Server

From the **project root** (`VisionServe/`):

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

| Flag | Purpose |
|---|---|
| `--reload` | Auto-restart on code changes (development only) |
| `--host 0.0.0.0` | Listen on all network interfaces |
| `--port 8000` | Port to bind (default) |

The server will print:
```
[startup] Loading model...
[model_loader] Device: cpu
[model_loader] CLASS_NAMES_PATH: 'models/class_names_38.json' | 38 classes
[model_loader] Loaded checkpoint '...' | epoch=15 | val_acc=99.83%
[startup] Model ready — arch=resnet18 | classes=38 | device=cpu
```

**Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)  
**ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Endpoints

### GET /health

Returns service liveness status and model metadata.

**curl:**
```bash
curl http://localhost:8000/health
```

**Example response:**
```json
{
  "status": "healthy",
  "model": "resnet18",
  "num_classes": 38,
  "version": "1.0.0"
}
```

---

### POST /predict

Upload a leaf photograph (JPEG, PNG, or WebP) as `multipart/form-data` with
field name `image`. Returns the top-1 predicted disease class and confidence.

**curl (from file):**
```bash
curl -X POST http://localhost:8000/predict \
  -F "image=@/path/to/leaf.jpg;type=image/jpeg"
```

**curl (with verbose output):**
```bash
curl -v -X POST http://localhost:8000/predict \
  -F "image=@leaf.jpg;type=image/jpeg" \
  | python -m json.tool
```

**Example response (200 OK):**
```json
{
  "class_name": "Tomato___Early_blight",
  "confidence": 0.943218,
  "model": "resnet18"
}
```

**Error responses:**

| Status | Trigger | Example body |
|---|---|---|
| `400` | Corrupt/unreadable image | `{"detail": "Invalid or corrupted image file."}` |
| `413` | File > 10 MB | `{"detail": "File size 12.3 MB exceeds the 10 MB limit."}` |
| `422` | Wrong MIME type or missing field | `{"detail": "Unsupported file type: 'text/plain'. Accepted types: image/jpeg, image/png, image/webp."}` |

---

## Switching the Active Model

The API is configured entirely via environment variables — no code changes needed.

| Variable | Default | Description |
|---|---|---|
| `MODEL_ARCHITECTURE` | `resnet18` | `"resnet18"` or `"efficientnet_b0"` |
| `MODEL_CHECKPOINT_PATH` | `models/resnet18_38class_balanced.pth` | Path to `.pth` checkpoint |
| `CLASS_NAMES_PATH` | `models/class_names_38.json` | Path to class names JSON array (falls back to `DATA_ROOT` if absent) |
| `DATA_ROOT` | `dataset/archive/PlantVillage/PlantVillage` | Fallback: dataset root for live directory scan (requires full dataset) |

### Swap to EfficientNet-B0 (once checkpoint is available):

**Linux / macOS:**
```bash
export MODEL_ARCHITECTURE=efficientnet_b0
export MODEL_CHECKPOINT_PATH=models/efficientnet_b0_38class_balanced.pth
export CLASS_NAMES_PATH=models/class_names_38.json
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell):**
```powershell
$env:MODEL_ARCHITECTURE = "efficientnet_b0"
$env:MODEL_CHECKPOINT_PATH = "models/efficientnet_b0_38class_balanced.pth"
$env:CLASS_NAMES_PATH = "models/class_names_38.json"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Docker:**
```bash
docker run -p 8000:8000 \
  -e MODEL_ARCHITECTURE=efficientnet_b0 \
  -e MODEL_CHECKPOINT_PATH=/app/models/efficientnet_b0_38class_balanced.pth \
  -e CLASS_NAMES_PATH=/app/models/class_names_38.json \
  visionserve
```

---

## Running Tests

```bash
pytest tests/test_api.py -v
```

Tests use synthetic PIL-generated images — no PlantVillage dataset required.

---

## Exporting Class Names (recommended before deployment)

The API can load class names from a small JSON file instead of scanning the
full training dataset directory at startup. This is **required for production
containers** where shipping the entire 650 MB dataset is impractical.

**Generate the file once** (run from the project root, with the dataset present):

```bash
python scripts/export_class_names.py \
    --data_root dataset/archive/PlantVillage/PlantVillage \
    --output    models/class_names_38.json
```

Then point the server at it:

```bash
export CLASS_NAMES_PATH=models/class_names_38.json
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The JSON file is a plain sorted array and can be committed to git alongside
the checkpoint reference (or bundled into the Docker image). If `CLASS_NAMES_PATH`
is **not** set, the server falls back to scanning `DATA_ROOT` at startup and
logs a warning.

---

## Class Names

The 38 output classes are the alphabetically sorted subdirectory names from the
PlantVillage `color` dataset, matching `torchvision.datasets.ImageFolder` convention.
This ordering is fixed at training time and must not change without retraining.

The canonical source of truth is `models/class_names_38.json` (produced by
`scripts/export_class_names.py`).

Example classes: `Apple___Apple_scab`, `Tomato___Early_blight`,
`Potato___healthy`, `Orange___Haunglongbing_(Citrus_greening)`, …
