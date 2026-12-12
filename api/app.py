"""HTTP inference API for the HAR models (FastAPI).

Run:   HAR_MODEL=robust uvicorn api.app:app --host 0.0.0.0 --port 8000
Docs:  /docs (Swagger UI), /openapi.json; written spec in api/README.md.

The model (HAR_MODEL = base | robust | path to a .pkl, as for infer.py) is loaded once at startup. Every row is
handled on its own with the same rules as infer.py: inf / |x| >= 1e3 -> missing, missing cells are handled by the
model's preprocessor, a row that is empty or constant gets the fallback label. Nothing about a request is stored.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Annotated, Optional  # noqa: E402

import numpy as np  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import infer  # noqa: E402  (shared parsing / sanitizing rules)

API_VERSION = "1.0.0"
CLASSES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
N = infer.N_FEATURES
MAX_BATCH = int(os.environ.get("HAR_MAX_BATCH", "10000"))
MAX_UPLOAD_BYTES = 1_000_000

Row = Annotated[list[Optional[float]], Field(min_length=N, max_length=N,
                                             description="the 561 features in dataset order; null = missing")]


class PredictRequest(BaseModel):
    features: Row
    return_proba: bool = False


class BatchRequest(BaseModel):
    rows: Annotated[list[Row], Field(min_length=1)]
    return_proba: bool = False


class Prediction(BaseModel):
    label: int = Field(description="0..5")
    activity: str
    proba: Optional[list[float]] = Field(None, description="class probabilities in label order (if requested)")
    fallback: bool = Field(description="true if the row was empty or constant and got the fallback label")
    warnings: list[str] = []


class PredictResponse(Prediction):
    latency_ms: float = Field(description="preprocessing + inference time on the server")


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    latency_ms: float


class ModelInfo(BaseModel):
    name: str
    file: str
    config: str
    trained_on: str
    classes: list[str]
    n_features: int
    study_metrics: dict
    api_version: str


STATE = {}


def load_model():
    choice = os.environ.get("HAR_MODEL", "base")
    path = infer.MODELS.get(choice, Path(choice))
    with open(path, "rb") as fh:
        model = pickle.load(fh)
    model.set_threads(1)
    for _ in range(20):                    # warm-up: one-off allocation / lazy-init costs
        model.predict_row(model.warmup_row)
    prep = next(iter(model.preps.values()))
    name = choice if choice in infer.MODELS else {"model": "base", "model_robust": "robust"}.get(path.stem, path.stem)
    STATE.update(model=model, prep=prep, keep=prep.keep_, name=name, path=path)


@asynccontextmanager
async def lifespan(app):
    load_model()
    yield
    STATE.clear()


app = FastAPI(title="HAR inference API", version=API_VERSION, lifespan=lifespan,
              description="Human activity recognition from the 561 precomputed smartphone features.")


def predict_one(x, return_proba, warnings=()):
    x = infer.sanitize(np.asarray(x, np.float64))
    warnings = list(warnings)
    if infer.is_dead(x, STATE["keep"]):
        warnings.append("row is empty or constant; fallback label")
        y, p, fb = infer.FALLBACK_LABEL, None, True
    else:
        fb = False
        if return_proba:
            p = STATE["model"].predict_proba_row(x)
            y = int(p.argmax())
            p = [round(float(v), 6) for v in p]
        else:
            y, p = STATE["model"].predict_row(x), None
        if np.isnan(x).any():
            warnings.append(f"{int(np.isnan(x).sum())} missing or invalid cells")
    return Prediction(label=y, activity=CLASSES[y], proba=p, fallback=fb, warnings=warnings)


def _nan(row):
    return [np.nan if v is None else v for v in row]


@app.get("/health")
def health():
    return {"status": "ok" if "model" in STATE else "loading", "model": STATE.get("name")}


@app.get("/v1/model", response_model=ModelInfo)
def model_info():
    meta = STATE["model"].meta
    return ModelInfo(name=STATE["name"], file=STATE["path"].name, config=str(meta.get("config", "")),
                     trained_on=str(meta.get("trained_on", "")), classes=CLASSES, n_features=N,
                     study_metrics=meta.get("study_metrics", {}), api_version=API_VERSION)


@app.post("/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    p = predict_one(_nan(req.features), req.return_proba)
    return PredictResponse(**p.model_dump(), latency_ms=round((time.perf_counter() - t0) * 1e3, 3))


@app.post("/v1/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    if len(req.rows) > MAX_BATCH:
        raise HTTPException(413, f"at most {MAX_BATCH} rows per request")
    t0 = time.perf_counter()
    preds = [predict_one(_nan(r), req.return_proba) for r in req.rows]
    return BatchResponse(predictions=preds, latency_ms=round((time.perf_counter() - t0) * 1e3, 3))


@app.post("/v1/predict/csv", response_model=PredictResponse)
async def predict_csv(file: UploadFile = File(..., description="one sample, in any layout infer.py accepts"),
                      return_proba: bool = Query(False)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    name = file.filename or "upload.csv"
    try:
        vals, header = infer.parse_text(raw.decode("utf-8", errors="replace"), name)
        stem = Path(name).stem
        x = infer.to_features(vals, header, STATE["prep"], int(stem) if stem.isdigit() else None, name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    t0 = time.perf_counter()
    p = predict_one(x, return_proba)
    return PredictResponse(**p.model_dump(), latency_ms=round((time.perf_counter() - t0) * 1e3, 3))
