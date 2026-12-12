# HAR inference API — specification (v1.0.0)

An HTTP service around the trained HAR models. It takes the 561 precomputed smartphone features of one window
and returns the activity. The machine-readable spec is served by the running app at `/openapi.json`, and an
interactive version at `/docs`.

## Running it

```bash
# Docker (one model per image; the robust T4 model by default)
docker build -f Dockerfile.api -t har-api .
docker build -f Dockerfile.api --build-arg MODEL_FILE=model.pkl -t har-api-base .   # base T3 model
docker run --rm -p 8000:8000 har-api                                                  # -> http://localhost:8000/docs

# Local
pip install -r requirements-api.txt
HAR_MODEL=robust uvicorn api.app:app --host 0.0.0.0 --port 8000
```

| setting | meaning | default |
|---|---|---|
| `HAR_MODEL` | `base` (`models/model.pkl`), `robust` (`models/model_robust.pkl`) or a path to a `.pkl` | `base` locally; the baked-in file in Docker |
| `HAR_MAX_BATCH` | maximum rows per batch request | `10000` |

The model is loaded and warmed up once at startup. The service runs one worker on one thread per request
(prediction is CPU-bound and takes about 2–5 ms). For more throughput, run more containers or `--workers N`;
each worker holds its own copy of the model (about 50–75 MB).

## Labels

| label | activity |
|---|---|
| 0 | walking |
| 1 | walking_upstairs |
| 2 | walking_downstairs |
| 3 | sitting |
| 4 | standing |
| 5 | laying |

## Endpoints

### `GET /health`
`200 {"status": "ok", "model": "robust"}`. Use it for liveness and readiness checks; the Docker image has a
built-in HEALTHCHECK on it.

### `GET /v1/model`
Metadata of the loaded model: `name`, `file`, `config`, `trained_on`, `classes`, `n_features` (561),
`study_metrics` (from the offline evaluation) and `api_version`.

### `POST /v1/predict`
One sample.

```json
{"features": [0.2885, -0.0203, null, "... 561 values in dataset column order ..."], "return_proba": true}
```

`features` must have exactly 561 entries. `null` marks a missing cell. Response:

```json
{"label": 2, "activity": "walking_downstairs",
 "proba": [0.042, 0.118, 0.826, 0.003, 0.009, 0.001],
 "fallback": false, "warnings": [], "latency_ms": 2.56}
```

- `proba` is filled in only when `return_proba` is true: the ensemble's averaged class probabilities, in label
  order. `label` is their argmax.
- `latency_ms` is preprocessing plus inference on the server, excluding network and JSON overhead.
- `warnings` notes missing or invalid cells that were handled.

### `POST /v1/predict/batch`
Several samples: `{"rows": [[561 values], ...], "return_proba": false}` (1 to `HAR_MAX_BATCH` rows). Each row is
predicted independently, exactly as `/v1/predict` would, so no row affects another (no pooled statistics).
Response: `{"predictions": [<prediction>, ...], "latency_ms": <total>}`.

### `POST /v1/predict/csv`
`multipart/form-data` with one file field `file` (at most 1 MB), and optionally `?return_proba=true`. The file is
read with the same parser as `infer.py`:
- separators `,`, `;` or tab, optional quotes;
- an optional header row (columns named `0`–`560`, matched by name);
- one value per line;
- 562 values: a leading index or trailing label is detected and dropped.

If the file has several data rows, the first is used. The response is the same as for `/v1/predict`.

## Input handling (identical to `infer.py`)

| input | handling |
|---|---|
| `null`, NaN, ±inf, \|x\| ≥ 1000 | treated as a missing cell |
| robust model: cells far outside the training range of their window | flagged as missing, then filled from the 10 nearest training rows |
| base model: missing cells | ignored by the window standardization, then set to the training mean |
| a row that is under 20% present, or constant | `fallback: true`, label 5 (training-majority class), no `proba` |

## Errors

| status | when |
|---|---|
| `422` | wrong number of features, non-numeric values, empty batch, unreadable or empty CSV (FastAPI validation format, or `{"detail": "..."}`) |
| `413` | more than `HAR_MAX_BATCH` rows, or an upload over 1 MB |

## Guarantees and limits

- **Same predictions as offline.** For the same model file, `/v1/predict` and `/v1/predict/batch` return exactly
  `model.predict`'s labels. `tests/test_api.py` checks this on both models, along with missing cells, invalid
  values, dead rows, CSV layouts and error codes. Run it with `HAR_MODEL=robust python -m pytest tests/test_api.py`.
- **Stateless.** Nothing about a request is stored or logged beyond uvicorn's access log.
- **No authentication or TLS.** Put the service behind a reverse proxy or gateway before exposing it outside a
  trusted network.
- **Expected accuracy** is the offline estimate in the main readme (leave one device out). On a new device or
  corrupted input it is lower; see the robust model section.
