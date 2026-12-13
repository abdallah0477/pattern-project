# Robust HAR inference image (model: models/model.pkl, C_ens).
# Build:  docker build -t har .
# Run:    mkdir -p out && docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data:ro" -v "$PWD/out:/out" har /data
#         -> out/results.txt and out/time.txt
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# xgboost-cpu is the same library as xgboost without the ~300 MB CUDA/NCCL dependency
COPY requirements.txt .
RUN grep -v '^xgboost' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt xgboost-cpu==3.4.1 \
 && rm /tmp/req.txt

COPY src/ src/
COPY models/model.pkl models/model.pkl
COPY infer.py .

# results.txt and time.txt are written to the working directory
WORKDIR /out
ENTRYPOINT ["python", "/app/infer.py"]
CMD ["/data"]
