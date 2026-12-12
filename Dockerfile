# Hosted BeanTrace intake for Google Cloud Run (or any container host).
# Storage is an S3-compatible bucket (Cloudflare R2): see docs/hosting.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app
COPY requirements-container.txt .
RUN pip install -r requirements-container.txt

COPY app.py .
COPY src/ src/
COPY models/ models/

RUN useradd --create-home --uid 10001 beantrace
USER beantrace

# One worker keeps the model loaded once; threads serve the phone uploads in parallel.
CMD ["sh", "-c", "exec gunicorn --bind :${PORT} --workers 1 --threads 8 --timeout 120 app:app"]
