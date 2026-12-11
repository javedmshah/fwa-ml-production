# Standalone FWA scorer image (M3 containerization).
# Build from the REPO ROOT so src/ and the exported model are in the build context:
#   python scripts/m3_pipeline.py --artifacts artifacts      # exports artifacts/scorer/
#   docker build -f scorer/Dockerfile -t fwa-scorer:local .
#   docker run --rm -p 8080:8080 fwa-scorer:local
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/model \
    PORT=8080

WORKDIR /app
COPY scorer/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Feature and model code is shared with training (no training-serving skew).
COPY src/fwa /app/fwa
COPY scorer/app.py /app/app.py
# Model, metadata and scoring cohort exported by the pipeline (never committed to Git).
COPY artifacts/scorer/ /app/model/

# Run as a non-root user.
RUN useradd --create-home --uid 10001 scorer && chown -R scorer /app
USER scorer

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
