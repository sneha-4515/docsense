FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements-core.txt .
RUN pip install --no-cache-dir -r requirements-core.txt
COPY backend/ .
COPY scripts/ /app/scripts/
# Same MiniLM embedding model as the default setup, run by onnxruntime: no torch, so the image stays small.
# The cross-encoder reranker needs torch and is off here.
ENV DATA_DIR=/app/data EMBEDDING_BACKEND=onnx ENABLE_RERANKER=false
RUN useradd --create-home app && mkdir -p /app/data /home/app/.cache && chown -R app /app/data /home/app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
