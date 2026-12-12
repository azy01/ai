# 1. Base image: slim Debian + Python 3.11 (prebuilt wheels for pandas/chromadb)
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy ONLY requirements first to take advantage of Docker layer caching
COPY requirements.txt .

# 4. Install CPU-only PyTorch & deps using BuildKit pip cache (fast rebuilds if requirements.txt changes)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# 5. Copy code and create a non-root user for security
COPY . .
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

# 6. Document the port FastAPI listens on
EXPOSE 8000

# 7. Healthcheck so Docker knows when FastAPI is actually ready to serve traffic
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1

# 8. Start Uvicorn bound to 0.0.0.0 so host port mapping can reach it
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
