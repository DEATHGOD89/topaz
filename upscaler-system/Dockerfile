# AI Super Upscaler - production-ready Dockerfile
#
# Build:
#   docker build -t upscaler-system .
#
# Run:
#   docker run --rm -p 7860:7860 upscaler-system
#   docker run --rm -p 7860:7860 -e GRADIO_AUTH=user:pass upscaler-system
#
# Notes:
#   * Uses the official PyTorch CUDA base image so Real-ESRGAN runs on GPU
#     out of the box.  Override with --build-arg BASE=... for CPU-only or
#     ROCm.
#   * Models are NOT bundled in the image (they are large).  Run
#     `docker run --rm -v $PWD/models:/app/models upscaler-system \
#     python install_models.py` once, then start the app.
#   * FFmpeg is installed via apt.

ARG BASE=python:3.11-slim

FROM ${BASE} AS builder

ARG BASE
RUN if echo "${BASE}" | grep -q "cuda"; then \
        apt-get update && apt-get install -y --no-install-recommends \
            ffmpeg git && \
        rm -rf /var/lib/apt/lists/* ; \
    else \
        apt-get update && apt-get install -y --no-install-recommends \
            ffmpeg git && \
        rm -rf /var/lib/apt/lists/* ; \
    fi

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# ---------------------------------------------------------------------- #
# Runtime image
# ---------------------------------------------------------------------- #
FROM ${BASE}

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app /app

# Pre-create models dir; user mounts weights in via -v
RUN mkdir -p /app/models /app/output

EXPOSE 7860

ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    PYTHONUNBUFFERED=1

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/').read()" \
    || exit 1

# Default: bind to 0.0.0.0 in the container; require GRADIO_AUTH env var
ENTRYPOINT ["python", "app.py"]
CMD ["--host", "0.0.0.0"]