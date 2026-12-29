# MedAgent Backend Container (CPU runtime base; mount external model weights & outputs)
# Ollama runs as an external service reached via OLLAMA_BASE_URL (for Docker Desktop host, e.g. http://host.docker.internal:11434).
# Live `docker build` has NOT been executed here because Docker CLI is not installed in the verification host.

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEDAGENT_PROJECT_ROOT=/app \
    MEDAGENT_HOST=0.0.0.0 \
    MEDAGENT_PORT=8000 \
    MEDAGENT_DEVICE=cpu \
    MEDAGENT_TEMP_DIR=/app/tmp/uploads \
    MEDAGENT_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    OLLAMA_MODEL=llama3.2:3b \
    OLLAMA_NUM_CTX=4096

WORKDIR /app

# Install CPU-only PyTorch wheels first, then lean core runtime dependencies (excludes dev/notebook bloat & torchaudio)
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r /app/requirements.txt

# Copy backend code, knowledge base (open 31-source / 216-chunk index), evaluation modules, and env template
COPY app/ /app/app/
COPY evaluation/ /app/evaluation/
COPY training/ /app/training/
COPY knowledge_base/ /app/knowledge_base/
COPY .env.example /app/.env.example

# Empty mount directories for user-provided weights, processed metadata, and calibration outputs
RUN groupadd --gid 10001 medagent \
    && useradd --uid 10001 --gid medagent --shell /bin/false --create-home medagent \
    && mkdir -p /app/models/checkpoints /app/data/processed /app/outputs /app/tmp/uploads /home/medagent/.cache/huggingface \
    && chown -R medagent:medagent /app /home/medagent

USER medagent
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
