# syntax=docker/dockerfile:1.7
# One image for api and ingest-worker; compose `command` picks the role.
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
WORKDIR /build
RUN python -m venv /opt/venv
# deps only (cached until pyproject changes); EXTRAS adds ocr/rerank/voice (CPU torch)
ARG EXTRAS="ocr"
COPY pyproject.toml ./
RUN python - <<'PY' > requirements.txt
import os, tomllib
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
deps = list(p["dependencies"])
for e in filter(None, os.environ.get("EXTRAS", "").split(",")):
    deps += p["optional-dependencies"][e.strip()]
print("\n".join(deps))
PY
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

FROM python:${PYTHON_VERSION}-slim AS runtime
LABEL org.opencontainers.image.title="techdocs-copilot" \
      org.opencontainers.image.description="Multimodal RAG copilot for service engineers (kk/ru/en)"
# code runs from /app/src so config.PROJECT_ROOT resolves to /app (data/, models/, var/)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src APP_ENV=prod HF_HUB_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN mkdir -p /app/var /app/models && chown -R app:app /app/var
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "techdocs.api"]
