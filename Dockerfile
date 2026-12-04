# Gateway image. Light, stateless, no GPU. The engine runs the official vLLM image
# (see docker-compose.yml and deploy/), not this one.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install only what the gateway and harness need; the heavy engine deps stay out.
COPY requirements.txt ./
RUN pip install --no-cache-dir \
      "fastapi>=0.115,<0.200" \
      "uvicorn[standard]>=0.34,<0.40" \
      "httpx>=0.28,<0.29" \
      "prometheus-client>=0.21,<0.24" \
      "pyyaml>=6.0.2,<7.0"

# App code. No secrets are copied in; everything is read from the environment.
COPY gateway/ ./gateway/
COPY harness/ ./harness/
COPY loadtest/slo.yaml ./loadtest/slo.yaml

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

# Kubernetes probes hit /health and /ready; see deploy/gateway-deployment.yaml.
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8080/health').status_code==200 else 1)"

CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
