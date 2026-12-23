FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY pyproject.toml README.md ./
COPY services ./services
COPY src ./src

RUN pip install --no-cache-dir \
    "fastapi>=0.110,<1.0" \
    "opentelemetry-api==1.28.2" \
    "opentelemetry-exporter-otlp-proto-grpc==1.28.2" \
    "opentelemetry-instrumentation-fastapi==0.49b2" \
    "opentelemetry-instrumentation-httpx==0.49b2" \
    "opentelemetry-sdk==1.28.2" \
    "pydantic>=2.7,<3.0" \
    "httpx>=0.27,<1.0" \
    "uvicorn[standard]>=0.29,<1.0"

CMD ["python", "-m", "uvicorn", "services.simulated.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
