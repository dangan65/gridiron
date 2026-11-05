# gridiron-inference. Build from cloud/services (shared requirements.txt):
#   docker build -f inference/Dockerfile -t ghcr.io/dangan65/gridiron-inference:0.2.0 .
FROM python:3.12.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so editing app code doesn't invalidate this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY inference/ .
# Listens on localhost only: the metrics sidecar in the same pod is the way in.
# Never run as root inside the container.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8001", "--no-access-log", "--timeout-graceful-shutdown", "10"]
