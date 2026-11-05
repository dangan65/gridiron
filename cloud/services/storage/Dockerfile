# gridiron-storage. Build from cloud/services (shared requirements.txt):
#   docker build -f storage/Dockerfile -t ghcr.io/dangan65/gridiron-storage:0.2.0 .
FROM python:3.12.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so editing app code doesn't invalidate this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY storage/ .
# /data is where the PersistentVolumeClaim mounts; owned by the app user.
RUN mkdir -p /data && chown 10001 /data
VOLUME /data
# Never run as root inside the container.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log", "--timeout-graceful-shutdown", "10"]
