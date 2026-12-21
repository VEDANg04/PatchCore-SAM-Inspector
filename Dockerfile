# The web page and API in a container. Ollama stays outside, on the host computer.
# Start it with docker compose (see docker-compose.yml), not by hand.
FROM python:3.14-slim

# OpenCV needs these two system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# Packages first and code last: after a code change, Docker reuses the slow package layers.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src ./src
COPY app ./app

# Do not run as root. The app only writes to these folders.
RUN useradd --create-home inspector \
    && mkdir -p results models/references /home/inspector/.cache/huggingface \
    && chown -R inspector results models /home/inspector
USER inspector

ENV PYTHONPATH=/srv/src PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
