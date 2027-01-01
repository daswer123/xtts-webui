FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG INSTALL_PLUGINS=0

COPY requirements.txt requirements-plugins.txt ./

RUN pip install --upgrade pip && \
    pip install torch torchaudio --index-url "${TORCH_INDEX_URL}" && \
    pip install -r requirements.txt && \
    if [ "${INSTALL_PLUGINS}" = "1" ]; then pip install -r requirements-plugins.txt; fi

COPY . .

EXPOSE 8010

CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8010", "--no-browser"]
