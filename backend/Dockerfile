# Aiera Care backend (FastAPI + local Whisper speech recognition + local Kokoro voice)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AIERA_MODEL_DIR=/models \
    HF_HOME=/models/hf \
    DATABASE_URL=sqlite:////data/aiera.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Voice models. They are public model files, not secrets. If a download fails the image still builds and the app still
# starts; the voice features then report that the model is missing.
RUN mkdir -p /models /data \
    && (curl -fL --retry 3 -o /models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx \
        && curl -fL --retry 3 -o /models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin \
        || echo "Kokoro model download skipped")
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')" \
    || echo "Whisper model download skipped"

COPY . .

EXPOSE 8017
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '8017'), timeout=4)"
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8017}"]
