# Aiera Care backend for a Hugging Face Docker Space.
# It builds the backend straight from the public GitHub repository, so the Space only needs this file and README.md.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/home/user/.local/bin:$PATH \
    AIERA_MODEL_DIR=/home/user/models \
    HF_HOME=/home/user/models/hf \
    DATABASE_URL=sqlite:////home/user/data/aiera.db \
    AIERA_CORS_ORIGINS=https://aiera-care.vercel.app,http://localhost:4173

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Spaces as user 1000.
RUN useradd -m -u 1000 user && mkdir -p /home/user/models /home/user/data /home/user/app \
    && chown -R user:user /home/user
USER user
WORKDIR /home/user/app

# Always the latest backend from GitHub (the repository must be public).
ARG REPO=https://github.com/Arshath015/aiera-care.git
RUN git clone --depth 1 "$REPO" /home/user/repo && cp -r /home/user/repo/backend/. /home/user/app/ && rm -rf /home/user/repo
RUN pip install --user -r requirements.txt

# Public voice models (not secrets). A failed download never blocks the build or the app.
RUN (curl -fL --retry 3 -o /home/user/models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx \
     && curl -fL --retry 3 -o /home/user/models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin \
     || echo "Kokoro model download skipped")
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')" \
    || echo "Whisper model download skipped"

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
