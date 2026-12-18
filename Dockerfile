# ---- Stage 1: build the React frontend ----
FROM node:20-slim AS frontend
WORKDIR /build
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

# ---- Stage 2: Python backend + built frontend ----
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    XDG_CACHE_HOME=/home/user/.cache \
    NUMBA_CACHE_DIR=/tmp/numba \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# CPU-only PyTorch (the default wheel bundles ~2 GB of CUDA libraries)
RUN pip install --no-cache-dir torch==2.1.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Bake the Whisper model into the image so the first session doesn't download it
RUN python -c "import whisper; whisper.load_model('tiny')"

COPY --chown=user *.py ./
COPY --chown=user --from=frontend /build/dist ./dist

EXPOSE 7860
# ONE worker: the backend keeps a single global session. Threads handle websockets.
CMD gunicorn -k gthread -w 1 --threads 32 --timeout 300 -b 0.0.0.0:${PORT:-7860} wsgi:app
