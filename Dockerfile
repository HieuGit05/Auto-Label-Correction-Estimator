# ALCE V3 hosted demo: FastAPI + built React app in one container (CPU).
#
#   alce build-demo-bundle --output dist/demo-bundle      # once, on a machine with the artifacts
#   docker build -t alce-demo .
#   docker run -p 7860:7860 -e ALCE_DEMO_ACCESS_CODE=... [-e TYPESAFE_API_KEY=...] alce-demo
#
# The image holds no secrets: the password and the TypeSafe key come from the environment.
# See docs/DEPLOY.md (Hugging Face Spaces, any Docker host).

FROM node:22-slim AS frontend
# The demo-mode mocks import the 20 fixture images from ../tests/fixtures/bdd.
WORKDIR /repo/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY tests/fixtures/bdd/ /repo/tests/fixtures/bdd/
COPY frontend/ ./
RUN npm run build

# Same Python and numeric stack as the machine that pickled the V3 estimator (binary_v3 run).
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ALCE_ENV=local \
    ALCE_ROOT=/srv/alce \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    HF_HUB_OFFLINE=1 \
    PORT=7860
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# CPU wheels keep the image about 2 GB smaller than the default CUDA build.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY configs/ configs/
COPY src/ src/
RUN pip install -e ".[api,vision]" \
    numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 scikit-learn==1.9.1 lightgbm==4.7.0
COPY --from=frontend /repo/frontend/dist /app/frontend/dist
COPY dist/demo-bundle/ /srv/alce/
# Hugging Face Spaces run the container as uid 1000; uploads, Jev answers and logs are written.
RUN useradd --create-home --uid 1000 alce \
    && mkdir -p /srv/alce/data/web_uploads /srv/alce/data/jev /tmp/ultralytics \
    && chown -R alce:alce /srv/alce /tmp/ultralytics
USER alce
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["sh", "-c", "exec alce serve --web --web-jev --public --host 0.0.0.0 --port ${PORT} --device cpu --frontend-dist /app/frontend/dist --available-images-only"]
