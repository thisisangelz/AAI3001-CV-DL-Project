FROM python:3.12-slim-bookworm

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu118
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    HOME=/home/chimpwatch HF_HOME=/home/chimpwatch/.cache/huggingface \
    CANOPY_RUNTIME=/home/chimpwatch/runtime CANOPY_MAX_UPLOAD_MB=100
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 chimpwatch
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX}" torch==2.5.1 torchvision==0.20.1 \
    && pip install --no-cache-dir -r requirements-serving.txt
COPY --chown=1000:1000 UI UI
COPY --chown=1000:1000 notebooks notebooks
COPY --chown=1000:1000 calibration calibration
USER 1000
EXPOSE 7860
CMD ["uvicorn", "app:app", "--app-dir", "UI", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
