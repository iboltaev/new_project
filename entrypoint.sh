#!/bin/bash
# Воркер vast serverless: сначала ComfyUI, потом HTTP-роут на 8080.
# ComfyUI поднимается отдельным процессом (он тяжёлый, а воркер лёгкий).
set -e

COMFY_DIR="${COMFY_DIR:-/comfyui}"
COMFY_PORT="${COMFY_PORT:-8188}"
export COMFY_URL="http://127.0.0.1:${COMFY_PORT}"

# Модели лежат в образе - ComfyUI должен их видеть.
if [ ! -f "${COMFY_DIR}/extra_model_paths.yaml" ]; then
  printf "diffusion_models: models/unet/\nunet: models/unet/\nvae: models/vae/\ntext_encoders: models/clip/\nclip: models/clip/\ndetection: models/ultralytics/detect/\n" > "${COMFY_DIR}/extra_model_paths.yaml"
fi

# Случайный порт для ComfyUI, чтобы не конфликтовать.
cd "${COMFY_DIR}"
python main.py --listen 127.0.0.1 --port "${COMFY_PORT}" > /tmp/comfy.log 2>&1 &
COMFY_PID=$!

echo "[entrypoint] ComfyUI pid=${COMFY_PID}, ждём ответа"
for i in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:${COMFY_PORT}/system_stats" > /dev/null 2>&1; then
    echo "[entrypoint] ComfyUI поднялся"
    break
  fi
  if ! kill -0 "${COMFY_PID}" 2>/dev/null; then
    echo "[entrypoint] ComfyUI упал, лог:"
    tail -40 /tmp/comfy.log
    exit 1
  fi
  sleep 2
done

# Отладочные кадры ноды: путь из env (на vast тома нет -> /tmp).
mkdir -p "${DBG_DIR:-/tmp/cropsqmask}"

exec python /comfyui/worker/worker.py
