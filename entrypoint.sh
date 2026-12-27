#!/bin/bash
# Воркер vast serverless (PyWorker):
#   1) ComfyUI            - локально на 8188, тяжёлый процесс;
#   2) server модели      - локально на 9999, наш RunPod-протокол;
#   3) PyWorker (worker.py) - публичный порт воркера, его видит автоскейлер.
set -e

COMFY_DIR="${COMFY_DIR:-/comfyui}"
COMFY_PORT="${COMFY_PORT:-8188}"
MODEL_SERVER_PORT="${MODEL_SERVER_PORT:-9999}"
MODEL_LOG_FILE="${MODEL_LOG_FILE:-/tmp/model_ready.log}"
export COMFY_URL="http://127.0.0.1:${COMFY_PORT}"
export MODEL_SERVER_PORT

# Модели лежат в образе - ComfyUI должен их видеть.
if [ ! -f "${COMFY_DIR}/extra_model_paths.yaml" ]; then
  printf "diffusion_models: models/unet/\nunet: models/unet/\nvae: models/vae/\ntext_encoders: models/clip/\nclip: models/clip/\ndetection: models/ultralytics/detect/\n" > "${COMFY_DIR}/extra_model_paths.yaml"
fi

# Лог готовности модели: по нему PyWorker ждёт загрузки.
: > "${MODEL_LOG_FILE}"

# Случайный порт для ComfyUI, чтобы не конфликтовать.
cd "${COMFY_DIR}"
python main.py --listen 127.0.0.1 --port "${COMFY_PORT}" > /tmp/comfy.log 2>&1 &
COMFY_PID=$!

echo "[entrypoint] ComfyUI pid=${COMFY_PID}, ждём ответа"
READY=0
for i in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:${COMFY_PORT}/system_stats" > /dev/null 2>&1; then
    echo "[entrypoint] ComfyUI поднялся"
    READY=1
    break
  fi
  if ! kill -0 "${COMFY_PID}" 2>/dev/null; then
    echo "[entrypoint] ComfyUI упал, лог:"
    tail -40 /tmp/comfy.log
    echo "COMFY_FAILED" >> "${MODEL_LOG_FILE}"
    exit 1
  fi
  sleep 2
done
if [ "${READY}" != "1" ]; then
  echo "[entrypoint] ComfyUI не ответил за 10 минут"
  echo "COMFY_FAILED" >> "${MODEL_LOG_FILE}"
  exit 1
fi

# Отладочные кадры ноды: путь из env (на vast тома нет -> /tmp).
mkdir -p "${DBG_DIR:-/tmp/cropsqmask}"

# Локальный сервер модели (RunPod-протокол), к которому ходит PyWorker.
python /comfyui/worker/model_server.py >> /tmp/model_server.log 2>&1 &
MODEL_PID=$!
echo "[entrypoint] model server pid=${MODEL_PID}"

for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${MODEL_SERVER_PORT}/health" > /dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "COMFY_READY" >> "${MODEL_LOG_FILE}"
echo "[entrypoint] модель готова, запускаем PyWorker"

# --- окружение PyWorker --------------------------------------------------
# Платформа vast для serverless-инстанса задаёт SERVERLESS, CONTAINER_ID,
# PUBLIC_IPADDR, VAST_TCP_PORT_<порт>, WORKER_PORT, REPORT_ADDR. Но наш
# образ - не vast base image, часть переменных ставим сами.
export WORKER_PORT="${WORKER_PORT:-3000}"
export REPORT_ADDR="${REPORT_ADDR:-https://run.vast.ai}"

# Воркер слушает HTTPS: сертификат подписывает консоль vast на инстанс.
# Без USE_SSL=true framework поднимает сервер без TLS - клиент такой URL
# не примет.
if [ "${USE_SSL:-true}" = "true" ]; then
  if [ ! -f /etc/instance.crt ]; then
    if [ -z "${CONTAINER_ID:-}" ]; then
      echo "[entrypoint] нет CONTAINER_ID - сертификат не подписать, TLS выключаем"
      export USE_SSL=false
    else
      cat > /tmp/openssl-san.cnf <<'EOF'
[req]
default_bits       = 2048
distinguished_name = dn
req_extensions     = v3_req
prompt             = no
[dn]
C  = US
ST = CA
CN = pyworker.vast.ai
[v3_req]
basicConstraints = CA:FALSE
keyUsage         = nonRepudiation, digitalSignature, keyEncipherment
subjectAltName   = @alt_names
[alt_names]
IP.1 = 0.0.0.0
EOF
      if openssl req -newkey rsa:2048 -nodes -sha256 \
           -keyout /etc/instance.key -out /etc/instance.csr -config /tmp/openssl-san.cnf; then
        code=$(curl -sS -o /etc/instance.crt -w '%{http_code}' \
          --header 'Content-Type: application/octet-stream' \
          --data-binary @/etc/instance.csr \
          -X POST "https://console.vast.ai/api/v0/sign_cert/?instance_id=${CONTAINER_ID}")
        echo "[entrypoint] sign_cert -> ${code}"
        if [ "${code}" -lt 200 ] || [ "${code}" -ge 300 ]; then
          rm -f /etc/instance.crt
          echo "[entrypoint] сертификат не подписан, TLS выключаем"
          export USE_SSL=false
        fi
      else
        export USE_SSL=false
      fi
    fi
  fi
else
  export USE_SSL=false
fi
echo "[entrypoint] WORKER_PORT=${WORKER_PORT} USE_SSL=${USE_SSL} REPORT_ADDR=${REPORT_ADDR}"

exec python /comfyui/worker/worker.py
