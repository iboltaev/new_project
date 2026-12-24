# СЛОЙ ПРИЛОЖЕНИЯ (слой 2). Идёт FROM слоя весов: слой весов неизменен,
# поэтому кэшируется на воркерах vast и пересобираться не будет.
# Здесь только то, что меняется: ноды ComfyUI, наши ноды, пути к моделям,
# воркер serverless.
ARG WEIGHTS_IMAGE=ghcr.io/iboltaev/new_project/comfyui-weights:latest
FROM ${WEIGHTS_IMAGE}

WORKDIR /comfyui

# --- GGUF-ноды: UnetLoaderGGUF / CLIPLoaderGGUF ---------------------------
ARG GH_HOST=github.com
ARG GG_OWNER=city96
ARG GG_NAME=comfyui-gguf
RUN rm -rf /comfyui/custom_nodes/${GG_NAME} && git clone --depth 1 https://${GH_HOST}/${GG_OWNER}/${GG_NAME}.git /comfyui/custom_nodes/${GG_NAME} && pip install --no-cache-dir -r /comfyui/custom_nodes/${GG_NAME}/requirements.txt

# --- Препроцессор глубины (нужен для ControlNet Depth) ---------------------
ARG REPO_OWNER=Fannovel16
ARG REPO_NAME=comfyui_controlnet_aux
RUN rm -rf /comfyui/custom_nodes/${REPO_NAME} && git clone --depth 1 https://${GH_HOST}/${REPO_OWNER}/${REPO_NAME}.git /comfyui/custom_nodes/${REPO_NAME} && pip install --no-cache-dir -r /comfyui/custom_nodes/${REPO_NAME}/requirements.txt

# --- Наши ноды: girl_refine_plain (детализация фигур) + vram_trim ---------
COPY custom_nodes/girl_refine_plain /comfyui/custom_nodes/girl_refine_plain
COPY custom_nodes/vram_trim /comfyui/custom_nodes/vram_trim
RUN rm -rf /comfyui/custom_nodes/girl_refine_plain/__pycache__ /comfyui/custom_nodes/vram_trim/__pycache__

# --- Пути к моделям: теперь они ВНУТРИ образа, а не на томе ---------------
# На vast нет сетевого тома, поэтому все модели лежат в образе.
RUN printf 'diffusion_models: models/unet/\nunet: models/unet/\nvae: models/vae/\ntext_encoders: models/clip/\nclip: models/clip/\ndetection: models/ultralytics/detect/\n' > /comfyui/extra_model_paths.yaml

# --- Пути в ноде: детектор и отладочные кадры ---------------------------
# Нода GirlRefinePlain читает детектор из пути detector_path (задаётся
# клиентом) и пишет отладочные кадры в DBG_DIR. На RunPod это был том
# /runpod-volume; на vast тома нет - пишем в /tmp (он есть в контейнере).
ENV DBG_DIR=/tmp/cropsqmask
ENV ALIGN_LOG=/tmp/align_log.jsonl
ENV DETECTOR_PATH=/comfyui/models/ultralytics/detect/yolo11s_640.onnx

# --- Воркер vast serverless: принимает ComfyUI-граф, кладёт картинку ------
# в input, отдаёт результат картинкой. Роут / - стандартный для vast.
COPY worker /comfyui/worker
COPY entrypoint.sh /comfyui/entrypoint.sh
RUN chmod +x /comfyui/entrypoint.sh

EXPOSE 8080
ENTRYPOINT [/comfyui/entrypoint.sh]
