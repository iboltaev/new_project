FROM runpod/worker-comfyui:5.10.0-base

WORKDIR /comfyui

# Препроцессор глубины - нужен для ControlNet Depth (Depth_Anything_V2_Preprocessor)
ARG GH_HOST=github.com
ARG REPO_OWNER=Fannovel16
ARG REPO_NAME=comfyui_controlnet_aux
RUN rm -rf "/comfyui/custom_nodes/${REPO_NAME}" && \
    git clone --depth 1 "https://${GH_HOST}/${REPO_OWNER}/${REPO_NAME}.git" "/comfyui/custom_nodes/${REPO_NAME}" && \
    pip install --no-cache-dir -r "/comfyui/custom_nodes/${REPO_NAME}/requirements.txt"

# Загрузка GGUF-моделей Qwen (UnetLoaderGGUF / CLIPLoaderGGUF)
ARG GG_OWNER=city96
ARG GG_NAME=comfyui-gguf
RUN rm -rf "/comfyui/custom_nodes/${GG_NAME}" && \
    git clone --depth 1 "https://${GH_HOST}/${GG_OWNER}/${GG_NAME}.git" "/comfyui/custom_nodes/${GG_NAME}" && \
    pip install --no-cache-dir -r "/comfyui/custom_nodes/${GG_NAME}/requirements.txt"

# Модели лежат на network volume, воркер монтирует его в /runpod-volume.
# Базовый образ уже кладёт сюда свой extra_model_paths.yaml - расширяем его
# (добавляем diffusion_models/text_encoders для GGUF-лоадеров city96).
# + custom_nodes: чтобы наши ноды можно было обновлять на томе без пересборки образа.
# + detection: YuNet-детектор лиц для ноды FaceRefine.
RUN mkdir -p /runpod-volume/models/unet /runpod-volume/models/clip /runpod-volume/models/vae \
             /runpod-volume/models/loras /runpod-volume/models/controlnet \
             /runpod-volume/models/checkpoints /runpod-volume/models/clip_vision \
             /runpod-volume/models/detection /runpod-volume/custom_nodes \
    && printf "runpod:\n\
  base_path: /runpod-volume/\n\
  diffusion_models: models/unet/\n\
  unet: models/unet/\n\
  vae: models/vae/\n\
  text_encoders: models/clip/\n\
  clip: models/clip/\n\
  clip_vision: models/clip_vision/\n\
  checkpoints: models/checkpoints/\n\
  loras: models/loras/\n\
  controlnet: models/controlnet/\n\
  embeddings: models/embeddings/\n\
  upscale_models: models/upscale_models/\n\
  configs: models/configs/\n\
  detection: models/detection/\n\
  custom_nodes: custom_nodes/\n" > /comfyui/extra_model_paths.yaml
