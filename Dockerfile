FROM runpod/worker-comfyui:5.1.0-base

WORKDIR /comfyui

ENV HF_HOME=/runpod-volume/hf_cache

ARG GH_HOST=github.com
ARG REPO_OWNER=kijai
ARG REPO_NAME=ComfyUI-Florence2

RUN git clone "https://${GH_HOST}/${REPO_OWNER}/${REPO_NAME}.git" "/comfyui/custom_nodes/${REPO_NAME}" && \
    pip install --no-cache-dir -r "/comfyui/custom_nodes/${REPO_NAME}/requirements.txt"

RUN printf "runpod:\n\
  base_path: /runpod-volume/\n\
  diffusion_models: models/diffusion_models/\n\
  unet: models/diffusion_models/\n\
  vae: models/vae/\n\
  text_encoders: models/text_encoders/\n\
  clip: models/text_encoders/\n\
  LLM: models/LLM/\n" > /comfyui/extra_model_paths.yaml

