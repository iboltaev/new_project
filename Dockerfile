FROM runpod/worker-comfyui:5.1.0-base

WORKDIR /comfyui

ENV HF_HOME=/runpod-volume/hf_cache

ARG GH_HOST=github.com
ARG REPO_OWNER_1=kijai
ARG REPO_NAME_1=ComfyUI-Florence2
ARG REPO_OWNER_2=Fannovel16
ARG REPO_NAME_2=comfyui_controlnet_aux
ARG REPO_OWNER_3=cubiq
ARG REPO_NAME_3=ComfyUI_IPAdapter_plus

RUN git clone "https://${GH_HOST}/${REPO_OWNER_1}/${REPO_NAME_1}.git" "/comfyui/custom_nodes/${REPO_NAME_1}" && \
    pip install --no-cache-dir -r "/comfyui/custom_nodes/${REPO_NAME_1}/requirements.txt"

RUN git clone "https://${GH_HOST}/${REPO_OWNER_2}/${REPO_NAME_2}.git" "/comfyui/custom_nodes/${REPO_NAME_2}" && \
    pip install --no-cache-dir -r "/comfyui/custom_nodes/${REPO_NAME_2}/requirements.txt"

RUN git clone "https://${GH_HOST}/${REPO_OWNER_3}/${REPO_NAME_3}.git" "/comfyui/custom_nodes/${REPO_NAME_3}"

RUN printf "runpod:\n\
  base_path: /runpod-volume/\n\
  checkpoints: models/checkpoints/\n\
  controlnet: models/controlnet/\n\
  ipadapter: models/ipadapter/\n\
  clip_vision: models/clip_vision/\n\
  diffusion_models: models/unet/\n\
  unet: models/unet/\n\
  vae: models/vae/\n\
  text_encoders: models/clip/\n\
  clip: models/clip/\n\
  LLM: models/LLM/\n" > /comfyui/extra_model_paths.yaml
