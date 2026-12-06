FROM runpod/worker-comfyui:5.2.0-base

WORKDIR /comfyui

RUN printf "runpod:\n\
  base_path: /runpod-volume/\n\
  diffusion_models: models/unet/\n\
  unet: models/unet/\n\
  vae: models/vae/\n\
  text_encoders: models/clip/\n\
  clip: models/clip/\n\
  loras: models/loras/\n" > /comfyui/extra_model_paths.yaml
