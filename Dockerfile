FROM runpod/worker-comfyui:5.2.0-base

WORKDIR /comfyui

# Том с моделями воркер монтирует в /runpod-volume (так прописано в
# базовом образе runpod/worker-comfyui), поэтому base_path такой.
# loras: models/loras/ - чтобы ComfyUI подхватил NSFW LoRA с тома.
RUN printf "runpod:\n\
  base_path: /runpod-volume/\n\
  diffusion_models: models/unet/\n\
  unet: models/unet/\n\
  vae: models/vae/\n\
  text_encoders: models/clip/\n\
  clip: models/clip/\n\
  loras: models/loras/\n" > /comfyui/extra_model_paths.yaml
