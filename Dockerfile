FROM ashleykleynhans/runpod-worker-forge:latest

RUN mkdir -p /workspace/stable-diffusion-webui-forge/models/Stable-diffusion \
    && mkdir -p /workspace/stable-diffusion-webui-forge/models/ControlNet

# 1. Основная модель
RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/Stable-diffusion/juggernautXL.safetensors \
    "https://huggingface.co"

# 2. ControlNet OpenPose (поза)
RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/ControlNet/openpose_xl.safetensors \
    "https://huggingface.co"

# 3. ControlNet Depth (комната)
RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/ControlNet/depth_xl.safetensors \
    "https://huggingface.co"

# Говорим встроенному скрипту при запуске сразу грузить в видеопамять нашу модель
ENV MODEL_NAME="juggernautXL.safetensors"

