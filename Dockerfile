FROM ashleykleynhans/runpod-worker-forge:latest

RUN mkdir -p /workspace/stable-diffusion-webui-forge/models/Stable-diffusion \
    && mkdir -p /workspace/stable-diffusion-webui-forge/models/ControlNet

RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/Stable-diffusion/juggernautXL.safetensors \
    "https://huggingface.co"

RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/ControlNet/openpose_xl.safetensors \
    "https://huggingface.co"

RUN wget -q --show-progress -O /workspace/stable-diffusion-webui-forge/models/ControlNet/depth_xl.safetensors \
    "https://huggingface.co"

ENV MODEL_NAME="juggernautXL.safetensors"
