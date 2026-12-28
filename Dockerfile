# СЛОЙ КОДА (слой 3). Идёт FROM слоя библиотек.
#
# Здесь то, что меняется ЧАСТО: наши ноды, воркер vast, entrypoint, пути.
# Слои ниже (веса, библиотеки) не трогаются -> кэш воркеров vast цел.
ARG LIBS_IMAGE=ghcr.io/iboltaev/new_project/comfyui-libs:latest
FROM ${LIBS_IMAGE}

WORKDIR /comfyui


# --- CLIP: конвертация, с которой рендер работал на RunPod ----------------
# В слое весов лежит Qwen2.5-VL-7B-Instruct-q4_0.gguf из
# ChrisColeTech/... - это ДРУГАЯ конвертация (4431389248 байт), не та, что
# стояла в образе, где рендер работал. С ней TextEncodeQwenImageEditPlus
# падает: "mat1 and mat2 shapes cannot be multiplied (720x1280 and 3840x1280)"
# - у файла другой hidden_size. Подменяем на unsloth-овский (4444119936 байт),
# он и был в pod-образе с рабочим рендером.
RUN set -eux; \
    for i in 1 2 3; do \
      python -c "import urllib.request, os; url='https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_0.gguf'; tmp='/tmp/clip.gguf'; urllib.request.urlretrieve(url, tmp); print('skachedano', os.path.getsize(tmp)); dst='/comfyui/models/clip/Qwen2.5-VL-7B-Instruct-q4_0.gguf'; os.replace(tmp, dst); os.utime(dst, (0, 0)); print('CLIP unsloth ok', os.path.getsize(dst))" && break; \
      echo "CLIP: attempt $i failed, retry"; sleep 15; \
    done; \
    test -f /comfyui/models/clip/Qwen2.5-VL-7B-Instruct-q4_0.gguf
# --- Наши ноды: girl_refine_plain (детализация фигур) + vram_trim ---------
COPY custom_nodes/girl_refine_plain /comfyui/custom_nodes/girl_refine_plain
COPY custom_nodes/vram_trim /comfyui/custom_nodes/vram_trim
RUN rm -rf /comfyui/custom_nodes/girl_refine_plain/__pycache__ \
           /comfyui/custom_nodes/vram_trim/__pycache__

# --- Пути к моделям: они ВНУТРИ образа, тома на vast нет ------------------
# Пишем файл ЦЕЛИКОМ (не дописываем): базовый образ runpod кладёт свой
# extra_model_paths.yaml с путями на том /runpod-volume, которого тут нет.
# Дубли ключей в YAML опаснее: ComfyUI возьмёт первый - старый путь.
RUN printf 'runpod:\n  base_path: /comfyui/models/\n  diffusion_models: unet/\n  unet: unet/\n  vae: vae/\n  text_encoders: clip/\n  clip: clip/\n  detection: ultralytics/detect/\n  loras: loras/\n  controlnet: controlnet/\n  checkpoints: checkpoints/\n  clip_vision: clip_vision/\n  embeddings: embeddings/\n  upscale_models: upscale_models/\n  configs: configs/\n  vae_approx: vae_approx/\n  style_models: style_models/\n' > /comfyui/extra_model_paths.yaml

# --- Пути в ноде: детектор и отладочные кадры ---------------------------
# Нода GirlRefinePlain читает детектор из пути detector_path (задаётся
# клиентом) и пишет отладочные кадры в DBG_DIR. На RunPod это был том
# /runpod-volume; на vast тома нет - пишем в /tmp (он есть в контейнере).
ENV DBG_DIR=/tmp/cropsqmask
ENV ALIGN_LOG=/tmp/align_log.jsonl
ENV DETECTOR_PATH=/comfyui/models/ultralytics/detect/yolo11s_640.onnx
# Порт ComfyUI фиксируем сами: базовый образ runpod задаёт свои 8080 и
# перебивает наш запуск (28.12: ComfyUI поднялся на 0.0.0.0:8080 вместо
# нашего 127.0.0.1:8188, и воркер не дошёл до ready).
ENV COMFY_PORT=8188

# --- PyWorker vast.ai -------------------------------------------------------
# Агент нового протокола vast serverless: слушает публичный порт воркера,
# проверяет подпись запроса, перенаправляет его в локальный сервер модели
# и отчитывается автоскейлеру. Без него run.vast.ai отдаёт 404.
# vastai ставим БЕЗ зависимостей: пакет тянет pillow==12.2.0, а это может
# сломать ComfyUI. Ставим только то, что нужно агенту:
#   anyio        - фреймворк PyWorker;
#   psutil       - метрики (диск/память);
#   pycryptodome - проверка подписи запроса (auth_data).
# Проверка импорта на этапе сборки: если SDK не поднялся - падаем здесь,
# а не на дорогом инстансе vast.
RUN pip install --no-cache-dir --no-deps vastai \
    && pip install --no-cache-dir anyio psutil pycryptodome \
    && python -c "from vastai import Worker, WorkerConfig, Serverless; print('vastai SDK ok')"

# --- Воркер vast serverless: принимает ComfyUI-граф, кладёт картинку ------
# в input, отдаёт результат картинкой.
COPY worker /comfyui/worker
COPY entrypoint.sh /comfyui/entrypoint.sh
RUN chmod +x /comfyui/entrypoint.sh

EXPOSE 8080
# CMD базового образа ("python main.py --listen 0.0.0.0 --port 8080")
# приводил к второму ComfyUI в контейнере. Сбрасываем его:
# свой CMD мы не используем.
CMD []
ENTRYPOINT ["/comfyui/entrypoint.sh"]
