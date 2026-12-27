# -*- coding: utf-8 -*-
"""Нормализовать mtime скачанных моделей: слой весов должен быть
побайтово воспроизводимым, иначе пересборка меняет digest и воркеры vast
теряют кэш образа (качают 20 ГБ заново)."""
import io

P = r'C:\Users\bolta\new_project\Dockerfile.weights'
with io.open(P, 'r', encoding='utf-8') as f:
    s = f.read()

REPL = [
    ("os.rename(p, '/comfyui/models/unet/qwen-image-edit-2511-uncensored-Q6_K.gguf'); \\\n",
     "dst='/comfyui/models/unet/qwen-image-edit-2511-uncensored-Q6_K.gguf'; \\\n"
     "os.rename(p, dst); os.utime(dst, (0, 0)); \\\n"),
    ("os.rename(p, '/comfyui/models/clip/Qwen2.5-VL-7B-Instruct-q4_0.gguf'); \\\n",
     "dst='/comfyui/models/clip/Qwen2.5-VL-7B-Instruct-q4_0.gguf'; \\\n"
     "os.rename(p, dst); os.utime(dst, (0, 0)); \\\n"),
    ("os.rename(p, '/comfyui/models/vae/qwen_image_vae.safetensors'); \\\n",
     "dst='/comfyui/models/vae/qwen_image_vae.safetensors'; \\\n"
     "os.rename(p, dst); os.utime(dst, (0, 0)); \\\n"),
    ("os.rename(p, '/comfyui/models/ultralytics/detect/yolo11s_640.onnx'); \\\n",
     "dst='/comfyui/models/ultralytics/detect/yolo11s_640.onnx'; \\\n"
     "os.rename(p, dst); os.utime(dst, (0, 0)); \\\n"),
]
for old, new in REPL:
    if old not in s:
        raise SystemExit('не найдено:\n' + old)
    s = s.replace(old, new)

# каталог кэша HF - тоже с переменными mtime, иначе слой не воспроизводим
s = s.replace(
    "# Слой весов закрыт. Dockerfile (слой 2) идёт FROM этого образа.",
    "# Кэш HuggingFace внутри образа нам не нужен, а его файлы созданы с
"
    "# произвольными mtime - из-за них слой каждый раз получает новый digest.
"
    "RUN rm -rf /comfyui/.cache/huggingface
"
    "
"
    "# Слой весов закрыт. Dockerfile (слой 2) идёт FROM этого образа.")

with io.open(P, 'w', encoding='utf-8', newline='') as f:
    f.write(s)
print('Dockerfile.weights: mtime моделей зафиксирован, кэш HF убран')
