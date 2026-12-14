"""FaceRefine: кастомная нода ComfyUI для Qwen-Image-Edit-2511.

За один вызов делает то, что штатными нодами нельзя: детектит лица на
ОТРЕНДЕРЕННОЙ сцене, вырезает каждое лицо, прогоняет каждый кроп через Qwen
ОТДЕЛЬНЫМ сэмплированием (своим reference-latent на каждое лицо) и вклеивает
результат обратно.

Почему не штатными нодами:
  * Нужно N лиц, а N заранее неизвестно, а граф ComfyUI статичен -> статические
    ветки не масштабируются.
  * TextEncodeQwenImageEditPlus не поддерживает per-element reference latents:
    батч кропов в image1 схлопывается в одну картинку (проверено экспериментом:
    батч из 2 -> 1 результат 1408x736).
  * MediaPipeFaceLandmarker на отрендеренной сцене не работает: вариант "short"
    находит 0 лиц, "full" - нужное лицо плюс ложные срабатывания.

Поэтому цикл на Python: для каждого лица - свой conditioning и свой sample().

Детектор - YuNet (opencv): на отрендеренных сценах он даёт score 0.83-0.92.
opencv-python и onnxruntime-gpu уже есть в образе (тянутся с
comfyui_controlnet_aux).

Нода написана на LEGACY API (INPUT_TYPES/RETURN_TYPES/FUNCTION) - он одинаков
во всех версиях ComfyUI и не тянет за собой comfy_api. Импорты comfy_extras
делаются внутри execute(), чтобы падение импорта не блокировало регистрацию
ноды (иначе ComfyUI пишет "IMPORT FAILED" и нода просто не появляется).
"""

import math
import os

import numpy as np
import torch

# Где искать модель детектора: том (основной путь) или папка ноды.
DETECTOR_PATHS = [
    "/runpod-volume/models/detection/yunet.onnx",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "yunet.onnx"),
]

_DETECTOR = None


def _get_detector():
    """YuNet-детектор (создаётся один раз на процесс)."""
    global _DETECTOR
    if _DETECTOR is None:
        import cv2

        path = None
        for p in DETECTOR_PATHS:
            if os.path.isfile(p):
                path = p
                break
        if path is None:
            raise FileNotFoundError(
                "FaceRefine: не найден yunet.onnx. Искали: " + ", ".join(DETECTOR_PATHS))
        _DETECTOR = (cv2, cv2.FaceDetectorYN_create(path, "", (320, 320), 0.3, 0.3, 5000))
    return _DETECTOR


def _detect_faces(image, min_confidence, scales):
    """Лица на отрендеренной сцене.

    image: (1,H,W,C) float32 0..1 -> список bbox'ов в пикселях кадра.
    Детектор (YuNet) работает по уменьшенной копии; лицо в кадре мелкое
    (13-50 px), поэтому перебираем несколько масштабов и склеиваем результаты.
    """
    cv2, det = _get_detector()
    _, h, w, _ = image.shape
    arr = (image[0, :, :, :3].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

    found = []
    for scale in scales:
        sw, sh = int(w * scale), int(h * scale)
        if sw < 32 or sh < 32 or sw > 4096:
            continue
        small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
        det.setInputSize((sw, sh))
        _, faces = det.detect(small)
        if faces is None:
            continue
        for f in faces:
            x, y, fw, fh = f[:4]
            box = (x / scale, y / scale, fw / scale, fh / scale, float(f[-1]))
            if box[4] < min_confidence:
                continue
            if _is_duplicate(box, found):
                continue
            # Лендмарки YuNet: 5 точек - правый глаз, левый глаз, нос,
            # правый и левый уголки рта. Нужны для проверки "лицо ли это".
            landmarks = [(float(f[4 + 2 * i]) / scale, float(f[5 + 2 * i]) / scale)
                         for i in range(5)]
            found.append(box + (landmarks,))

    # Крупные ложные срабатывания (полосы света, мебель) отсекаем по размеру:
    # лицо персонажа - это доли процента кадра.
    out = []
    for x, y, fw, fh, score, landmarks in found:
        if fw < 0.004 * w or fh < 0.004 * h:
            continue
        if fw > 0.20 * w or fh > 0.35 * h:
            continue
        out.append({"x": x, "y": y, "width": fw, "height": fh, "score": score,
                    "landmarks": landmarks})

    # Ложные срабатывания на голой коже (колено, плечо, живот): YuNet видит
    # в складках кожи "лицо" с score ~0.5, и Qwen потом рисует лицо прямо
    # на колене. Отсекаем по признаку "настоящего" лица: глаза темнее
    # окружающей кожи. У настоящего лица отношение ~0.45-0.70, у ложного
    # на коже ~0.85-1.1.
    result = []
    for face in out:
        if not _looks_like_face(arr, face):
            continue
        result.append(face)
    return result


def _looks_like_face(arr, face):
    """Есть ли в bbox'е тёмные точки глаз.

    Считаем среднюю яркость в точках глаз (лендмарки YuNet) и делим на
    медиану кожи лица. У живого лица глаза и брови темнее кожи -> отношение
    заметно меньше 1. У ложного срабатывания на коже точки глаз попадают на
    ровную кожу -> отношение около 1.
    """
    try:
        import cv2

        h, w = arr.shape[:2]
        fw, fh = int(face["width"]), int(face["height"])
        landmarks = face.get("landmarks")
        if not landmarks or fw < 8 or fh < 8:
            return True  # слишком мелкое - по глазам не судим

        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        x, y = int(face["x"]), int(face["y"])
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + fw), min(h, y + fh)
        region = gray[y0:y1, x0:x1]
        if region.size == 0:
            return True
        skin = float(np.median(region))
        if skin <= 1.0:
            return True

        # Точки глаз: первые две лендмарки - правый и левый глаз.
        r = max(1, int(fw * 0.09))
        vals = []
        for ex, ey in landmarks[:2]:
            ix, iy = int(ex), int(ey)
            patch = gray[max(0, iy - r):iy + r, max(0, ix - r):ix + r]
            if patch.size == 0:
                return True
            vals.append(float(patch.mean()))
        eyes = sum(vals) / len(vals)

        # Глаза должны быть темнее кожи заметно.
        return eyes < skin * 0.80
    except Exception:
        return True





def _is_duplicate(box, found):
    """Тот же кадр, разные масштабы - оставляем лучший score."""
    bx, by, bw, bh = box[:4]
    for other in found:
        ox, oy, ow, oh = other[:4]
        ix = max(0.0, min(bx + bw, ox + ow) - max(bx, ox))
        iy = max(0.0, min(by + bh, oy + oh) - max(by, oy))
        inter = ix * iy
        union = bw * bh + ow * oh - inter
        if union > 0 and inter / union > 0.4:
            return True
    return False


def _crop_square(image, face, expand, min_side, src_width, scene_width):
    """Квадратный кроп вокруг лица. Возвращает (кроп, left, top, side).

    ВАЖНО: min_side задан в пикселях ИСХОДНИКА, а не сцены. Масштаб
    сцены относительно исходника = scene_width / src_width, поэтому
    min_side умножается на него. Иначе кроп в 1.7 раза меньше нужного,
    и refine-патч потом ужимается с 1024 в 200 px (x5.1) - получается мыло
    и размытые руки.
    """
    _, h, w, _ = image.shape
    side = int(max(face["width"], face["height"]) * expand)
    min_px = int(min_side * (w / float(src_width))) if src_width else int(min_side)
    side = max(side, min_px)
    side = min(side, min(h, w))
    cx = int(face["x"] + face["width"] / 2)
    cy = int(face["y"] + face["height"] / 2)
    left = max(0, min(cx - side // 2, w - side))
    top = max(0, min(cy - side // 2, h - side))
    return image[:, top:top + side, left:left + side, :], left, top, side


def _unwrap(out):
    """Достать conditioning из результата execute().

    Штатные ноды возвращают io.NodeOutput, внутри которого лежит
    args = (conditioning,), а conditioning - это СПИСОК словарей.
    Нужно вернуть сам список, а не словарь.
    """
    if hasattr(out, "args"):
        out = out.args
    if isinstance(out, (tuple, list)) and len(out) == 1:
        out = out[0]
    return out


def _feather_mask(side, feather, device, dtype):
    """Маска вклейки: 1 в центре, плавно 0 к краям."""
    t = max(1, min(int(feather), side // 2))
    ramp = torch.linspace(0, 1, t, device=device, dtype=dtype)
    up = ramp.flip(0)[:, None]          # 1 -> 0 (верхняя граница)
    dn = ramp.flip(0)[:, None]          # 0 -> 1 (нижняя граница)
    left = ramp[None, :]                # 0 -> 1 (левая граница)
    right = ramp.flip(0)[None, :]       # 1 -> 0 (правая граница)
    m = torch.ones(side, side, device=device, dtype=dtype)
    m[:t, :] = up
    m[-t:, :] = dn
    m[:, :t] = torch.minimum(m[:, :t], left)
    m[:, -t:] = torch.minimum(m[:, -t:], right)
    return m


class FaceRefine:
    """Refine faces detected on the rendered scene (one sampling pass per face)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True, "dynamicPrompts": True, "default": (
                        "Turn this image into a photorealistic photograph of the same person. "
                        "Keep the same face, the same expression, the same pose and the same "
                        "camera angle. Make the skin, the hair and the eyes realistic and "
                        "detailed. Keep the image clean and free of grain, noise or artifacts."),
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.01}),
                "refine_megapixels": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 8.0, "step": 0.1}),
                "crop_expand": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1}),
                "crop_min": ("INT", {
                    "default": 200, "min": 16, "max": 4096,
                    "tooltip": "Минимальная сторона кропа в пикселях ИСХОДНИКА "
                               "(масштабируется до сцены по src_width)."}),
                "src_width": ("INT", {
                    "default": 0, "min": 0, "max": 16384,
                    "tooltip": "Ширина исходного кадра (0 = считать кроп по кадру сцены). "
                               "Нужна, чтобы размер кропа совпал с эталоном."}),
                "feather": ("INT", {"default": 24, "min": 0, "max": 512}),
                "min_confidence": ("FLOAT", {
                    "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Minimum detector confidence. 0.4 отсекает ложные срабатывания "
                               "на кадре, где персонаж со спины."}),
                "detect_scales": ("INT", {"default": 3, "min": 1, "max": 4}),
            },
            "optional": {
                "sampler_name": ("STRING", {"default": "euler"}),
                "scheduler": ("STRING", {"default": "simple"}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("image", "faces_found")
    FUNCTION = "execute"
    CATEGORY = "image/retouch"

    @classmethod
    def execute(cls, model, clip, vae, image, prompt, seed, steps, cfg, refine_megapixels,
                crop_expand, crop_min, src_width, feather, min_confidence, detect_scales,
                sampler_name="euler", scheduler="simple", verbose=False):
        try:
            return cls._run(model, clip, vae, image, prompt, seed, steps, cfg,
                            refine_megapixels, crop_expand, crop_min, src_width, feather,
                            min_confidence, detect_scales, sampler_name, scheduler, verbose)
        except Exception:
            # Трейсбек пишем в картинку: RunPod не отдаёт текст ошибки ноды.
            import traceback

            from PIL import Image as _Image
            from PIL import ImageDraw as _Draw

            tb = traceback.format_exc()
            print(f"[FaceRefine] ОШИБКА:\n{tb}")
            img = _Image.new("RGB", (1600, 900), (20, 10, 10))
            dr = _Draw.Draw(img)
            for i, line in enumerate(tb.split("\n")[:45]):
                dr.text((10, 10 + i * 19), line[:200], fill=(255, 120, 120))
            out = torch.from_numpy(__import__("numpy").asarray(img).astype("float32") / 255.0)
            return (out.unsqueeze(0), -1)

    @classmethod
    def _run(cls, model, clip, vae, image, prompt, seed, steps, cfg, refine_megapixels,
             crop_expand, crop_min, src_width, feather, min_confidence, detect_scales,
             sampler_name="euler", scheduler="simple", verbose=False):

        if image is None or image.shape[0] == 0:
            empty = torch.zeros(1, 8, 8, 3) if image is None else image.clone()
            return (empty, 0)

        # Импорты внутри execute: если comfy_extras недоступен, падает только
        # refine, а не регистрация ноды.
        import comfy.sample
        import comfy.utils
        import node_helpers
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
        from comfy_extras.nodes_flux import FluxKontextMultiReferenceLatentMethod

        scene = image[:1]
        _, h, w, _ = scene.shape
        # Масштабы для детектора: лицо мелкое, поэтому пробуем и крупнее, и мельче.
        scales = [1.0] + [0.75, 0.5, 0.35][:max(0, detect_scales - 1)]
        faces = _detect_faces(scene, min_confidence, scales)
        if verbose:
            print(f"[FaceRefine] найдено лиц: {len(faces)} (кадр {w}x{h})")
        if not faces:
            return (scene.clone(), 0)

        out = scene.clone()
        for i, face in enumerate(faces):
            crop, left, top, side = _crop_square(scene, face, crop_expand, crop_min,
                                                src_width, scene.shape[2])
            if crop.shape[1] < 8 or crop.shape[2] < 8:
                continue

            # Апскейл кропа до refine_megapixels - как ImageScaleToTotalPixels.
            ch, cw = crop.shape[1], crop.shape[2]
            total = int(refine_megapixels * 1024 * 1024)
            scale = math.sqrt(total / (cw * ch))
            w2 = max(8, round(cw * scale / 8.0) * 8)
            h2 = max(8, round(ch * scale / 8.0) * 8)
            # IMAGE (B,H,W,C) -> (B,C,H,W) для common_upscale, обратно после.
            big = comfy.utils.common_upscale(crop.movedim(-1, 1), w2, h2, "area", "disabled")
            big = big.movedim(1, -1)

            # Conditioning ровно как у штатной ноды Qwen: этот кроп как
            # reference-latent + промпт. Штатная нода сама выставляет
            # reference_latents; method (index_timestep_zero) ставим такой же нодой.
            # ВНИМАНИЕ: штатные execute() возвращают io.NodeOutput, а conditioning -
            # СПИСОК словарей (io.Conditioning). Нужно разворачивать корректно.
            cond_out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae, big, None, None)
            conditioning = _unwrap(cond_out)
            method_out = FluxKontextMultiReferenceLatentMethod.execute(conditioning, "index_timestep_zero")
            conditioning = _unwrap(method_out)

            # Стартовый латент = сам кроп (denoise=1 -> модель рисует заново).
            # vae.encode ждёт BHWC (сам переводит в BCHW внутри).
            latent = vae.encode(big[:, :, :, :3])
            # Qwen-латент = 16 каналов; приводим к формату модели.
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + i)
            samples = comfy.sample.sample(
                model, noise, steps, cfg, sampler_name, scheduler,
                conditioning, conditioning, latent_image=latent,
                denoise=1.0, disable_noise=False, seed=seed + i,
                callback=None, disable_pbar=True,
            )
            patch = vae.decode(samples)

            # Вклейка обратно в исходный размер кропа, с растушёвкой краёв.
            patch = comfy.utils.common_upscale(patch.movedim(-1, 1), side, side, "area", "disabled")
            patch = patch.movedim(1, -1)
            m = _feather_mask(side, feather, out.device, out.dtype)[None, :, :, None]
            region = out[:, top:top + side, left:left + side, :]
            out[:, top:top + side, left:left + side, :] = region * (1 - m) + patch * m

            if verbose:
                print(f"[FaceRefine] лицо {i + 1}/{len(faces)}: "
                      f"({face['x']:.0f},{face['y']:.0f}) {face['width']:.0f}x{face['height']:.0f} "
                      f"score={face['score']:.2f} -> кроп {side}px")

        return (out, len(faces))


# --- регистрация -------------------------------------------------------------
NODE_CLASS_MAPPINGS = {"FaceRefine": FaceRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"FaceRefine": "Face Refine (Qwen)"}

# Старый стиль: нода попадает в NODE_CLASS_MAPPINGS, ComfyUI сам её подхватит.
