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

Детектор - YuNet (opencv), т.к. на отрендеренных сценах он даёт score
0.83-0.92, тогда как MediaPipe там не работает. opencv-python и
onnxruntime-gpu уже есть в образе (тянутся с comfyui_controlnet_aux).

Кодирование текста НЕ дублируется: вызывается штатный
TextEncodeQwenImageEditPlus.execute(), поэтому поведение (llama_template,
"Picture 1: <|vision_start|>...", reference-latents) идентично ноде из ядра.
"""

import math
import os

import numpy as np
import torch

import comfy.sample
import comfy.utils
import node_helpers
from comfy_api.latest import ComfyExtension, io

# Штатная нода Qwen - используем её же, чтобы не расходились шаблон промпта
# и способ кодирования reference-latent.
from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
from comfy_extras.nodes_flux import FluxKontextMultiReferenceLatentMethod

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
            found.append(box)

    # Крупные ложные срабатывания (полосы света, мебель) отсекаем по размеру:
    # лицо персонажа - это доли процента кадра.
    out = []
    for x, y, fw, fh, score in found:
        if fw < 0.004 * w or fh < 0.004 * h:
            continue
        if fw > 0.20 * w or fh > 0.35 * h:
            continue
        out.append({"x": x, "y": y, "width": fw, "height": fh, "score": score})
    return out


def _is_duplicate(box, found):
    """Тот же кадр, разные масштабы - оставляем лучший score."""
    bx, by, bw, bh = box[:4]
    for ox, oy, ow, oh, _s in found:
        ix = max(0.0, min(bx + bw, ox + ow) - max(bx, ox))
        iy = max(0.0, min(by + bh, oy + oh) - max(by, oy))
        inter = ix * iy
        union = bw * bh + ow * oh - inter
        if union > 0 and inter / union > 0.4:
            return True
    return False


def _crop_square(image, face, expand, min_side):
    """Квадратный кроп вокруг лица. Возвращает (кроп, left, top, side)."""
    _, h, w, _ = image.shape
    side = int(max(face["width"], face["height"]) * expand)
    side = max(side, int(min_side))
    side = min(side, min(h, w))
    cx = int(face["x"] + face["width"] / 2)
    cy = int(face["y"] + face["height"] / 2)
    left = max(0, min(cx - side // 2, w - side))
    top = max(0, min(cy - side // 2, h - side))
    return image[:, top:top + side, left:left + side, :], left, top, side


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


class FaceRefine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FaceRefine",
            display_name="Face Refine (Qwen)",
            category="image/retouch",
            description=("Detect faces on the rendered scene, refine each one with Qwen and "
                         "paste the result back. One sampling pass per face."),
            inputs=[
                io.Model.Input("model", tooltip="Patched model (after ModelSamplingAuraFlow/CFGNorm)."),
                io.Clip.Input("clip", tooltip="Qwen text encoder."),
                io.Vae.Input("vae", tooltip="VAE."),
                io.Image.Input("image", tooltip="Rendered scene."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True,
                                default=("Turn this image into a photorealistic photograph of the same person. "
                                         "Keep the same face, the same expression, the same pose and the same "
                                         "camera angle. Make the skin, the hair and the eyes realistic and "
                                         "detailed. Keep the image clean and free of grain, noise or artifacts."),
                                tooltip="Prompt for the face refinement."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             tooltip="Seed for the refinement passes."),
                io.Int.Input("steps", default=4, min=1, max=100, tooltip="Sampling steps per face."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, tooltip="CFG."),
                io.Float.Input("refine_megapixels", default=1.0, min=0.1, max=8.0,
                               tooltip="Resolution the face crop is refined at."),
                io.Float.Input("crop_expand", default=3.0, min=1.0, max=10.0,
                               tooltip="Crop side as a multiple of the face size."),
                io.Int.Input("crop_min", default=200, min=16, max=4096,
                             tooltip="Minimum crop side, pixels."),
                io.Int.Input("feather", default=24, min=0, max=512,
                             tooltip="Feathering of the pasted patch, pixels."),
                io.Float.Input("min_confidence", default=0.4, min=0.0, max=1.0,
                               tooltip="Minimum detector confidence. 0.4 отсекает ложные "
                                      "срабатывания на кадре, где персонаж со спины."),
                io.Int.Input("detect_scales", default=3, min=1, max=4,
                             tooltip="How many detection scales to try (1 = full res only)."),
                io.Boolean.Input("verbose", default=False, tooltip="Print per-face info."),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Int.Output(display_name="faces_found"),
            ],
        )

    @classmethod
    def execute(cls, model, clip, vae, image, prompt, seed, steps, cfg,
                refine_megapixels, crop_expand, crop_min, feather, min_confidence,
                detect_scales, verbose=False):

        if image is None or image.shape[0] == 0:
            empty = torch.zeros(1, 8, 8, 3) if image is None else image.clone()
            return io.NodeOutput(empty, 0)

        scene = image[:1]
        _, h, w, _ = scene.shape
        # Масштабы для детектора: лицо мелкое, поэтому пробуем и крупнее, и мельче.
        scales = [1.0] + [0.75, 0.5, 0.35][:max(0, detect_scales - 1)]
        faces = _detect_faces(scene, min_confidence, scales)
        if verbose:
            print(f"[FaceRefine] найдено лиц: {len(faces)} (кадр {w}x{h})")
        if not faces:
            return io.NodeOutput(scene.clone(), 0)

        out = scene.clone()
        for i, face in enumerate(faces):
            crop, left, top, side = _crop_square(scene, face, crop_expand, crop_min)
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
            cond_out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae, big, None, None)
            conditioning = cond_out[0] if isinstance(cond_out, (tuple, list)) else cond_out
            method_out = FluxKontextMultiReferenceLatentMethod.execute(conditioning, "index_timestep_zero")
            conditioning = method_out[0] if isinstance(method_out, (tuple, list)) else method_out

            # Стартовый латент = сам кроп (denoise=1 -> модель рисует заново).
            # vae.encode ждёт BHWC (сам переводит в BCHW внутри).
            latent = vae.encode(big[:, :, :, :3])
            # Qwen-латент = 16 каналов; приводим к формату модели.
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + i)
            samples = comfy.sample.sample(
                model, noise, steps, cfg, "euler", "simple",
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

        return io.NodeOutput(out, len(faces))


class FaceRefineExtension(ComfyExtension):
    @classmethod
    def get_node_list(cls):
        return [FaceRefine]


async def comfy_entrypoint():
    return FaceRefineExtension()
