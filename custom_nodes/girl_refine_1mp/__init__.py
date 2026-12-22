"""GirlRefine: кастомная нода ComfyUI для Qwen-Image-Edit-2511.

Находит в готовом кадре ФИГУРЫ девушек (YOLO11 через ONNX + cv2.dnn),
сопоставляет их с 3D-координатами из Godot (манифест съёмки), кропит каждую
девушку целиком, прогоняет кроп через Qwen (тот же UNet/CLIP/VAE) и вклеивает
результат обратно.

Почему фигуры, а не лица:
  * детектор лиц (YuNet) цеплялся за голую кожу - на колене он давал score 0.53
    (порог был 0.4), и Qwen рисовал лицо на колене; и за лица на постерах (0.61);
  * кроп вокруг лица обрезал руки и ноги, из-за чего "пальцы" не детализировались.

Как это работает:
  1. YOLO11 (ONNX, class 0 = person) находит всех людей в кадре.
  2. Каждой девушке из манифеста (3D-точка груди + bbox фигуры в пикселях
     исходника) сопоставляется её bbox: детекция, в которую попала 3D-точка.
  3. Кроп фигуры целиком (с запасом) апскейлится и сэмплируется Qwen.
  4. Результат вклеивается обратно с растушёвкой.

Модель детектора: models/ultralytics/detect/yolo11s_640.onnx (на томе).
cv2 уже есть в образе (тянется comfyui_controlnet_aux), ничего ставить не надо.
"""

import json
import math
import os
import time

import numpy as np
import torch

# --- детектор фигур ----------------------------------------------------------

_DETECTORS = {}

# Боксы YOLO в координатах картинки: (x1, y1, x2, y2).
_Box = tuple


def _get_detector(model_path):
    """Кэширует сеть по пути (чтение .onnx - ~0.3 c)."""
    global _DETECTORS
    key = os.path.abspath(model_path)
    if key in _DETECTORS:
        return _DETECTORS[key]
    import cv2

    if not os.path.isfile(key):
        raise FileNotFoundError(
            "GirlRefine: не найден детектор: %s" % model_path)
    net = cv2.dnn.readNetFromONNX(key)
    _DETECTORS[key] = (cv2, net)
    return _DETECTORS[key]


def _letterbox(img, size=640, color=(114, 114, 114)):
    """Вписывает картинку в квадрат size, сохраняя пропорции.

    Растяжка (w,h) -> (640,640) ломает пропорции человека, и YOLO перестаёт
    его узнавать. С серыми полями - работает.
    """
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    r = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * r)))
    nh = max(1, int(round(h * r)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def _detect_people(bgr, model_path, conf=0.15, imgsz=640):
    """Фигуры людей на кадре.

    bgr: (H, W, 3) uint8 BGR -> список (x1, y1, x2, y2, score) в пикселях bgr.
    Модель отдаёт (1, 84, N): 4 координаты бокса + 80 классов COCO.
    class 0 = person.
    """
    cv2, net = _get_detector(model_path)
    h, w = bgr.shape[:2]
    canvas, r, left, top = _letterbox(bgr, imgsz)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (imgsz, imgsz),
                                 swapRB=True, crop=False)
    net.setInput(blob)
    out = net.forward()
    if out.ndim == 3:
        out = out[0]
    preds = out.T if out.shape[0] == 84 else out
    if preds.shape[1] != 84:
        return []
    boxes = preds[:, :4]
    scores = preds[:, 4:84]
    cls = scores.argmax(axis=1)
    sc = scores.max(axis=1)
    keep = (sc > conf) & (cls == 0)
    if not keep.any():
        return []
    boxes = boxes[keep]
    sc = sc[keep]
    # координаты - в пикселях канвы 640x640; переводим обратно в bgr
    rects = []
    for x, y, bw, bh in zip(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]):
        ax = (x - bw / 2 - left) / r
        ay = (y - bh / 2 - top) / r
        rects.append([float(ax), float(ay), float(bw / r), float(bh / r)])
    keep_idx = cv2.dnn.NMSBoxes(rects, [float(s) for s in sc], conf, 0.5)
    out_boxes = []
    for i in keep_idx:
        x, y, bw, bh = rects[i]
        out_boxes.append((x, y, x + bw, y + bh, float(sc[i])))
    return out_boxes


def _crop_around(box, w, h, factor=2.2):
    """Квадратный кроп вокруг бокса (для отдельной детекции девушки).

    Полнокадровая детекция ненадёжна: фигуры в кадре мелкие (высота 200-500 px
    при кадре 1050 px), после вписывания в 640x640 человек выходит ~150 px, и
    YOLO часто его не узнаёт. Кроп вокруг 3D-бокса даёт крупную фигуру -
    уверенность детекции растёт с 0.01 до 0.85-0.95.
    """
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    side = int(max(bw, bh) * factor)
    side = max(side, 64)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    cx1 = int(max(0, round(cx - side * 0.5)))
    cy1 = int(max(0, round(cy - side * 0.5)))
    cx2 = int(min(w, round(cx + side * 0.5)))
    cy2 = int(min(h, round(cy + side * 0.5)))
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return None
    return (cx1, cy1, cx2, cy2)


# --- геометрия кадра ----------------------------------------------------------


def _clip_box(box, w, h, margin=0.0):
    """Обрезает бокс по кадру, опционально расширяя на долю от размера."""
    x1, y1, x2, y2 = box[:4]
    dx = (x2 - x1) * margin
    dy = (y2 - y1) * margin
    x1 = max(0.0, x1 - dx)
    y1 = max(0.0, y1 - dy)
    x2 = min(float(w), x2 + dx)
    y2 = min(float(h), y2 + dy)
    return x1, y1, x2, y2


def _box_center(box):
    x1, y1, x2, y2 = box[:4]
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def _box_contains(box, point, pad=0.0):
    x1, y1, x2, y2 = box[:4]
    dx = (x2 - x1) * pad
    dy = (y2 - y1) * pad
    return (x1 - dx) <= point[0] <= (x2 + dx) and (y1 - dy) <= point[1] <= (y2 + dy)


def _pick_box(anchor, boxes, radius_scale=1.5):
    """Какой bbox детекции соответствует 3D-точке девушки.

    Сначала - детекция, внутрь которой точка попала (с запасом). Если такой нет -
    ближайшая по центру, если она не дальше radius_scale от полуразмера фигуры.
    """
    if not boxes:
        return None
    for b in boxes:
        if _box_contains(b, anchor, pad=0.25):
            return b
    best = None
    best_d = 1e9
    for b in boxes:
        cx, cy = _box_center(b)
        d = math.hypot(cx - anchor[0], cy - anchor[1])
        limit = radius_scale * max(b[2] - b[0], b[3] - b[1]) * 0.5
        if d < best_d and d <= limit:
            best = b
            best_d = d
    return best


def _align_to_source(patch, fb_src, fb_out, max_change=0.30):
    """Подогнать refine-патч обратно по фигуре.

    Qwen при 4 шагах не «редактирует», а перерисовывает кроп заново - и
    часто увеличивает фигуру (замерено: x1.35 по ширине). Из-за этого
    вклейка кропа в сцену сдвигает фигуру и она вылезает за край кадра.

    Здесь по детекции фигуры В ПАТЧЕ и в исходном кропе считается единый
    масштаб + сдвиг, и патч приводится к кадрированию исходника. Если
    расхождение слишком большое (сцена перерисована целиком) - патч не
    трогаем, вердикт пишем в диагностику.

    patch: numpy (H, W, 3) float32 [0..1]
    fb_src/fb_out: (x1, y1, x2, y2) в пикселях патча.
    """
    import cv2
    import numpy as np

    sx1, sy1, sx2, sy2 = fb_src
    ox1, oy1, ox2, oy2 = fb_out
    sh = max(1.0, sy2 - sy1)
    oh = max(1.0, oy2 - oy1)
    k = sh / oh
    scx, scy = (sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5
    ocx, ocy = (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5
    dx, dy = scx - ocx, scy - ocy

    info = {"k": k, "dx": dx, "dy": dy,
            "src_h": sh, "out_h": oh, "applied": False}
    if abs(k - 1.0) > max_change:
        info["reason"] = "масштаб %.3f > допустимого" % k
        return patch, info
    if abs(k - 1.0) < 0.02 and abs(dx) < 0.02 * sh and abs(dy) < 0.02 * sh:
        info["reason"] = "совпадает"
        return patch, info

    h, w = patch.shape[:2]
    bgr = (patch[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
    m = np.array([[k, 0.0, dx], [0.0, k, dy]], dtype=np.float32)
    warped = cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_REPLICATE)
    out = warped[:, :, ::-1].astype(np.float32) / 255.0
    info["applied"] = True
    info["reason"] = "выровнено"
    return out, info


def _feather_mask(w, h, feather, device, dtype, edges=None):
    """Растушёвка по краям прямоугольного патча (внутри - 1).

    edges = (top, right, bottom, left). Если сторона лежит НА ГРАНИЦЕ КАДРА,
    по ней растушёвки нет: там смешивание патча со сценой оставляет видимые
    куски 3D-фигуры (у правой девушки - обрезанную краем кадра руку).

    feather = 0 -> маска единичная: шов и так нулевой, т.к. края кропа
    заданы маской шума как "не трогать" (см. _build_noise_mask).
    """
    t = int(feather)
    if t <= 0:
        return torch.ones((h, w), device=device, dtype=dtype)
    t = max(1, min(t, min(w, h) // 2))
    ramp = torch.linspace(0, 1, t, device=device, dtype=dtype)
    m = torch.ones((h, w), device=device, dtype=dtype)
    top, right, bottom, left = edges or (0, 0, 0, 0)
    if not top:
        m[:t, :] = ramp.flip(0)[:, None]
    if not bottom:
        m[h - t:, :] = ramp[:, None]
    if not left:
        m[:, :t] = ramp[None, :]
    if not right:
        m[:, w - t:] = ramp.flip(0)[None, :]
    return m


def _build_noise_mask(lw, lh, px_per_crop_px, edge0=10, grad=20, fig=None,
                      on_frame=(False, False, False, False), free_margin_px=25):
    """Маска ШУМА для refine-сэмплирования.

    Логика: 1.0 - только зона вокруг фигуры (её bbox + запас), плавный
    переход (smoothstep) наружу, дальше 0.0.

    В зоне 0 шум не добавляется -> там остаются пиксели ИСХОДНОЙ СЦЕНЫ.
    Значит: фон кропа Qwen не трогает вообще (иначе он его перерисовывал и
    "фон скачет" - измерено: разница фона патча и сцены до 44/255 в cage_*),
    а шов при вклейке 1:1 равен нулю.

    Ширина перехода задаётся В ЛАТЕНТ-ПИКСЕЛЯХ (grad): латент Qwen-Image
    имеет сетку 8x8 пикселей, поэтому переход в 2.5 латент-пикселя (20 px в
    кропе) попадает в одну ячейку сетки и получается грубый ступенчатый шов.
    8 латент-пикселей = 64 px в кропе.

    fig - bbox фигуры в latent-пикселях от левого верхнего угла кропа.
    free_margin_px - запас зоны свободы вокруг фигуры (в пикселях кропа):
    это то место, где Qwen может менять позу.
    on_frame - (top, right, bottom, left): сторона лежит на границе кадра.
    """
    import numpy as np

    if not fig or fig[2] <= fig[0] or fig[3] <= fig[1]:
        # фигура не найдена - рисуем весь кроп (как раньше)
        return np.ones((lh, lw), dtype=np.float32), (True, True, True, True)

    mx = free_margin_px * px_per_crop_px
    fx1, fy1, fx2, fy2 = fig
    zx1 = max(0.0, fx1 - mx)
    zy1 = max(0.0, fy1 - mx)
    zx2 = min(float(lw), fx2 + mx)
    zy2 = min(float(lh), fy2 + mx)

    ys = np.arange(lh, dtype=np.float32)[:, None]
    xs = np.arange(lw, dtype=np.float32)[None, :]
    dy = np.maximum(zy1 - ys, ys - zy2)
    dx = np.maximum(zx1 - xs, xs - zx2)
    dist = np.maximum(dy, dx)          # расстояние до зоны свободы

    g = max(1.0, float(grad))         # ширина перехода в латент-пикселях
    t = np.clip(dist / g, 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)  # smoothstep: мягкий переход без ореола
    m = (1.0 - smooth).astype(np.float32)

    return m, (True, True, True, True)


def _unload_text_encoders():
    """Выгрузить из VRAM только текстовый энкодер.

    Генератор (QwenImage, 16 ГБ) и VAE не трогаем: освобождаем ~5.8 ГБ,
    чтобы генератор сел в VRAM целиком и не таскал блоки между GPU и RAM
    на каждом шаге сэмплирования (это и есть тормоза).

    После model_unload() модель обязана уйти из current_loaded_models,
    иначе позже is_dead() упадёт на None.real_model().
    """
    try:
        import comfy.model_management as mm
    except Exception:
        return
    freed = []
    for lm in list(mm.current_loaded_models):
        try:
            cls = type(lm.model.model).__name__
        except Exception:
            continue
        if "TE" in cls or "CLIP" in cls:
            try:
                lm.model_unload()
            except Exception:
                continue
            try:
                mm.current_loaded_models.remove(lm)
            except ValueError:
                pass
            freed.append(cls)
    if freed:
        try:
            mm.soft_empty_cache()
        except Exception:
            pass
        print(f"[GirlRefine] выгружены текстовые энкодеры: {freed}", flush=True)


DBG_DIR = "/runpod-volume/crops1mp"


def _save_dbg(tag, name, tensor):
    """Сохранить отладочный кусок (сцену/кроп/патч) на том - забираем через S3."""
    try:
        import numpy as np
        from PIL import Image

        arr = tensor[0].detach().cpu().numpy()
        # ComfyUI отдаёт картинку как (B, T, H, W, C) - убираем лишние оси
        while arr.ndim > 3:
            arr = arr[0]
        if arr.shape[-1] == 3:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        os.makedirs(DBG_DIR, exist_ok=True)
        path = os.path.join(DBG_DIR, "%s_%s.png" % (name, tag))
        Image.fromarray(arr).save(path)
        _diag("сохранено %s: %s %s" % (tag, path, arr.shape))
    except Exception as exc:  # noqa: BLE001
        import traceback

        print("[GirlRefine1MP] save dbg failed:", exc, flush=True)
        try:
            _diag("save dbg FAILED %s: %s" % (tag, traceback.format_exc()[-300:]))
        except Exception:
            pass


def _diag(text):
    """Диагностика кропов в файл на томе (читается через S3)."""
    line = "[GirlRefine1MP] " + str(text)
    print(line, flush=True)
    for path in ("/runpod-volume/diag1mp.txt", "/tmp/diag1mp.txt"):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def _save_mask(tag, mnp):
    """Сохранить маску шума (latent-размер) на том - забираем через S3."""
    try:
        from PIL import Image

        os.makedirs(DBG_DIR, exist_ok=True)
        path = os.path.join(DBG_DIR, "mask_%s.png" % tag)
        Image.fromarray((mnp * 255).clip(0, 255).astype("uint8")).save(path)
        _diag("сохранена маска: %s %s" % (path, mnp.shape))
    except Exception as exc:  # noqa: BLE001
        _diag("save mask failed: %s" % exc)


def _diag_state():
    """Что уже в VRAM к началу refine: модель осталась от прошлого job'а или нет."""
    try:
        import comfy.model_management as mm

        loaded = []
        for lm in list(mm.current_loaded_models):
            try:
                loaded.append(type(lm.model.model).__name__)
            except Exception:
                loaded.append("?")
        _diag("состояние VRAM: vram_state=%s, моделей загружено=%d %s | свободно GPU %.0f МБ" % (
            getattr(mm, "vram_state", "?"), len(loaded), loaded,
            mm.get_free_memory(mm.get_torch_device()) / 1048576.0))
        return len(loaded)
    except Exception as exc:  # noqa: BLE001
        _diag("состояние VRAM: не удалось определить (%s)" % exc)
        return -1


class GirlRefine:
    """Дорабатывает фигуры девушек: кроп целиком -> Qwen -> вклейка."""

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
                        "Turn this image into a photorealistic photograph of the same "
                        "person. Keep the same body, the same pose and the same "
                        "position in the frame. Make the skin, the hair and the eyes "
                        "realistic and detailed. Keep the image clean and free of "
                        "grain or artifacts."),
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0,
                                   "step": 0.01}),
                "refine_megapixels": ("FLOAT", {"default": 1.0, "min": 0.1,
                                                "max": 8.0, "step": 0.1}),
                "crop_margin": ("FLOAT", {
                    "default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Запас вокруг фигуры (доля от её размера) - чтобы "
                               "не обрезать руки и ноги."}),
                "feather": ("INT", {"default": 24, "min": 0, "max": 512}),
                "detector_path": ("STRING", {
                    "default": "/runpod-volume/models/ultralytics/detect/yolo11s_640.onnx",
                    "multiline": False}),
                "girls_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Манифест съёмки из Godot: список девушек с "
                               "3D-точкой и bbox в пикселях ИСХОДНИКА."}),
                "detector_conf": ("FLOAT", {"default": 0.15, "min": 0.01,
                                             "max": 0.9, "step": 0.01}),
                "expand_x": ("FLOAT", {
                    "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Расширение bbox фигуры по бокам (доля от "
                               "ширины). YOLO обрезает прижатые к телу "
                               "конечности - без запаса кисти остаются за "
                               "кропом и не дорисовываются."}),
                "expand_y_bottom": ("FLOAT", {
                    "default": 0.06, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Расширение bbox снизу (ступни, стопы)."}),
                "expand_y_top": ("FLOAT", {
                    "default": 0.02, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Расширение bbox сверху (волосы)."}),
                "align": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Выравнивать refine-патч обратно по фигуре "
                               "(Qwen часто увеличивает её в кропе). ВЫКЛ: "
                               "выравнивание сдвигает фон патча -> шов."}),
                "denoise": ("FLOAT", {
                    "default": 0.7, "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "Denoise refine-кропа. 1.0 = Qwen рисует кроп "
                               "заново (меняет позу, размер фигуры, добавляет "
                               "перчатки). Ниже 1 = сохраняет структуру кропа "
                               "(поза, кадрирование) и дорисовывает реализм."}),
                "use_noise_mask": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Маска шума: края кропа не трогать (шум=0), "
                               "внутри - плавный переход к 1.0. В нетронутых "
                               "краях остаются пиксели сцены -> шов = 0."}),
                "noise_edge0": ("INT", {
                    "default": 10, "min": 0, "max": 200,
                    "tooltip": "Полоса (в пикселях кропа) с нулевым шумом."}),
                "noise_grad_lat": ("INT", {
                    "default": 8, "min": 1, "max": 64,
                    "tooltip": "Ширина перехода от 1.0 к 0.0 В ЛАТЕНТ-ПИКСЕЛЯХ. "
                               "Латент Qwen-Image сеткой 8x8 пикселей, поэтому "
                               "переход в 2.5 латент-пикселя слишком грубый."}),
                "free_margin_px": ("FLOAT", {
                    "default": 25.0, "min": 0.0, "max": 300.0, "step": 1.0,
                    "tooltip": "Запас зоны свободы вокруг фигуры (в пикселях "
                               "кропа) - место, где Qwen может менять позу. "
                               "Вне этой зоны фон кропа не перерисовывается."}),
            },
            "optional": {
                "sampler_name": ("STRING", {"default": "euler"}),
                "scheduler": ("STRING", {"default": "simple"}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "girls_refined", "girls_found")
    FUNCTION = "execute"
    CATEGORY = "image/retouch"

    @classmethod
    def execute(cls, model, clip, vae, image, prompt, seed, steps, cfg,
                refine_megapixels, crop_margin, feather, detector_path, girls_json,
                detector_conf, expand_x=0.20, expand_y_bottom=0.06, expand_y_top=0.02,
                sampler_name="euler", scheduler="simple", verbose=False, align=False,
                denoise=0.7, use_noise_mask=True, noise_edge0=10, noise_grad_lat=8,
                free_margin_px=25.0):
        try:
            return cls._run(model, clip, vae, image, prompt, seed, steps, cfg,
                            refine_megapixels, crop_margin, feather, detector_path,
                            girls_json, detector_conf, expand_x, expand_y_bottom,
                            expand_y_top, sampler_name, scheduler, verbose, align,
                            denoise, use_noise_mask, noise_edge0, noise_grad_lat,
                            free_margin_px)
        except Exception:
            # RunPod не отдаёт текст ошибки ноды - рисуем его в картинку.
            import traceback

            from PIL import Image as _Image
            from PIL import ImageDraw as _Draw

            tb = traceback.format_exc()
            print(f"[GirlRefine] ОШИБКА:\n{tb}")
            img = _Image.new("RGB", (1600, 900), (20, 10, 10))
            dr = _Draw.Draw(img)
            for i, line in enumerate(tb.split("\n")[:45]):
                dr.text((10, 10 + i * 19), line[:200], fill=(255, 120, 120))
            out = torch.from_numpy(np.asarray(img).astype("float32") / 255.0)
            return (out.unsqueeze(0), 0, 0)

    @classmethod
    def _run(cls, model, clip, vae, image, prompt, seed, steps, cfg,
             refine_megapixels, crop_margin, feather, detector_path, girls_json,
             detector_conf, expand_x=0.20, expand_y_bottom=0.06, expand_y_top=0.02,
             sampler_name="euler", scheduler="simple", verbose=False, align=False,
             denoise=0.7, use_noise_mask=True, noise_edge0=10, noise_grad_lat=8,
             free_margin_px=25.0):

        if image is None or image.shape[0] == 0:
            empty = torch.zeros((1, 8, 8, 3)) if image is None else image.clone()
            return (empty, 0, 0)

        import comfy.sample
        import comfy.utils
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
        from comfy_extras.nodes_flux import FluxKontextMultiReferenceLatentMethod

        t_start = time.perf_counter()
        _diag_state()

        scene = image[:1]
        _, h, w, _ = scene.shape

        # --- манифест из Godot -------------------------------------------------
        girls = []
        src_width = 0.0
        if girls_json.strip():
            try:
                data = json.loads(girls_json)
                if isinstance(data, dict):
                    girls = data.get("girls", []) or []
                    # src_width лежит в корне манифеста, а не внутри девушки.
                    src_width = float(data.get("src_width", 0) or 0)
                else:
                    girls = list(data)
            except Exception as exc:  # noqa: BLE001
                print("[GirlRefine] манифест не разобран:", exc)
                girls = []
        if not girls:
            if verbose:
                print("[GirlRefine] манифест пуст - девочек не дорабатываем")
            return (scene.clone(), 0, 0)

        # Масштаб: координаты манифеста - в пикселях ИСХОДНИКА, сцена - крупнее.
        scale = 1.0
        if src_width > 0:
            scale = w / src_width
        try:
            _save_dbg("scene", "scene", scene)
        except Exception:
            pass

        # --- детекция фигур ----------------------------------------------------
        # Детектируем по кропу вокруг 3D-бокса каждой девушки: полнокадровая
        # детекция ненадёжна (фигура мелкая, после letterbox человек ~150 px и
        # YOLO его не узнаёт - score 0.01). В кропе уверенность 0.85-0.95.
        bgr = (scene[0, :, :, :3].detach().cpu().numpy() * 255.0) \
            .clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()

        out = scene.clone()
        refined = 0
        prepared = []
        t_detect = 0.0
        t_crop = 0.0
        t_vaeenc = 0.0
        t_enc_tot = 0.0
        t_smp_tot = 0.0
        t_dec_tot = 0.0
        for gi, girl in enumerate(girls):
            anchor_src = girl.get("anchor", None)
            if not anchor_src:
                continue
            anchor = (float(anchor_src[0]) * scale, float(anchor_src[1]) * scale)

            # 3D-бокс девушки (в манифесте это [x, y, w, h]) -> угловой.
            bbox_src = girl.get("bbox", None)
            box3d = None
            if bbox_src:
                bx = float(bbox_src[0]) * scale
                by = float(bbox_src[1]) * scale
                bw = float(bbox_src[2]) * scale
                bh = float(bbox_src[3]) * scale
                box3d = (bx, by, bx + bw, by + bh)

            # Детекция в кропе вокруг 3D-бокса.
            det_box = None
            det_score = 0.0
            if box3d is not None:
                crop_rect = _crop_around(box3d, w, h)
                if crop_rect is not None:
                    cx1, cy1, cx2, cy2 = crop_rect
                    crop_img = bgr[cy1:cy2, cx1:cx2]
                    try:
                        t_det = time.perf_counter()
                        dets = _detect_people(crop_img, detector_path,
                                              conf=detector_conf)
                        t_detect += time.perf_counter() - t_det
                    except Exception as exc:  # noqa: BLE001
                        if verbose:
                            print("[GirlRefine] детекция не удалась:", exc)
                        dets = []
                    for d in dets:
                        # координаты кропа -> координаты кадра
                        db = (d[0] + cx1, d[1] + cy1, d[2] + cx1, d[3] + cy1, d[4])
                        if _box_contains(db, anchor, pad=0.15):
                            if db[4] > det_score:
                                det_box = db
                                det_score = db[4]

            if det_box is not None:
                box = det_box
                source = "det(%.2f)" % det_score
            elif box3d is not None:
                # YOLO девушку не увидел (за прутьями клетки / в тени) -
                # берём 3D-бокс из манифеста.
                box = box3d
                source = "3d"
            else:
                continue

            _diag("девушка %d: сцена %dx%d scale=%.4f src_width=%s | anchor=(%.0f,%.0f) "
                  "bbox3d=%s | детекций=%d | выбран %s box=%s" % (
                      gi + 1, w, h, scale, src_width, anchor[0], anchor[1],
                      None if box3d is None else tuple(round(v, 1) for v in box3d),
                      len(dets), source,
                      tuple(round(v, 1) for v in box[:4])))

            # Расширяем бокс: YOLO обрезает конечности, прижатые к телу
            # (кисти висят вдоль тела и выходят за силуэт). Без запаса кисти
            # остаются за кропом - и refine их не дорисовывает.
            bx1, by1, bx2, by2 = box[:4]
            bw = bx2 - bx1
            bh = by2 - by1
            box_raw = (bx1, by1, bx2, by2)
            box = (bx1 - bw * expand_x,
                   by1 - bh * expand_y_top,
                   bx2 + bw * expand_x,
                   by2 + bh * expand_y_bottom)

            x1, y1, x2, y2 = _clip_box(box, w, h, margin=crop_margin)
            cw = int(round(x2 - x1))
            ch = int(round(y2 - y1))
            if cw < 16 or ch < 16:
                continue

            # Кроп -> апскейл -> VAE -> кодирование.
            # ФАЗА 1: кодируем ВСЕХ девушек, чтобы текстовый энкодер
            # загрузился в VRAM один раз, а не по разу на девушку.
            crop = scene[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            total = int(refine_megapixels * 1024 * 1024)
            f = math.sqrt(total / float(cw * ch))
            tw = max(8, int(round(cw * f / 8.0)) * 8)
            th = max(8, int(round(ch * f / 8.0)) * 8)
            t_c = time.perf_counter()
            big = comfy.utils.common_upscale(crop.movedim(-1, 1), tw, th, "area",
                                           "disabled")
            big = big.movedim(1, -1)
            t_crop += time.perf_counter() - t_c

            try:
                _save_dbg("src", "g%d" % (gi + 1),
                          scene[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :])
            except Exception:
                pass
            _diag("   кроп девушки %d: x1=%d y1=%d %dx%d (доля кадра: %.1f%% x, %.1f%% y) "
                  "| апскейл %dx%d (%.2f Мп) | area в кадре: x %.1f%%..%.1f%%, y %.1f%%..%.1f%% "
                  "| denoise=%.2f | края на границе кадра: верх=%s право=%s низ=%s лево=%s" % (
                      gi + 1, x1, y1, cw, ch,
                      100.0 * cw / w, 100.0 * ch / h, tw, th, tw * th / 1048576,
                      100.0 * x1 / w, 100.0 * (x1 + cw) / w,
                      100.0 * y1 / h, 100.0 * (y1 + ch) / h, denoise,
                      "да" if int(y1) <= 0 else "нет",
                      "да" if int(x1) + cw >= w else "нет",
                      "да" if int(y1) + ch >= h else "нет",
                      "да" if int(x1) <= 0 else "нет"))

            t_enc = time.perf_counter()
            cond_out = TextEncodeQwenImageEditPlus.execute(
                clip, girl_prompt(girl, prompt), vae, big, None, None)
            conditioning = _unwrap(cond_out)
            method_out = FluxKontextMultiReferenceLatentMethod.execute(
                conditioning, "index_timestep_zero")
            conditioning = _unwrap(method_out)
            t_enc = time.perf_counter() - t_enc

            t_ve = time.perf_counter()
            latent = vae.encode(big[:, :, :, :3])
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + gi)
            t_vaeenc += time.perf_counter() - t_ve
            t_enc_tot += t_enc
            _diag("   тайминг кропа %d: TextEncode=%.1f c" % (gi + 1, t_enc))

            # Маска шума: края кропа (0.0) не трогаем, внутри - 1.0.
            # В нулевой зоне шум не добавляется -> там остаются пиксели СЦЕНЫ,
            # поэтому при вклейке 1:1 шов равен нулю.
            nmask = None
            if use_noise_mask:
                lw = max(1, tw // 8)
                lh = max(1, th // 8)
                px_lat = (tw / float(cw)) / 8.0
                # bbox фигуры в latent-пикселях от угла кропа: если она близко
                # к краю кропа, полосу 0/градиент по этой стороне не делаем.
                fig_lat = ((box_raw[0] - x1) * px_lat, (box_raw[1] - y1) * px_lat,
                           (box_raw[2] - x1) * px_lat, (box_raw[3] - y1) * px_lat)
                # Сторона кропа, лежащая на границе КАДРА: за ней ничего нет,
                # шов невозможен -> полосу 0 и градиент там не нужны.
                on_frame = (int(y1) <= 0, int(x1) + cw >= w,
                            int(y1) + ch >= h, int(x1) <= 0)
                mnp, sides = _build_noise_mask(lw, lh, px_lat, noise_edge0,
                                               noise_grad_lat, fig_lat, on_frame,
                                               free_margin_px)
                nmask = torch.from_numpy(mnp).unsqueeze(0).to(latent.device)
                try:
                    _save_mask("g%d" % (gi + 1), mnp)
                except Exception:
                    pass
                _diag("   маска шума кропа %d: latent %dx%d | зона свободы: фигура "
                      "x=%.0f..%.0f y=%.0f..%.0f (пиксели кропа) + запас %.0f px | "
                      "переход smoothstep %.0f латент-пикселей | на краю кадра: "
                      "верх=%s право=%s низ=%s лево=%s" % (
                          gi + 1, lw, lh,
                          box_raw[0] - x1, box_raw[2] - x1,
                          box_raw[1] - y1, box_raw[3] - y1, free_margin_px,
                          noise_grad_lat,
                          "да" if on_frame[0] else "нет", "да" if on_frame[1] else "нет",
                          "да" if on_frame[2] else "нет", "да" if on_frame[3] else "нет"))
            # Фигура исходного кропа в координатах патча (tw x th) - по ней
            # потом выравниваем refine-патч, если Qwen его перекадрировал.
            ps = tw / float(cw)
            fb_src_p = (box_raw[0] - x1) * ps, (box_raw[1] - y1) * ps, \
                (box_raw[2] - x1) * ps, (box_raw[3] - y1) * ps
            prepared.append({
                "gi": gi, "source": source, "cond": conditioning,
                "latent": latent, "noise": noise, "box": (x1, y1, cw, ch),
                "fb_src": fb_src_p, "nmask": nmask,
                "anchor_p": ((anchor[0] - x1) * ps, (anchor[1] - y1) * ps),
            })

        # ФАЗА 2: сэмплируем девушек. Текстовый энкодер НЕ выгружаем:
        # при 1 Мп сцены и 0.67 Мп кропов всё влезает в VRAM впритык
        # (DiT 16.1 + TE 5.8 + VAE 0.24 = 22.2 ГБ из 24.1).

        for task in prepared:
            gi = task["gi"]
            conditioning = task["cond"]
            latent = task["latent"]
            noise = task["noise"]
            x1, y1, cw, ch = task["box"]
            source = task["source"]
            t_smp = time.perf_counter()
            samples = comfy.sample.sample(
                model, noise, steps, cfg, sampler_name, scheduler,
                conditioning, conditioning, latent_image=latent,
                denoise=denoise, disable_noise=False, seed=seed + gi,
                callback=None, disable_pbar=True,
                noise_mask=task.get("nmask"),
            )
            t_smp = time.perf_counter() - t_smp
            t_dec = time.perf_counter()
            patch = vae.decode(samples)
            t_dec = time.perf_counter() - t_dec
            t_smp_tot += t_smp
            t_dec_tot += t_dec
            _diag("   тайминг кропа %d: sample=%.1f c (denoise=%.2f) decode=%.1f c" % (
                gi + 1, t_smp, denoise, t_dec))
            _save_dbg("out", "g%d" % (gi + 1), patch)

            # --- выравнивание кадрирования ---------------------------------
            # Qwen при 4 шагах перерисовывает кроп и часто увеличивает
            # фигуру. Детектируем её в патче и возвращаем исходное
            # кадрирование, иначе вклейка сдвинет девушку в кадре.
            if align:
                try:
                    parr = patch[0, 0].detach().cpu().numpy().astype("float32")
                    fb_out = None
                    dets2 = _detect_people(
                        (parr[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy(),
                        detector_path, conf=detector_conf)
                    ap = task["anchor_p"]
                    for d in dets2:
                        if _box_contains(d, ap, pad=0.25):
                            fb_out = tuple(float(v) for v in d[:4])
                            break
                    if fb_out is None and dets2:
                        fb_out = tuple(float(v) for v in max(
                            dets2, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))[:4])
                    if fb_out is not None:
                        parr2, info = _align_to_source(parr, task["fb_src"], fb_out)
                        _diag("выравнивание кропа %d: k=%.3f dx=%.1f dy=%.1f "
                              "h_src=%.0f h_out=%.0f -> %s" % (
                                  gi + 1, info["k"], info["dx"], info["dy"],
                                  info["src_h"], info["out_h"], info["reason"]))
                        if info["applied"]:
                            parr = parr2
                            patch = torch.from_numpy(parr).unsqueeze(0).unsqueeze(0).to(
                                patch.device, patch.dtype)
                            _save_dbg("aln", "g%d" % (gi + 1), patch)
                    else:
                        _diag("выравнивание кропа %d: фигура в патче не найдена" % (gi + 1))
                except Exception as exc:  # noqa: BLE001
                    _diag("выравнивание кропа %d не удалось: %s" % (gi + 1, exc))

            # Патч обратно в размер кропа и вклейка с растушёвкой.
            patch = comfy.utils.common_upscale(patch.movedim(-1, 1), cw, ch,
                                              "area", "disabled")
            patch = patch.movedim(1, -1)
            # Растушёвка только по ВНУТРЕННИМ сторонам кропа: сторона, лежащая
            # на границе кадра, смешивалась со сценой - и там оставался
            # видимый кусок 3D-фигуры (обрезанная рука у края кадра).
            edges = (1 if int(y1) <= 0 else 0,
                     1 if int(x1) + cw >= w else 0,
                     1 if int(y1) + ch >= h else 0,
                     1 if int(x1) <= 0 else 0)
            m = _feather_mask(cw, ch, feather, out.device, out.dtype,
                              edges)[None, :, :, None]
            region = out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :] = \
                region * (1 - m) + patch * m
            refined += 1
            if verbose:
                print(f"[GirlRefine] девушка {gi + 1}: источник={source} "
                      f"crop=({int(x1)},{int(y1)},{cw}x{ch})")

        _diag("ИТОГО refine: %.1f c | детекция %.1f | кроп+апскейл %.1f | "
              "VAE encode %.1f | TextEncode %.1f | sample %.1f | decode %.1f | "
              "вклейка+прочее %.1f" % (
                  time.perf_counter() - t_start, t_detect, t_crop, t_vaeenc,
                  t_enc_tot, t_smp_tot, t_dec_tot,
                  (time.perf_counter() - t_start) - t_detect - t_crop - t_vaeenc
                  - t_enc_tot - t_smp_tot - t_dec_tot))
        return (out, refined, len(girls))


def _unwrap(out):
    """Достать conditioning из результата execute().

    Штатные ноды возвращают io.NodeOutput, внутри которого лежит
    args = (conditioning,), а conditioning - это СПИСОК словарей.
    Нужен сам список, а не словарь.
    """
    if hasattr(out, "args"):
        out = out.args
    if isinstance(out, (tuple, list)) and len(out) == 1:
        out = out[0]
    return out


# "Работа с залом" - только для девушек, которые смотрят в камеру. Той, что
# стоит спиной, такое не скажешь: Qwen тогда развернёт её и сломает кадр.
#
# Формулировка про танец УБРАНА ("as if dancing for the room"): это прямое
# приглашение модели переделать позу - Qwen перерисовывала девушку и
# дорисовывала рядом вторую фигуру. Остаёмся на взгляде и улыбке.
ENGAGE = (
    " She looks straight into the camera with a warm confident smile."
)

# ЖЕСТЫ "для зала". Приходят из манифеста съёмки (поле "gesture") - там же
# решается, крупный ли план: жест ставится только близко к камере и когда
# девушка повёрнута к ней (иначе жест не читается).
#
# В 3D руки уже подняты (позы с рукой вверх) - иначе Qwen сначала стянет
# руки на пояс, а жест пририсует куда-то в сторону.
GESTURES = {
    "v_sign": " She holds one hand up beside her face with two fingers raised "
              "in a V sign.",
    "heart": " She forms a heart shape with both hands in front of her chest.",
    # Без слов "towards the camera" / "at the camera": Qwen реагирует на них
    # крупным планом лица (пробный "blows a kiss towards the camera" уводил
    # камеру к лицу).
    "wave": " She raises one hand and gives a friendly wave, her open palm "
            "facing forward.",
}


def girl_prompt(girl, base):
    """Промпт для конкретной девушки: базовый + "работа с залом" + жест."""
    if not girl.get("facing_camera"):
        return base
    out = base + ENGAGE
    gesture = girl.get("gesture", "")
    if gesture in GESTURES:
        out += GESTURES[gesture]
    return out


NODE_CLASS_MAPPINGS = {"GirlRefine1MP": GirlRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"GirlRefine1MP": "Girl Refine 1MP (Qwen, без выгрузки TE)"}

