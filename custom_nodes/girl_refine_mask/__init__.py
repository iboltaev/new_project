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


def _segment_figure(patch_bgr, box, dilate_px=15, feather_px=6):
    """Silhouette of the figure in the refine patch (GrabCut on the det bbox).

    Needed to paste ONLY the figure: Qwen repaints the background around the
    figure (the floor light gets brighter -> the patch shows up as a blob), and
    that repainted background must not reach the frame.

    patch_bgr - uint8 (H, W, 3); box - (x1, y1, x2, y2) in patch pixels.
    Returns float32 (H, W): 1 = figure, 0 = background.
    """
    import cv2

    h, w = patch_bgr.shape[:2]
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w, int(box[2]))
    y2 = min(h, int(box[3]))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    m = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (x1, y1, x2 - x1, y2 - y1)
    try:
        cv2.grabCut(patch_bgr, m, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None
    a = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    # GrabCut иногда захватывает мусор (куски полок, прутья клетки). Оставляем
    # только компоненту, содержащую центр фигуры.
    if a.sum() > 0:
        n, lab, stats, cent = cv2.connectedComponentsWithStats(
            (a > 0.5).astype(np.uint8), 8)
        if n > 1:
            cx = int((x1 + x2) * 0.5)
            cy = int((y1 + y2) * 0.5)
            cid = int(lab[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))])
            if cid == 0:
                # центр не попал в фигуру - берём самую большую компоненту
                cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            a = (lab == cid).astype(np.float32)
    if dilate_px > 0:
        k = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
        a = cv2.dilate(a, k)
    if feather_px > 0:
        a = cv2.GaussianBlur(a, (feather_px * 2 + 1, feather_px * 2 + 1), 0)
    return a


def _feather_mask(w, h, feather, device, dtype):
    """Растушёвка по краям прямоугольного патча (внутри - 1).

    feather <= 0 -> маска единичная: вклейка БЕЗ растушёвки (шов закрывает
    маска шума: края кропа = пиксели сцены, шов нулевой).
    """
    if int(feather) <= 0:
        return torch.ones((h, w), device=device, dtype=dtype)
    t = max(1, min(int(feather), min(w, h) // 2))
    ramp = torch.linspace(0, 1, t, device=device, dtype=dtype)
    m = torch.ones((h, w), device=device, dtype=dtype)
    m[:t, :] = ramp.flip(0)[:, None]
    m[h - t:, :] = ramp[:, None]
    m[:, :t] = ramp[None, :]
    m[:, w - t:] = ramp.flip(0)[None, :]
    return m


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



DBG_DIR = "/runpod-volume/cropsmask"
CROP_DIR = "/runpod-volume/cropsqmask"
# Подпапка по тегу кадра: без неё артефакты разных прогонов перетирают
# друг друга (том общий на все job'ы).
TAG = ""


def _sub(dirname):
    return os.path.join(dirname, TAG) if TAG else dirname


def _save_crop(name, tensor):
    """Сохранить кроп/патч (тензор B,H,W,C) на том - забираем через S3."""
    try:
        import numpy as np
        from PIL import Image

        arr = tensor[0].detach().cpu().numpy()
        while arr.ndim > 3:
            arr = arr[0]
        if arr.shape[-1] == 3:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        os.makedirs(_sub(CROP_DIR), exist_ok=True)
        path = os.path.join(_sub(CROP_DIR), "%s.png" % name)
        Image.fromarray(arr).save(path)
        return path
    except Exception as exc:  # noqa: BLE001
        _diag("save crop %s failed: %s" % (name, exc))
        return None


def _diag(text):
    """Диагностика в файл на томе (читается через S3)."""
    line = "[GirlRefineMask] " + str(text)
    print(line, flush=True)
    for path in ("/runpod-volume/diag_mask.txt", "/tmp/diag_mask.txt"):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def _save_png(name, arr):
    """Сохранить numpy-маску/картинку на том."""
    try:
        from PIL import Image

        os.makedirs(_sub(DBG_DIR), exist_ok=True)
        path = os.path.join(_sub(DBG_DIR), name)
        Image.fromarray(arr).save(path)
        return path
    except Exception as exc:  # noqa: BLE001
        _diag("save %s failed: %s" % (name, exc))
        return None


def _build_noise_mask(lw, lh, px_lat, edge0_px=24, grad_px=64,
                      on_frame=(False, False, False, False)):
    """Маска шума для KSampler (размер латента патча).

    Схема (от КРАЯ кропа внутрь): 0.0 - пояс edge0_px, затем плавный
    градиент grad_px, дальше 1.0. В зоне 0 шум не добавляется, поэтому там
    остаются ПИКСЕЛИ СЦЕНЫ -> при вклейке 1:1 шов равен нулю.

    Сторона кропа, лежащая на границе кадра, ограничения не имеет: за ней
    ничего нет, шов невозможен, поэтому там зона 1.0 доходит до края.

    px_lat - сколько latent-пикселей в одном пикселе кропа.
    on_frame - (top, right, bottom, left): сторона лежит на краю кадра.
    """
    import numpy as np

    m = np.ones((lh, lw), dtype=np.float32)
    b0 = max(0.0, edge0_px * px_lat)
    b1 = max(b0 + 0.5, (edge0_px + grad_px) * px_lat)

    def side(dist, shape):
        # dist - расстояние до края в latent-пикселях ( broadcast-вид )
        t = np.clip((dist - b0) / (b1 - b0), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        return np.broadcast_to(t, shape).astype(np.float32)

    rows = np.arange(lh, dtype=np.float32)[:, None]
    cols = np.arange(lw, dtype=np.float32)[None, :]
    shape = (lh, lw)
    of_top, of_right, of_bottom, of_left = on_frame
    ones = np.ones(shape, np.float32)
    vals = [ones if of_top else side(rows, shape),
            ones if of_bottom else side((lh - 1) - rows, shape),
            ones if of_left else side(cols, shape),
            ones if of_right else side((lw - 1) - cols, shape)]
    m = np.minimum.reduce(np.stack(vals), axis=0)
    return m


class GirlRefineMask:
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
                "mask_edge0_px": ("INT", {
                    "default": 24, "min": 0, "max": 400,
                    "tooltip": "Пояс нулевого шума у края кропа (пиксели кропа, "
                               "сцена 2 Мп)."}),
                "mask_grad_px": ("INT", {
                    "default": 64, "min": 1, "max": 400,
                    "tooltip": "Ширина градиента от 0 к 1.0 (пиксели кропа)."}),
                "use_silhouette": ("BOOLEAN", {"default": True,
                    "tooltip": "Вклеивать только фигуру (силуэт GrabCut) - фон патча Qwen перерисовал, и не вставляется."}),
                "refine_denoise": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Denoise refine-кропа: 1.0 = Qwen перерисовывает и фон вокруг фигуры (фон едет), 0.8-0.9 = менее перерисовка."}),
                "tag": ("STRING", {"default": "", "multiline": False,
                    "tooltip": "Подпапка для артефактов (имя кадра)."}),
                "mask_pad_px": ("INT", {
                    "default": 108, "min": 0, "max": 600,
                    "tooltip": "Запас кропа вокруг фигуры (пиксели сцены 2 Мп): "
                               "пояс + градиент + запас на кисти. Чтобы фигура "
                               "целиком попала в зону 1.0."}),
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
                sampler_name="euler", scheduler="simple", verbose=False,
                mask_edge0_px=24, mask_grad_px=64, mask_pad_px=108, tag="",
                refine_denoise=1.0, use_silhouette=True):
        try:
            return cls._run(model, clip, vae, image, prompt, seed, steps, cfg,
                            refine_megapixels, crop_margin, feather, detector_path,
                            girls_json, detector_conf, expand_x, expand_y_bottom,
                            expand_y_top, sampler_name, scheduler, verbose,
                            mask_edge0_px, mask_grad_px, mask_pad_px,
                            tag, refine_denoise, use_silhouette)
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
             sampler_name="euler", scheduler="simple", verbose=False,
             mask_edge0_px=24, mask_grad_px=64, mask_pad_px=108, tag="",
                refine_denoise=1.0, use_silhouette=True):

        if image is None or image.shape[0] == 0:
            empty = torch.zeros((1, 8, 8, 3)) if image is None else image.clone()
            return (empty, 0, 0)

        import comfy.sample
        import comfy.utils
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
        from comfy_extras.nodes_flux import FluxKontextMultiReferenceLatentMethod

        global TAG
        TAG = str(tag or "")
        scene = image[:1]
        _save_crop("scene", scene)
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

        # --- детекция фигур ----------------------------------------------------
        # Детектируем по кропу вокруг 3D-бокса каждой девушки: полнокадровая
        # детекция ненадёжна (фигура мелкая, после letterbox человек ~150 px и
        # YOLO его не узнаёт - score 0.01). В кропе уверенность 0.85-0.95.
        bgr = (scene[0, :, :, :3].detach().cpu().numpy() * 255.0) \
            .clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()

        out = scene.clone()
        refined = 0
        prepared = []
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
                        dets = _detect_people(crop_img, detector_path,
                                              conf=detector_conf)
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

            # Расширяем бокс: YOLO обрезает конечности, прижатые к телу
            # (кисти висят вдоль тела и выходят за силуэт). Без запаса кисти
            # остаются за кропом - и refine их не дорисовывает.
            bx1, by1, bx2, by2 = box[:4]
            bw = bx2 - bx1
            bh = by2 - by1
            fig_box = (bx1, by1, bx2, by2)   # bbox ФИГУРЫ (для проверки края кадра)
            # Запас кропа (пиксели сцены 2 Мп): пояс маски + градиент +
            # запас на кисти/пальцы -> фигура целиком попадает в зону 1.0.
            box = (bx1 - bw * expand_x - mask_pad_px,
                   by1 - bh * expand_y_top - mask_pad_px,
                   bx2 + bw * expand_x + mask_pad_px,
                   by2 + bh * expand_y_bottom + mask_pad_px)

            x1, y1, x2, y2 = _clip_box(box, w, h, margin=crop_margin)
            cw = int(round(x2 - x1))
            ch = int(round(y2 - y1))
            if cw < 16 or ch < 16:
                continue

            # Кроп -> апскейл -> VAE -> кодирование.
            # ФАЗА 1: кодируем ВСЕХ девушек, чтобы текстовый энкодер
            # загрузился в VRAM один раз, а не по разу на девушку.
            crop = scene[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            _save_crop("src_g%d" % (gi + 1), crop)
            total = int(refine_megapixels * 1024 * 1024)
            f = math.sqrt(total / float(cw * ch))
            tw = max(8, int(round(cw * f / 8.0)) * 8)
            th = max(8, int(round(ch * f / 8.0)) * 8)
            big = comfy.utils.common_upscale(crop.movedim(-1, 1), tw, th, "area",
                                           "disabled")
            big = big.movedim(1, -1)

            # Маска шума: 0.0 - пояс у края кропа, градиент, дальше 1.0.
            # Сторона, на которой ФИГУРА упирается в край кадра, ограничения не
            # имеет: за кадром ничего нет, шов невозможен, поэтому там зона 1.0
            # доходит до самого края (иначе кисть у края осталась бы 3D).
            lw = max(1, tw // 8)
            lh = max(1, th // 8)
            px_lat = (tw / float(cw)) / 8.0
            on_frame = (fig_box[1] <= 1, fig_box[2] >= w - 1,
                        fig_box[3] >= h - 1, fig_box[0] <= 1)
            mnp = _build_noise_mask(lw, lh, px_lat, mask_edge0_px, mask_grad_px,
                                    on_frame)
            nmask = torch.from_numpy(mnp).unsqueeze(0)
            _save_png("mask_g%d_latent.png" % (gi + 1),
                      (mnp * 255).clip(0, 255).astype("uint8"))
            _save_png("mask_g%d_crop.png" % (gi + 1),
                      (torch.nn.functional.interpolate(
                          nmask.unsqueeze(0), size=(ch, cw), mode="bilinear",
                          align_corners=False)[0, 0].numpy() * 255
                      ).clip(0, 255).astype("uint8"))
            _diag("кроп %d: %dx%d (x %d..%d, y %d..%d), апскейл %dx%d, фигура %s, "
                  "маска latent %dx%d пояс=%.1f градиент=%.1f лат.пикс, "
                  "фигура у края кадра: верх=%s право=%s низ=%s лево=%s" % (
                      gi + 1, cw, ch, int(x1), int(x1) + cw, int(y1), int(y1) + ch,
                      tw, th, tuple(round(v) for v in fig_box),
                      lw, lh, mask_edge0_px * px_lat,
                      (mask_edge0_px + mask_grad_px) * px_lat,
                      "да" if on_frame[0] else "нет", "да" if on_frame[1] else "нет",
                      "да" if on_frame[2] else "нет", "да" if on_frame[3] else "нет"))

            cond_out = TextEncodeQwenImageEditPlus.execute(
                clip, girl_prompt(girl, prompt), vae, big, None, None)
            conditioning = _unwrap(cond_out)
            method_out = FluxKontextMultiReferenceLatentMethod.execute(
                conditioning, "index_timestep_zero")
            conditioning = _unwrap(method_out)

            latent = vae.encode(big[:, :, :, :3])
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + gi)
            ps_ = tw / float(cw)
            fig_box_patch = ((fig_box[0] - x1) * ps_, (fig_box[1] - y1) * ps_,
                             (fig_box[2] - x1) * ps_, (fig_box[3] - y1) * ps_)
            prepared.append({
                "gi": gi, "source": source, "cond": conditioning,
                "latent": latent, "noise": noise, "box": (x1, y1, cw, ch),
                "nmask": nmask, "fig_box": fig_box_patch,
            })

        # ФАЗА 2: текстовый энкодер больше не нужен - выгружаем его, чтобы
        # генератор (16 ГБ) сел в VRAM целиком и шёл без перекачки блоков.
        if prepared:
            _unload_text_encoders()

        for task in prepared:
            gi = task["gi"]
            conditioning = task["cond"]
            latent = task["latent"]
            noise = task["noise"]
            x1, y1, cw, ch = task["box"]
            source = task["source"]
            samples = comfy.sample.sample(
                model, noise, steps, cfg, sampler_name, scheduler,
                conditioning, conditioning, latent_image=latent,
                denoise=refine_denoise, disable_noise=False, seed=seed + gi,
                callback=None, disable_pbar=True,
                noise_mask=nmask,
            )
            patch = vae.decode(samples)
            _save_crop("out_g%d" % (gi + 1), patch)

            patch = comfy.utils.common_upscale(patch.movedim(-1, 1), cw, ch,
                                              "area", "disabled")
            patch = patch.movedim(1, -1)
            region = out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            if use_silhouette and task.get("fig_box"):
                # Вставляем ТОЛЬКО фигуру (силуэт GrabCut):
                # фон патча Qwen перерисовал (свет на полу) больше не попадает.
                arr = patch[0].detach().cpu().numpy()
                while arr.ndim > 3:
                    arr = arr[0]
                bgr = (arr[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
                fb = task["fig_box"]
                alpha = _segment_figure(bgr, fb)
                if alpha is not None:
                    import cv2
                    al = cv2.resize(alpha, (cw, ch), interpolation=cv2.INTER_LINEAR)
                    m = torch.from_numpy(al).unsqueeze(0).unsqueeze(-1).to(
                        out.device, out.dtype)
                    _save_png("alpha_g%d.png" % (gi + 1),
                              (al * 255).clip(0, 255).astype("uint8"))
                    _diag("   вклейка по силуэту %d: площадь %.1f%% кропа" % (
                        gi + 1, 100.0 * float(al.mean())))
                else:
                    m = _feather_mask(cw, ch, feather, out.device, out.dtype)[None, :, :, None]
            else:
                m = _feather_mask(cw, ch, feather, out.device, out.dtype)[None, :, :, None]
            out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :] = \
                region * (1 - m) + patch * m
            patch = comfy.utils.common_upscale(patch.movedim(-1, 1), cw, ch,
                                              "area", "disabled")
            patch = patch.movedim(1, -1)
            m = _feather_mask(cw, ch, feather, out.device, out.dtype)[None, :, :, None]
            region = out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :] = \
                region * (1 - m) + patch * m
            refined += 1
            if verbose:
                print(f"[GirlRefine] девушка {gi + 1}: источник={source} "
                      f"crop=({int(x1)},{int(y1)},{cw}x{ch})")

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


NODE_CLASS_MAPPINGS = {"GirlRefineMask": GirlRefineMask}
NODE_DISPLAY_NAME_MAPPINGS = {"GirlRefine": "Girl Refine (Qwen, figures)"}
