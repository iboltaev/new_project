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

# SIFT для начальной гипотезы выравнивания (см. sift_init_matrix)
_SIFT = None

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


def _detect_person(bgr, box3d, anchor, w, h, model_path, conf=0.15, verbose=False):
    """Детекция фигуры девушки -> (бокс, score) в координатах кадра.

    Окно детекции - вокруг 3D-бокса из манифеста (как в рабочей версии).
    Окно НЕ расширяется: расширение тянуло в кроп лишний фон, а сдвиг
    фона внутри кропа мы теперь компенсируем отдельно.
    """
    crop_rect = _crop_around(box3d, w, h)
    if crop_rect is None:
        return None, 0.0
    cx1, cy1, cx2, cy2 = crop_rect
    crop_img = bgr[cy1:cy2, cx1:cx2]
    try:
        dets = _detect_people(crop_img, model_path, conf=conf)
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print("[GirlRefine] детекция не удалась:", exc)
        dets = []
    # Выбор детекции (27.12): якорь должен лежать в САМОМ боксе.
    # Раньше бокс раздувался на 25% (pad=0.25): у большого объекта (постер
    # с фотографией) раздутый край дотягивался до якоря девушки, и в
    # cage_both выбирался ПОСТЕР - в кадр вклеивался отрефайненный постер
    # вместо девушки. Теперь:
    #   1) якорь внутри бокса (pad=0);
    #   2) при нескольких подходящих - ближайший по центру, а не с
    #      максимальным score (score у постеров выше);
    #   3) размер детекции сопоставим с bbox из манифеста;
    #   4) если ничего не подошло - None, и кроп берётся по 3D-боксу:
    #      девушка останется 3D, но чужая фигура не вклеится.
    bw = box3d[2] - box3d[0]
    bh = box3d[3] - box3d[1]
    limit = 0.5 * max(bw, bh) + 60.0
    inside = []
    near = []
    all_dets = []
    for d in dets:
        db = (d[0] + cx1, d[1] + cy1, d[2] + cx1, d[3] + cy1, d[4])
        all_dets.append(db)
        ctr = _box_center(db)
        dist = math.hypot(ctr[0] - anchor[0], ctr[1] - anchor[1])
        w_dt = db[2] - db[0]
        h_dt = db[3] - db[1]
        size_ok = (w_dt <= 2.2 * bw + 40.0) and (h_dt <= 2.2 * bh + 60.0)
        if _box_contains(db, anchor, pad=0.0):
            inside.append((dist, db))
        if size_ok and dist <= limit:
            near.append((dist, db))
    best = None
    best_score = 0.0
    if inside:
        inside.sort(key=lambda r: r[0])
        best = inside[0][1]
        best_score = best[4]
    elif near:
        near.sort(key=lambda r: r[0])
        best = near[0][1]
        best_score = best[4]
    return best, best_score, all_dets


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


DBG_DIR = os.environ.get("DBG_DIR", "/runpod-volume/cropsqmask")


def _save_debug(name, tensor, tag):
    """Сохранить отладочный кадр на том (в подпапку по тегу).

    Без тега все кадры пишутся в один файл и перетирают друг друга.
    """
    try:
        from PIL import Image

        arr = tensor[0].detach().cpu().numpy()
        while arr.ndim > 3:
            arr = arr[0]
        if arr.shape[-1] == 3:
            arr = (arr * 255).clip(0, 255).astype("uint8")
        else:
            arr = arr.astype("uint8")
        d = os.path.join(DBG_DIR, tag) if tag else DBG_DIR
        os.makedirs(d, exist_ok=True)
        Image.fromarray(arr).save(os.path.join(d, "%s.png" % name))
    except Exception as exc:  # noqa: BLE001
        print("[GirlRefinePlain] save %s failed: %s" % (name, exc))


def _feather_mask(w, h, feather, device, dtype, touch=None):
    """Растушёвка вклейки - по тем граням кропа, что НЕ примыкают к краю кадра.

    touch = (top, right, bottom, left) - грань кропа лежит на границе кадра.
    Там шва нет (за кадром ничего нет), растушёвка только размазала бы край
    кадра полосой недодетализированной сцены -> там патч до самого края (m=1).

    На внутреннем срезе шов есть -> переход за feather пикселей: на линии среза
    пиксели СЦЕНЫ (m=0), внутри патч (m=1).

    m: 1 = брать патч, 0 = оставить сцену. Форма (h, w).
    """
    t = max(1, min(int(feather), min(w, h) // 2))
    if touch is None:
        touch = (False, False, False, False)
    ot, orr, ob, ol = touch
    ramp = torch.linspace(0, 1, t, device=device, dtype=dtype)
    m = torch.ones((h, w), device=device, dtype=dtype)
    if not ot:
        # верх: 0 на верхней границе кропа -> 1 на расстоянии t
        m[:t, :] = ramp[:, None]
    if not ob:
        # низ: 1 на расстоянии t от нижней границы -> 0 на самой границе
        m[h - t:, :] = ramp.flip(0)[:, None]
    if not ol:
        # лево: 0 на левой границе кропа -> 1 на расстоянии t
        m[:, :t] = ramp[None, :]
    if not orr:
        # право: 1 на расстоянии t от правой границы -> 0 на самой границе
        m[:, w - t:] = ramp.flip(0)[None, :]
    return m


# --- выравнивание патча по сцене -------------------------------------------
# Движок: карта рёбер -> опорные точки в 8 зонах кропа (4 угла + 4 середины
# сторон) -> соответствия crop->patch по NCC -> отброс выбросов ->
# Чебышёвский фит (минимум по МАКСИМАЛЬНОМУ смещению, диагональная матрица)
# -> проверка по шву -> warp с заливкой пустот пикселями исходного кропа.

import numpy as np

# --- параметры (подобраны на отладочных кропах qwen_refine_new2) -----------
ZONE_FRAC = 0.28          # размер угловой зоны (доля от размера кропа)
EDGE_PERCENTILE = 90      # порог карты рёбер (перцентиль модуля Шарра)
MAX_PER_ZONE = 14         # максимум точек в одной зоне
MIN_DIST = 7              # минимальное расстояние между точками, px
TPL = 11                  # размер шаблона корреляции (нечётный!)
SEARCH = 14               # радиус поиска соответствия, px
MIN_NCC = 0.50            # минимальная корреляция соответствия
NCC_CONFIDENT = 0.80      # выше - доверяем даже без проверки на уникальность
NCC_MARGIN = 0.03         # насколько лучший пик должен быть лучше второго
MIN_POINTS = 8            # минимум соответствий для фита
MIN_SPREAD = 12.0         # минимум разброса точек по осям, px
INLIER_TOL = 2.5          # допуск "хорошей" точки, px
MAX_SCALE_DEV = 0.03      # допустимое отклонение масштаба, +/-3 %
MAX_SHIFT = 20.0          # допустимый сдвиг, px
MIN_IMPROVE = 0.30        # на сколько должен упасть максимум смещения
MIN_MEANINGFUL = 0.75     # минимальный "полезный" сдвиг, px

# --- параметры проверки шва -------------------------------------------------
SEAM_BAND_FRAC = 0.12     # ширина краевой полосы (доля от размера кропа)
SEAM_MIN_PIXELS = 200     # минимум пикселей в полосе для оценки
SEAM_TOL = 0.98           # warped должен быть лучше raw хотя бы на 2 %


def scharr_mag(img_bgr):
    """Модуль градиента Шарра - карта рёбер (структура, а не текстура)."""
    import cv2
    if img_bgr.ndim != 3 or img_bgr.shape[2] not in (3, 4):
        raise ValueError("Scharr: ожидался HxWx3, получено %s" % (img_bgr.shape,))
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy)


def _zones(h, w, frac=ZONE_FRAC):
    """8 опорных зон кропа: 4 угла + 4 середины сторон.

    Зоны прижаты к краям: там патч встречается со сценой, и именно там виден
    шов. Середина кропа (где фигура) в оценке не участвует.
    """
    bw = max(8, int(w * frac))
    bh = max(8, int(h * frac))
    my0, my1 = int(h * 0.35), int(h * 0.65)
    mx0, mx1 = int(w * 0.35), int(w * 0.65)
    return [
        (0, 0, bw, bh),                  # левый верхний угол
        (w - bw, 0, w, bh),              # правый верхний
        (0, h - bh, bw, h),              # левый нижний
        (w - bw, h - bh, w, h),          # правый нижний
        (0, my0, bw, my1),               # середина левой стороны
        (w - bw, my0, w, my1),           # середина правой стороны
        (mx0, 0, mx1, bh),               # середина верхней стороны
        (mx0, h - bh, mx1, h),           # середина нижней стороны
    ]


def edge_points(crop_bgr, mask=None, frac=ZONE_FRAC, max_per_zone=MAX_PER_ZONE):
    """Наиболее информативные точки кропа: углы с сильным градиентом.

    Для каждой из 8 зон берём точки Ши-Томаси на карте рёбер и оставляем
    самые "информативные": высокий модуль градиента + пространственная
    разнесённость. Точки в зонах, закрытых фигурой (mask=False), не берём.
    """
    import cv2
    h, w = crop_bgr.shape[:2]
    mag = scharr_mag(crop_bgr)
    thr = float(np.percentile(mag, EDGE_PERCENTILE))
    em = ((mag > thr).astype(np.uint8)) * 255
    if mask is not None:
        em[~mask] = 0
    cand = cv2.goodFeaturesToTrack(em, maxCorners=400, qualityLevel=0.003,
                                   minDistance=3)
    if cand is None:
        return []
    pts = []
    for q in cand.reshape(-1, 2):
        x, y = int(round(q[0])), int(round(q[1]))
        if x < TPL or y < TPL or x > w - TPL - 1 or y > h - TPL - 1:
            continue
        pts.append((x, y, float(mag[y, x])))
    out = []
    for (x0, y0, x1, y1) in _zones(h, w, frac):
        inzone = [p for p in pts if x0 <= p[0] < x1 and y0 <= p[1] < y1]
        if not inzone:
            continue
        inzone.sort(key=lambda p: -p[2])
        picked = []
        for p in inzone:
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= MIN_DIST * MIN_DIST
                   for q in picked):
                picked.append(p)
            if len(picked) >= max_per_zone:
                break
        out.extend(picked)
    return out


def match_points(crop_bgr, patch_bgr, pts, search=SEARCH, min_ncc=MIN_NCC):
    """Соответствия crop -> patch по нормированной кросс-корреляции.

    Шаблон 11x11 из кропа ищется в окне patch'а радиусом search. Матч берётся
    только если он достаточно уверенный И (уверенный ИЛИ явно лучше второго
    пика) - иначе точка "уезжает" на случайно похожий кусок.
    """
    import cv2
    g1 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    h, w = g1.shape
    r = TPL // 2
    P, Q, S = [], [], []
    for p in pts:
        px, py = int(p[0]), int(p[1])
        if px < r or py < r or px > w - r - 1 or py > h - r - 1:
            continue
        tpl = g1[py - r:py + r + 1, px - r:px + r + 1].astype(np.float32)
        x0 = max(0, px - r - search)
        y0 = max(0, py - r - search)
        x1 = min(w, px + r + search + 1)
        y1 = min(h, py + r + search + 1)
        reg = g2[y0:y1, x0:x1].astype(np.float32)
        if reg.shape[0] < TPL or reg.shape[1] < TPL:
            continue
        resp = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(resp)
        if mx < min_ncc:
            continue
        # второй пик (за пределами окна первого) - признак неоднозначности
        resp2 = resp.copy()
        ly, lx = loc
        resp2[max(0, ly - 3):ly + 4, max(0, lx - 3):lx + 4] = -2.0
        second = float(resp2.max())
        if mx < NCC_CONFIDENT and (mx - second) < NCC_MARGIN:
            continue
        P.append((px, py))
        Q.append((loc[0] + x0 + r, loc[1] + y0 + r))
        S.append(float(mx))
    if len(P) < MIN_POINTS:
        return None
    return (np.array(P, dtype=np.float64), np.array(Q, dtype=np.float64),
            np.array(S, dtype=np.float64))


def _wls_axis(p, q, w=None):
    """Взвешенный МНК по одной оси: q ~ s*p + d."""
    if w is None:
        w = np.ones(len(p), dtype=np.float64)
    wsum = float(w.sum())
    if wsum < 1e-9:
        return 1.0, 0.0
    pm = float((w * p).sum() / wsum)
    qm = float((w * q).sum() / wsum)
    den = float((w * (p - pm) ** 2).sum())
    if den < 1e-9:
        return 1.0, float(qm - pm)
    s = float((w * (p - pm) * (q - qm)).sum() / den)
    return s, float(qm - s * pm)


def _disp(P, Q, sx, sy, dx, dy):
    """Смещение каждой точки при заданном преобразовании."""
    rx = Q[:, 0] - (sx * P[:, 0] + dx)
    ry = Q[:, 1] - (sy * P[:, 1] + dy)
    return np.sqrt(rx * rx + ry * ry)


def robust_inliers(P, Q, tol=INLIER_TOL, rounds=4):
    """Отброс выбросов: фигура в патче перерисована, её точки не соответствуют.

    Итеративно: МНК по всем -> оставляем точки с остатком не больше
    max(tol, 3 * медиана остатков) -> МНК по оставшимся. Повторяем.
    """
    keep = np.ones(len(P), dtype=bool)
    for _ in range(rounds):
        if int(keep.sum()) < MIN_POINTS:
            break
        sx, dx = _wls_axis(P[keep, 0], Q[keep, 0])
        sy, dy = _wls_axis(P[keep, 1], Q[keep, 1])
        d = _disp(P, Q, sx, sy, dx, dy)
        med = float(np.median(d[keep]))
        thr = max(tol, 3.0 * med)
        new = d <= thr
        if int(new.sum()) < MIN_POINTS:
            break
        if int(new.sum()) == int(keep.sum()):
            keep = new
            break
        keep = new
    return keep


def _clamp_scale(sx, sy):
    lo, hi = 1.0 - MAX_SCALE_DEV, 1.0 + MAX_SCALE_DEV
    return float(min(max(sx, lo), hi)), float(min(max(sy, lo), hi))


def _clamp(sx, sy, dx, dy):
    sx, sy = _clamp_scale(sx, sy)
    dx = float(min(max(dx, -MAX_SHIFT), MAX_SHIFT))
    dy = float(min(max(dy, -MAX_SHIFT), MAX_SHIFT))
    return sx, sy, dx, dy


def minimax_fit(P, Q, iters=60):
    """Чебышёвская регрессия: минимизируем МАКСИМАЛЬНОЕ смещение точек.

    Обычный МНК минимизирует средний квадрат - шов портит худшая точка, а не
    средняя, поэтому нужен минимум по максимуму.

    Считаем итеративно взвешенным МНК (IRLS): вес точки падает как
    1/(смещение+eps)^p, p растёт - это сходится к минимуму по максимуму.

    Важно: IRLS с растущим p неустойчив (вес сходится к одной точке, фит
    уезжает). Поэтому:
      * параметры зажаты в доверительной области (масштаб +-3 %, сдвиг
        +-20 px) - Qwen так дрейфует, больше не нужно;
      * запоминается ЛУЧШИЙ по максимуму смещения кандидат, а не последний;
      * старт - обычный МНК, поэтому результат никогда не хуже МНК.

    Параметры разделены по осям (scale+shift без поворота), поэтому фит
    считается независимо для X и Y.
    """
    sx, dx = _wls_axis(P[:, 0], Q[:, 0])
    sy, dy = _wls_axis(P[:, 1], Q[:, 1])
    sx, sy = _clamp_scale(sx, sy)
    best = (sx, sy, dx, dy)
    best_m = float(_disp(P, Q, sx, sy, dx, dy).max())
    eps = 0.5
    for i in range(iters):
        p_exp = 1.0 + 4.0 * (i / float(max(1, iters - 1)))
        d = _disp(P, Q, sx, sy, dx, dy)
        w = 1.0 / np.power(d + eps, p_exp)
        w = w / max(1e-12, float(w.max()))
        nsx, ndx = _wls_axis(P[:, 0], Q[:, 0], w)
        nsy, ndy = _wls_axis(P[:, 1], Q[:, 1], w)
        nsx, nsy = _clamp_scale(nsx, nsy)
        ndx = float(min(max(ndx, -MAX_SHIFT), MAX_SHIFT))
        ndy = float(min(max(ndy, -MAX_SHIFT), MAX_SHIFT))
        m = float(_disp(P, Q, nsx, nsy, ndx, ndy).max())
        if m < best_m - 1e-6:
            best_m = m
            best = (nsx, nsy, ndx, ndy)
        sx, sy, dx, dy = best
    return best


def translation_fit(P, Q):
    """Робастный сдвиг без масштаба: медиана смещений точек.

    Запасной вариант: когда масштаб вырождается (точки вырождены, фит
    нестабилен), сдвиг по медиане всё равно снимает основную часть шва.
    """
    dxs = Q[:, 0] - P[:, 0]
    dys = Q[:, 1] - P[:, 1]
    return 1.0, 1.0, float(np.median(dxs)), float(np.median(dys))


def warp(patch_bgr, crop_bgr, sx, sy, dx, dy):
    """Применить преобразование к патчу; пустоты - пикселями оригинала.

    C(x, y) = patch(sx*x + dx, sy*y + dy).
    """
    import cv2
    h, w = patch_bgr.shape[:2]
    A = np.array([[sx, 0.0, dx], [0.0, sy, dy]], dtype=np.float32)
    out = cv2.warpAffine(patch_bgr, A, (w, h),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    xs = np.arange(w) * sx + dx
    ys = np.arange(h) * sy + dy
    bad_x = (xs < 0) | (xs > w - 1)
    bad_y = (ys < 0) | (ys > h - 1)
    if bad_x.any():
        out[:, bad_x] = crop_bgr[:, bad_x]
    if bad_y.any():
        out[bad_y, :] = crop_bgr[bad_y, :]
    return out


def figure_mask(h, w, fig_box, erode=9):
    """Маска "где можно искать фон": всё, кроме фигуры (и её окантовки)."""
    mask = np.ones((h, w), dtype=bool)
    if fig_box is None:
        return mask
    x1, y1, x2, y2 = [int(round(v)) for v in fig_box]
    mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = False
    try:
        import cv2
        mask = cv2.erode(mask.astype(np.uint8), np.ones((erode, erode), np.uint8)).astype(bool)
    except Exception:
        pass
    return mask


def expansion_ring(h, w, fig_box):
    """ТОЛЬКО пиксели, которыми кроп расширялся (кроп минус bbox фигуры).

    В ECC идёт именно этот край кропа. Фигуру Qwen перерисует - её рёбра
    в выравнивании только мешают: сравнивать надо то, что стыкуется с
    патчем по шву.
    """
    m = np.ones((h, w), dtype=bool)
    if fig_box is None:
        return m
    x1, y1, x2, y2 = [int(round(v)) for v in fig_box]
    m[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = False
    return m


def band_mask(h, w, band=None):
    """Кольцо у краёв кропа - там патч встречается со сценой (там шов)."""
    if band is None:
        band = max(8, int(min(h, w) * SEAM_BAND_FRAC))
    band = max(4, min(int(band), max(1, min(h, w) // 3)))
    m = np.zeros((h, w), dtype=bool)
    m[:band, :] = True
    m[h - band:, :] = True
    m[:, :band] = True
    m[:, w - band:] = True
    return m


def seam_error(crop_bgr, patch_bgr, mask=None, band=None):
    """Насколько фон патча расходится со сценой по краю кропа.

    Считаем по картам рёбер (Шарр): сдвинутый фон даёт расходящиеся рёбра -
    это и есть та самая ступенька-шов. Возвращает (среднее, медиана).
    """
    h, w = crop_bgr.shape[:2]
    if patch_bgr.shape[:2] != (h, w):
        return None
    e1 = scharr_mag(crop_bgr)
    e2 = scharr_mag(patch_bgr)
    m = band_mask(h, w, band)
    if mask is not None:
        m = m & mask
    if int(m.sum()) < SEAM_MIN_PIXELS:
        return None
    d = np.abs(e1 - e2)[m]
    return (float(d.mean()), float(np.median(d)))


def align(crop_bgr, patch_bgr, fig_box=None, verbose=False):
    """Главная функция: оценить и (по необходимости) применить выравнивание.

    Возвращает (patch_aligned_or_None, info). info["applied"] говорит, было
    ли преобразование применено; info["max_before"]/["max_after"] - максимум
    смещения точек до и после (px).
    """
    info = {"applied": False}
    if patch_bgr is None or crop_bgr is None:
        info["reason"] = "нет патча"
        return None, info
    if crop_bgr.shape != patch_bgr.shape:
        info["reason"] = "разные размеры"
        return None, info

    h, w = crop_bgr.shape[:2]
    mask = figure_mask(h, w, fig_box)
    pts = edge_points(crop_bgr, mask)
    info["points"] = len(pts)
    if not pts:
        info["reason"] = "нет точек"
        return None, info

    mq = match_points(crop_bgr, patch_bgr, pts)
    if mq is None and fig_box is not None:
        # ФИгура закрыла почти весь кроп - фоновых углов не нашлось. Пробуем
        # без маски фигуры: выбросы (перерисованная фигура) отсечёт trim.
        mask = np.ones((h, w), dtype=bool)
        pts = edge_points(crop_bgr, mask)
        info["no_fig_mask"] = True
        mq = match_points(crop_bgr, patch_bgr, pts)
    if mq is None:
        info["reason"] = "мало соответствий"
        return None, info
    P, Q, S = mq
    info["matched"] = len(P)

    keep = robust_inliers(P, Q)
    Pi, Qi = (P[keep], Q[keep]) if int(keep.sum()) >= MIN_POINTS else (P, Q)
    info["inliers"] = int(keep.sum())

    spread_x = float(Pi[:, 0].max() - Pi[:, 0].min())
    spread_y = float(Pi[:, 1].max() - Pi[:, 1].min())
    if spread_x < MIN_SPREAD or spread_y < MIN_SPREAD:
        info["reason"] = "точки в одном месте"
        info["spread"] = (float(round(spread_x, 1)), float(round(spread_y, 1)))
        return None, info

    before = float(_disp(Pi, Qi, 1.0, 1.0, 0.0, 0.0).max())

    # кандидаты: чебышёвский фит (сдвиг+масштаб) и робастный сдвиг.
    # Выбираем не по точкам, а по шву - он и есть то, что видно глазом.
    cands = [minimax_fit(Pi, Qi), translation_fit(Pi, Qi)]
    s_raw = seam_error(crop_bgr, patch_bgr, mask)
    info["seam_raw"] = float(round(s_raw[0], 2)) if s_raw else -1.0

    best = None
    for (sx, sy, dx, dy) in cands:
        sx, sy, dx, dy = _clamp(sx, sy, dx, dy)
        meaningless = (abs(dx) < MIN_MEANINGFUL and abs(dy) < MIN_MEANINGFUL
                       and abs(sx - 1.0) < 0.002 and abs(sy - 1.0) < 0.002)
        if meaningless:
            continue
        m = float(_disp(Pi, Qi, sx, sy, dx, dy).max())
        if m > before * 1.2 + 1.0:
            # фит развалил соответствия - не рассматриваем
            continue
        warped_c = warp(patch_bgr, crop_bgr, sx, sy, dx, dy)
        s_new = seam_error(crop_bgr, warped_c, mask)
        if s_new is None:
            continue
        score = s_new[0]
        if best is None or score < best[0]:
            best = (score, sx, sy, dx, dy, m, warped_c, s_new[0])

    if best is None:
        info["reason"] = "нет подходящего кандидата"
        info["max_before"] = round(before, 2)
        return None, info

    score, sx, sy, dx, dy, after, warped, seam_new = best
    med_after = float(np.median(_disp(Pi, Qi, sx, sy, dx, dy)))
    # float(): иначе numpy.float64 не сериализуется в JSON (лог не пишется)
    info.update({
        "max_before": float(round(before, 2)),
        "max_after": float(round(after, 2)),
        "med_after": float(round(med_after, 2)),
        "sx": float(round(sx, 5)), "sy": float(round(sy, 5)),
        "dx": float(round(dx, 2)), "dy": float(round(dy, 2)),
        "seam_new": float(round(seam_new, 2)),
    })

    # ПРОВЕРКА: шов по краю кропа должен стать меньше. Если фон Qwen
    # перерисовал целиком - никакое преобразование не поможет, и мы не
    # трогаем кадр.
    if s_raw is not None and seam_new > s_raw[0] * SEAM_TOL:
        info["reason"] = "шов не уменьшился (%.1f -> %.1f)" % (s_raw[0], seam_new)
        return None, info
    if s_raw is None and after > (1.0 - MIN_IMPROVE) * before:
        info["reason"] = "фит не улучшил максимум (%.1f -> %.1f)" % (before, after)
        return None, info

    info["applied"] = True
    if verbose:
        print("[Align] точки %d -> совпадений %d (inliers %d) | max %.2f -> %.2f px "
              "(медиана %.2f) | sx=%.4f sy=%.4f dx=%+.2f dy=%+.2f | шов %.1f -> %.1f"
              % (len(pts), len(P), int(keep.sum()), before, after, med_after,
                 sx, sy, dx, dy, info.get("seam_raw", -1), info.get("seam_new", -1)),
              flush=True)
    return warped, info

ALIGN_LOG = os.environ.get("ALIGN_LOG", "/runpod-volume/align_log.jsonl")


def _align_log(tag, gi, info):
    """Приложить решение по выравниванию в лог на томе.

    Пишем в cropsqmask/<тег>/ - эта папка заведомо пишется (туда кладутся
    отладочные кадры), плюс общий jsonl. Лог читается из S3 без доступа в pod.
    """
    try:
        import json as _json
        import time as _time
        rec = {"tag": tag, "girl": gi + 1, "ts": round(_time.time(), 3)}
        rec.update(info)
        line = _json.dumps(rec, ensure_ascii=False)
        try:
            d = os.path.join(DBG_DIR, tag) if tag else DBG_DIR
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "align.json"), "w", encoding="utf-8") as f:
                f.write(line)
        except Exception as exc:  # noqa: BLE001
            print("[GirlRefine] лог в cropsqmask не записан: %s" % exc, flush=True)
        with open(ALIGN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        print("[GirlRefine] лог выравнивания не записан: %s" % exc, flush=True)

def _np_bgr(t):
    """Тензор ComfyUI -> numpy BGR uint8 (H,W,3).

    Раскладка результата VAE-декода и ресайза в ComfyUI 0.34 плавает:
    бывает (1,H,W,C), бывает (1,1,H,W,C), а после common_upscale с
    5-мерным входом - ещё и переставленные оси. Раньше код брал arr[0] и
    резал arr[:, :, :3] - на лишней оси это давало (1,H,3,3), и сравнение
    с кропом падало ("разные размеры"), т.е. ВЫРАВНИВАНИЕ НЕ РАБОТАЛО ВООБЩЕ.
    Теперь приводим к (H,W,3) приведением, а не предположением.
    """
    import numpy as np
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim > 3:
        # (H,W,C) лежит в последних трёх осях
        arr = arr.reshape(arr.shape[-3], arr.shape[-2], arr.shape[-1])
    elif arr.ndim == 3 and arr.shape[2] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
        # похоже на (C,H,W) - переставляем оси
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    arr = np.ascontiguousarray(arr[:, :, :3])
    return (arr * 255.0).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()


def _order_by_depth(girls):
    """Порядок обработки девушек: от ДАЛЬНЕЙ к БЛИЖНЕЙ.

    Глубину даёт 3D-движок: в манифесте Godot у каждой девушки есть поле
    dist - расстояние до камеры. Чем больше dist, тем дальше девушка, и тем
    раньше её надо обработать: её кроп вырезается из кадра, где ещё нет
    ближних девушек, а вклеивается она первой - и ближняя ложится поверх.

    Если глубины нет ни у кого - порядок манифеста не трогаем.
    """
    n = len(girls)
    idx = list(range(n))
    dists = []
    for g in girls:
        d = g.get("dist") if isinstance(g, dict) else None
        try:
            d = float(d)
        except (TypeError, ValueError):
            d = None
        dists.append(d)
    if all(d is None for d in dists):
        print("[GirlRefine] в манифесте нет глубины (dist) - порядок не меняем",
              flush=True)
        return idx
    # девушки без dist считаем ближними (обрабатываются последними)
    order = sorted(idx, key=lambda i: (-(dists[i] if dists[i] is not None else -1e18)))
    print("[GirlRefine] порядок по глубине: %s" % (
        ", ".join("g%d(dist=%s)" % (i + 1, dists[i]) for i in order)), flush=True)
    return order


def _vram_total_gb():
    """Объём VRAM видеокарты в ГБ (None, если не удалось определить)."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    except Exception:
        pass
    return None


def _free_vram_gb():
    """Свободная VRAM в ГБ (None, если не удалось определить)."""
    try:
        import torch
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            return free / (1024.0 ** 3)
    except Exception:
        pass
    return None


def _reload_text_encoders(clip):
    """Загрузить текстовый энкодер обратно в VRAM."""
    try:
        import comfy.model_management as mm
        mm.load_models([clip])
        print("[GirlRefine] текстовый энкодер загружен обратно", flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[GirlRefine] не удалось загрузить энкодер:", exc, flush=True)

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


class GirlRefinePlain:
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
                        "position in the frame. Preserve the surrounding environment "
                        "exactly as in the input image, including all visible "
                        "background lines and edges. The edited image must align "
                        "precisely with the original for seamless compositing. Make "
                        "the skin, the hair and the eyes realistic and detailed. Keep "
                        "the image clean and free of grain or artifacts."),
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0,
                                   "step": 0.01}),
                "refine_megapixels": ("FLOAT", {"default": 1.0, "min": 0.1,
                                                "max": 8.0, "step": 0.1}),
                "crop_margin": ("FLOAT", {
                    "default": 12.0, "min": 0.0, "max": 64.0, "step": 1.0,
                    "tooltip": "Запас вокруг фигуры, ПИКСЕЛИ - чтобы не обрезать "
                               "руки и ноги. Доля от размера кропа давала у высоких "
                               "фигур +32 px пустоты сверху и снизу."}),
                "crop_min_width": ("FLOAT", {
                    "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Минимальная ширина кропа (доля от его высоты). У "
                               "узких фигур (вид со спины) кроп был полосой 1:6, "
                               "и в зоне шва оставалось 5 px - метрике не на "
                               "что было держаться, выравнивание уезжало."}),
                "feather": ("INT", {"default": 24, "min": 0, "max": 512}),
                "detector_path": ("STRING", {
                    "default": os.environ.get("DETECTOR_PATH",
                              "/runpod-volume/models/ultralytics/detect/yolo11s_640.onnx"),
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
                "align_shift": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Искать сдвиг фона внутри кропа (по краям кропа) "
                               "и сдвигать патч по сцене, заливая освободившуюся "
                               "полосу оригиналом. Убирает ступеньку на границе "
                               "кропа, когда Qwen уводит фон."}),
                "refine_attempts": ("INT", {
                    "default": 5, "min": 1, "max": 8,
                    "tooltip": "Сколько раз перерисовывать кроп с новым seed, если "
                               "метрика шва не проходит (hit_rate ниже порога). "
                               "1 = без перегенерации."}),
            },
            "optional": {
                "negative": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Negative-промпт для refine-кропа. При CFG>1 "
                               "работает как запрет (лишние руки, пальцы)."}),
                "sampler_name": ("STRING", {"default": "euler"}),
                "scheduler": ("STRING", {"default": "simple"}),
                "tag": ("STRING", {"default": "", "multiline": False,
                                   "tooltip": "Подпапка для отладочных кадров - иначе "
                                              "все кадры пишут в один файл."}),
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
                align_shift=True, sampler_name="euler", scheduler="simple",
                verbose=False, tag="", negative="", refine_attempts=5,
                crop_min_width=0.4):
        try:
            return cls._run(model, clip, vae, image, prompt, seed, steps, cfg,
                            refine_megapixels, crop_margin, feather, detector_path,
                            girls_json, detector_conf, expand_x, expand_y_bottom,
                            expand_y_top, align_shift, sampler_name, scheduler,
                            verbose, tag, negative, refine_attempts, crop_min_width)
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
             align_shift=True, sampler_name="euler", scheduler="simple",
             verbose=False, tag="", negative="", refine_attempts=5,
             crop_min_width=0.4):

        # Тайминги по этапам (28.12): где уходит время кадра.
        # Счётчики инициализируем ДО ранних выходов, иначе в ветке с
        # нормальной картинкой _T не определён (UnboundLocalError).
        _T = {"crop": 0.0, "clip": 0.0, "vae_enc": 0.0, "sample": 0.0,
              "decode": 0.0, "metric": 0.0, "paste": 0.0,
              "forwards": 0}
        _t_all = time.time()

        if image is None or image.shape[0] == 0:
            empty = torch.zeros((1, 8, 8, 3)) if image is None else image.clone()
            return (empty, 0, 0)

        import comfy.sample
        import comfy.utils
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
        from comfy_extras.nodes_flux import FluxKontextMultiReferenceLatentMethod

        scene = image[:1]
        _, h, w, _ = scene.shape
        _save_debug("scene", scene, tag)

        # --- манифест из Godot -------------------------------------------------
        girls = []
        src_width = 0.0
        if girls_json.strip():
            try:
                data = json.loads(girls_json.lstrip("\ufeff"))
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
        #
        # ПОРЯДОК ПО ГЛУБИНЕ (31.12): девушки обрабатываются от дальней к
        # ближней (глубину даёт 3D-движок: поле dist в манифесте). Кроп каждой
        # вырезается из ТЕКУЩЕГО кадра, где уже вклеены дальние девушки, и
        # вклейка идёт поверх них - поэтому перекрытия ложатся как в жизни.

        out = scene.clone()
        refined = 0
        order = _order_by_depth(girls)
        vram_gb = _vram_total_gb()
        keep_clip = vram_gb is None or vram_gb >= CLIP_KEEP_VRAM_GB
        clip_loaded = True
        print("[GirlRefine] порядок (дальние -> ближние): %s" % (
            ", ".join("g%d(dist=%s)" % (i + 1, girls[i].get("dist"))
                      for i in order)), flush=True)
        print("[GirlRefine] VRAM %s ГБ: текстовый энкодер %s" % (
            ("%.0f" % vram_gb) if vram_gb else "?",
            "остаётся в VRAM" if keep_clip else "выгружается между девушками"),
            flush=True)

        for depth_pos, gi in enumerate(order):
            girl = girls[gi]
            anchor_src = girl.get("anchor", None)
            if not anchor_src:
                continue
            anchor = (float(anchor_src[0]) * scale, float(anchor_src[1]) * scale)

            # Кадр для детекции - ТЕКУЩИЙ (уже с вклеенными дальними).
            bgr = (out[0, :, :, :3].detach().cpu().numpy() * 255.0) \
                .clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()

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
            dets = []
            if box3d is not None:
                det_box, det_score, dets = _detect_person(bgr, box3d, anchor, w, h,
                                                          detector_path, detector_conf,
                                                          verbose)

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
            fig_box = box[:4]

            # Видна ли девушка целиком? YOLO видит только ВИДИМУЮ часть, а
            # 3D-бокс - всю фигуру (включая закрытую стойкой/диваном). Если
            # видно меньше HIDDEN_MIN_VISIBLE - низ закрыт предметом: базовый
            # промпт требует ноги и ботфорты, которых в кропе нет, и Qwen
            # дорисует тело поверх предмета.
            hidden = False
            if box3d is not None:
                bh3 = box3d[3] - box3d[1]
                if bh3 > 0:
                    gap = (box3d[3] - box[3]) / bh3
                    if gap > HIDDEN_MAX_BOTTOM_GAP:
                        hidden = True
                        if verbose:
                            print("[GirlRefine] g%d: низ фигуры закрыт (%.0f%%) - "
                                  "промпт 'только видимое'" % (
                                      gi + 1, gap * 100.0), flush=True)

            # Расширяем бокс: YOLO обрезает конечности, прижатые к телу
            # (кисти висят вдоль тела и выходят за силуэт). Без запаса кисти
            # остаются за кропом - и refine их не дорисовывает.
            bx1, by1, bx2, by2 = box[:4]
            bw = bx2 - bx1
            bh = by2 - by1
            box = (bx1 - bw * expand_x,
                   by1 - bh * expand_y_top,
                   bx2 + bw * expand_x,
                   by2 + bh * expand_y_bottom)

            # Минимальная ширина кропа (29.12): у фигуры, снятой со спины, кроп
            # вырождался в полосу 1:6, и в зоне шва оставалось 5 px - метрике
            # не на что было держаться, и выравнивание уезжало на пиксели.
            if crop_min_width > 0:
                min_w = crop_min_width * (box[3] - box[1])
                if (box[2] - box[0]) < min_w:
                    cx = (box[0] + box[2]) / 2.0
                    nx1 = cx - min_w / 2.0
                    nx2 = cx + min_w / 2.0
                    if nx1 < 0:
                        nx2 -= nx1
                        nx1 = 0.0
                    if nx2 > w:
                        nx1 -= (nx2 - w)
                        nx2 = float(w)
                        if nx1 < 0:
                            nx1 = 0.0
                    box = (nx1, box[1], nx2, box[3])
            # Запас вокруг фигуры - в ПИКСЕЛЯХ (29.12): доля от размера кропа
            # давала у высоких фигур +32 px пустоты сверху и снизу.
            x1 = max(0.0, box[0] - crop_margin)
            y1 = max(0.0, box[1] - crop_margin)
            x2 = min(float(w), box[2] + crop_margin)
            y2 = min(float(h), box[3] + crop_margin)
            cw = int(round(x2 - x1))
            ch = int(round(y2 - y1))
            if cw < 16 or ch < 16:
                continue

            # В кропе может быть ВТОРАЯ фигура (другая девушка или посетитель).
            # Обычный промпт ("Redraw only the woman") её вычистит, и вклейка
            # затрёт её в кадре (01.01.27). Если вторая фигура есть - включаем
            # отдельный промпт; если её нет - промпт остаётся РОВно как был.
            variant, other_in_front, frac = _overlap_relation(
                girls, gi, scale, (x1, y1, x2, y2), dets, det_box)
            if variant != "none" and verbose:
                print("[GirlRefine] g%d: в кропе вторая фигура (%.0f%% её бокса) - %s" % (
                    gi + 1, frac * 100.0,
                    ("видна достаточно: 'не трогать её'" if variant == "strong"
                     else "только кусок: 'всё остальное как есть'")), flush=True)

            # Грани кропа, лежащие на границе кадра: растушёвки там нет.
            touch = (int(y1) <= 0, int(x1) + cw >= w,
                     int(y1) + ch >= h, int(x1) <= 0)

            # Кроп -> апскейл -> VAE -> кодирование.
            # Кроп берём из ТЕКУЩЕГО кадра: в нём уже есть вклеенные дальние
            # девушки, и Qwen перерисовывает ближнюю поверх них, а не поверх
            # исходной 3D-сцены.
            _t = time.time()
            crop = out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            _save_debug("src_g%d" % (gi + 1), crop, tag)
            total = int(refine_megapixels * 1024 * 1024)
            f = math.sqrt(total / float(cw * ch))
            tw, th = _fit_upscale(cw, ch, f, total)
            big = comfy.utils.common_upscale(crop.movedim(-1, 1), tw, th, "area",
                                           "disabled")
            big = big.movedim(1, -1)
            _T["crop"] += time.time() - _t

            # Текстовый энкодер: на 48 ГБ он остаётся в VRAM (UNET 16 ГБ +
            # энкодер 6 ГБ + активации помещаются), поэтому кодируем каждую
            # девушку подряд без перезагрузки. На маленьких картах VRAM
            # энкодер выгружается перед сэмплом и грузится обратно.
            if not clip_loaded:
                _reload_text_encoders(clip)
                clip_loaded = True
            _t = time.time()
            cond_out = TextEncodeQwenImageEditPlus.execute(
                clip, girl_prompt(girl, prompt, variant, other_in_front, hidden),
                vae, big, None, None)
            conditioning = _unwrap(cond_out)
            _T["clip"] += time.time() - _t

            # Negative для refine-кропа: раньше сэмплер получал positive ==
            # negative, т.е. CFG был no-op и запреты не работали. При CFG>1
            # negative становится настоящим запретом (лишние руки, пальцы).
            neg_cond = None
            if negative and negative.strip():
                neg_out = TextEncodeQwenImageEditPlus.execute(
                    clip, negative, vae, big, None, None)
                neg_cond = _unwrap(neg_out)
            method_out = FluxKontextMultiReferenceLatentMethod.execute(
                conditioning, "index_timestep_zero")
            conditioning = _unwrap(method_out)

            _t = time.time()
            latent = vae.encode(big[:, :, :, :3])
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            _T["vae_enc"] += time.time() - _t

            if keep_clip and clip_loaded:
                # На 48 ГБ энкодер остаётся в VRAM, но если под сэмплер
                # не хватает места (активации) - выгружаем, грузим обратно.
                free_gb = _free_vram_gb()
                if free_gb is not None and free_gb < CLIP_SAMPLE_HEADROOM_GB:
                    msg = 'свободно ' + '%.1f' % free_gb + ' ГБ - выгружаем энкодер'
                    print('[GirlRefine] ' + msg, flush=True)
                    _unload_text_encoders()
                    clip_loaded = False
            elif not keep_clip:
                # Маленькая карта: освобождаем VRAM под сэмплер.
                _unload_text_encoders()
                clip_loaded = False

            # --- НОВАЯ СХЕМА (24.12): метрика -> ECC -> перегенерация кропа ---
            # Кроп перерисовывается с новым seed, пока метрика шва не пройдёт:
            # иначе вклеивается патч, который Qwen "увёл", и на границе кропа
            # получается ступенька ("фон едет").
            crop_np = _np_bgr(crop)
            fb = None
            if fig_box is not None:
                bx1, by1, bx2, by2 = fig_box
                fb = (bx1 - x1, by1 - y1, bx2 - x1, by2 - y1)
            attempts = max(1, int(refine_attempts))
            best_patch = None
            best_metric = -1.0
            best_info = None
            attempt = 0
            for attempt in range(attempts):
                seed_a = int(seed + gi + attempt * 1000)
                _t = time.time()
                noise_a = comfy.sample.prepare_noise(latent, seed_a)
                samples = comfy.sample.sample(
                    model, noise_a, steps, cfg, sampler_name, scheduler,
                    conditioning, neg_cond or conditioning, latent_image=latent,
                    denoise=1.0, disable_noise=False, seed=seed_a,
                    callback=None, disable_pbar=True,
                )
                _T["sample"] += time.time() - _t
                _T["forwards"] += 1
                _t = time.time()
                patch_t = vae.decode(samples)
                _T["decode"] += time.time() - _t

                _save_debug("out_g%d_a%d" % (gi + 1, attempt), patch_t, tag)
                if attempt == 0:
                    _save_debug("out_g%d" % (gi + 1), patch_t, tag)
                # Патч обратно в размер кропа
                patch_t = comfy.utils.common_upscale(patch_t.movedim(-1, 1), cw, ch,
                                                    "area", "disabled")
                patch_t = patch_t.movedim(1, -1)
                patch_np = _np_bgr(patch_t)
                if not align_shift:
                    info = {"applied": False, "reason": "align_shift=off", "ok": True}
                    cand = patch_np
                else:
                    _t = time.time()
                    cand, info = decide_patch(crop_np, patch_np, fb, touch, verbose)
                    _T["metric"] += time.time() - _t

                info["attempt"] = attempt
                info["seed"] = seed_a
                info["crop"] = [int(cw), int(ch)]
                info["fig_box"] = None if fb is None else [int(v) for v in fb]
                info["dist"] = girl.get("dist")
                info["depth_pos"] = depth_pos
                _align_log(tag, gi, info)   # каждая попытка в лог
                # Метрика выключена (29.12) - кандидаты не сравниваем,
                # вклеивается единственная попытка.
                m_val = info.get("metric")
                if m_val is None or float(m_val) > best_metric:
                    best_metric = -1.0 if m_val is None else float(m_val)
                    best_patch = cand
                    best_info = dict(info)
                if verbose:
                    print("[GirlRefine] девушка %d, попытка %d: %s"
                          % (gi + 1, attempt + 1, info), flush=True)
                if info.get("ok"):
                    break
            if best_info is None:
                best_info = {"applied": False, "reason": "нет попыток"}
            best_info["attempts"] = attempt + 1
            best_info["metric_best"] = (round(best_metric, 4)
                                          if best_metric >= 0 else None)
            best_info["summary"] = True
            _align_log(tag, gi, best_info)
            # Вклеиваем ЛУЧШИЙ патч (29.12, решение пользователя): невклеенная
            # девушка (сцена: купальник, перекошенное лицо) хуже патча, а 20 с
            # GPU на попытки уходят впустую. Метрика выключена (29.12):
            # вклеиваем патч всегда.
            _t = time.time()
            _can_paste = best_patch is not None
            if _can_paste:
                patch = torch.from_numpy(
                    best_patch[:, :, ::-1].astype(np.float32) / 255.0
                ).unsqueeze(0).to(device=out.device, dtype=out.dtype)
                _save_debug("out_g%d_used" % (gi + 1), patch, tag)

                m = _feather_mask(cw, ch, feather, out.device, out.dtype,
                                  touch=touch)[None, :, :, None]
                region = out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
                out[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :] = \
                    region * (1 - m) + patch * m
                refined += 1
                _T["paste"] += time.time() - _t
                if not best_info.get("ok") and verbose:
                    print("[GirlRefine] девушка %d: вклеена с метрикой %s "
                          "(ниже порога %s, но это лучший результат)"
                          % (gi + 1, best_info.get("metric"), HIT_OK), flush=True)

        # Текстовый энкодер на 48 ГБ не выгружаем: он уже в памяти, а
        # выгрузка-загрузка между девушками стоит по 10-20 с каждая.
        if keep_clip and clip_loaded:
            _unload_text_encoders()

        # Итог по времени: где ушли секунды кадра.
        print(
            "[GirlRefine] тайминги: кропы %.2fс | CLIP %.2fс | VAE-энкод %.2fс | "
            "сэмплы %.2fс (%d форвардов) | декоды %.2fс | метрики %.2fс | "
            "вклейка %.2fс | ВСЕГО В НОДЕ %.2fс"
            % (_T["crop"], _T["clip"], _T["vae_enc"], _T["sample"],
               _T["forwards"], _T["decode"], _T["metric"], _T["paste"],
               time.time() - _t_all), flush=True)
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

# ПОЗА: в 3D девушка стоит. Без этой фразы refine иногда сажает её на предмет
# перед ней (табурет у ног в idle_bar_two) - Qwen перерисовывает фигуру целиком.
STANDING = (
    " She is standing."
)

# ЖЕСТЫ "для зала". Приходят из манифеста съёмки (поле "gesture") - там же
# решается, крупный ли план: жест ставится только близко к камере и когда
# девушка повёрнута к ней (иначе жест не читается).
#
# В 3D руки уже подняты (позы с рукой вверх) - иначе Qwen сначала стянет
# руки на пояс, а жест пририсует куда-то в сторону.
# ЖЕСТ ЗАМЕНЯЕТ ПОЗУ, а не добавляется к ней. Для девушки с жестом
# заморозка рук из базового промпта убирается - иначе Qwen оставляла бы
# поднятые руки и жест не читался.
#
# "and her other arm hangs down at her side" - обязательная часть: без неё
# Qwen дорисовывала лишнюю кисть рядом с жестом (третья рука в bar_close).
GESTURES = {
    "v_sign": " She holds one hand up beside her face with two fingers raised "
              "in a V sign, and her other arm hangs down at her side.",
    # Сердечко: обе руки перед грудью, локти опущены - не вверх.
    "heart": " She makes a heart shape with both hands in front of her chest, "
             "her elbows bent close to her body.",
    # Третий жест - знак "ок": большой и указательный палец кольцом.
    "ok": " She holds one hand up beside her face making an OK sign, her thumb "
          "and index finger touching in a circle, and her other arm hangs "
          "down at her side.",
    # Без слов "towards the camera" / "at the camera": Qwen реагирует на них
    # крупным планом лица (пробный "blows a kiss towards the camera" уводил
    # камеру к лицу).
    "wave": " She raises one hand and gives a friendly wave, her open palm "
            "facing forward, and her other arm hangs down at her side.",
}

# ФРАЗА-ЗАМОРОЗКА ПОЗЫ РУК (из базового refine-промпта клиента). У девушки с
# жестом она убирается: руки перерисовываются по жесту, а ноги и сапоги
# остаются на месте (перерисовка ног = босые ноги).
ARM_LOCK = (
    "Her arms, her hands and her legs stay exactly where they are in the "
    "input image, in the same position and the same angle, and her body "
    "keeps the same pose."
)
ARM_KEEP_LEGS = (
    "Her legs stay exactly where they are in the input image, in the same "
    "position and the same angle, and her body keeps the same pose."
)


# ВИД СО СПИНЫ. Тут Qwen ведёт себя иначе: базовый промпт говорит "the same
# face", и модель разворачивает девушку через плечо (лицо появляется там, где
# его быть не должно) - получается "3/4" вместо спины. Поэтому для спины:
#   * из базового промпта выкидываем "the same face," - лица в кадре нет;
#   * прямо говорим: спиной к камере, лицо не видно, голову не поворачивать;
#   * говорим про волосы (в исходнике их видно со спины) - Qwen рисует
#     девушку без волос, когда голову не видно.
BACK_VIEW = (
    " She is seen from behind, with her back to the camera: her face is not "
    "visible at all and her head is not turned. Her long hair falls down her back."
)


SAME_VIEW = (
    " Keep exactly the same view of her as in the input image: she is turned the "
    "same way as in the input, her head is not turned, and if her face is not "
    "visible in the input, her face must not be visible in the edit."
)


def _is_back_view(girl):
    """Спиной ли девушка к камере - по манифесту.

    У новых манифестов есть явное поле back_view (съёмка ставит его по углу
    персонажа к камере). У СТАРЫХ манифестов его нет, и доверять одному
    facing_camera нельзя: флаг мог устареть, а нода допишет "seen from
    behind" - и Qwen развернёт девушку лицом к камере (было на input_old).
    Для старых манифестов ракурс не утверждается, только запрет разворачивать.
    """
    if "back_view" in girl:
        return bool(girl.get("back_view"))
    angle = girl.get("angle")
    if angle is not None:
        try:
            return float(angle) >= 135.0
        except (TypeError, ValueError):
            return False
    return False


# ЧТО ДЕЛАЕТ ДЕВУШКА СЕЙЧАС - из манифеста ("anim"). Идёт, стоит или танцует:
# это тоже уходит в refine-промпт, чтобы Qwen не придумывал позу.
ACTIVITY = {
    "idle": "",   # про "стоит" уже говорит STANDING
    "walk": " She is walking.",
    "dance": " She is dancing.",
}


# ЧТО ДЕЛАЕТ ДЕВУШКА СЕЙЧАС - из манифеста ("anim"). Идёт, стоит или танцует:
# это тоже уходит в refine-промпт, чтобы Qwen не придумывал позу.
ACTIVITY = {
    "idle": " She is standing still.",
    "walk": " She is walking.",
    "dance": " She is dancing.",
}


# --- КРОП, ГДЕ ЕСТЬ ВТОРАЯ ФИГУРА (01.01.27) --------------------------------
#
# Обычный refine-промпт требует "Redraw only the woman" - Qwen вычищает из
# кропа всё, что похоже на второго человека. В парах-кадрах дальняя девушка
# попадала в кроп ближней, и после вклейки её не оставалось совсем.
# Когда в кропе реально есть вторая фигура, включаем ОТДЕЛЬНУЮ формулировку
# (кто foreground/background + "вторую не трогать"). Если второй фигуры в
# кропе нет - промпт остаётся РОВНО тем же, что был (регрессия не ломается).
# Какая доля бокса чужой фигуры должна попасть в кроп, чтобы считать,
# что она в кропе РЕАЛЬНО видна (иначе промпт не трогаем).
OVERLAP_MIN_FRACTION = 0.12

# Какая доля роста второй фигуры должна быть видна, чтобы её можно было
# НАЗВАТЬ в промпте (foreground/background). Если видно меньше - это кусок
# (рука, нога), называть нельзя: Qwen нарисует её целиком.
OVERLAP_MIN_VISIBLE_RATIO = 0.35

# --- ФИГУРА НАКРЫТА ПРЕДМЕТОМ (стойка, диван, клетка) -----------------------
#
# YOLO видит только ВИДИМУЮ часть девушки (низ закрыт стойкой), а базовый
# промпт требует "the same body ... her legs ... the boots stay on her feet".
# Ног в кропе нет - значит модель их дорисует, а вклейка накроет собой
# предмет, за которым девушка стоит (bar_behind_close: девушка за стойкой
# превратилась в полную фигуру ПЕРЕД стойкой, cc 0.16, вклейка без ECC).
#
# Поэтому для частично закрытой фигуры: убираем из промпта упоминания ног и
# обуви и говорим - рисовать только видимое, не дополнять фигуру.
# Какая доля низа фигуры может быть закрыта предметом, прежде чем мы
# признаём её частично закрытой. Меряем по НИЗУ: 3D-бокс - вся фигура
# (включая закрытую часть), детекция - только видимая.
HIDDEN_MAX_BOTTOM_GAP = 0.25

HIDDEN_STRIP = (
    # Ноги и обувь - УСЛОВНО: если их видно, они остаются как есть; если не
    # видно, их не требуется. Так девушка никогда не остаётся босиком и при
    # этом Qwen не дорисовывает то, чего в кропе нет.
    ("Her arms, her hands and her legs stay exactly where they are in the input "
     "image, in the same position and the same angle, and her body keeps the "
     "same pose.",
     "Her arms and her hands stay exactly where they are in the input image, in "
     "the same position and the same angle. If her legs are visible in this "
     "crop, they stay exactly where they are in the input image too, and her "
     "body keeps the same pose."),
    ("The black leather boots on her feet must stay exactly as they are, "
     "unchanged - do not remove the footwear.",
     "If her feet are visible in this crop, the black leather boots on them must "
     "stay exactly as they are, unchanged - do not remove the footwear."),
    ("Her black leather boots stay on her feet, on both feet.",
     "If her feet are visible in this crop, the black leather boots stay on her "
     "feet."),
    ("The body is fully nude, wearing no bra and no underwear.",
     "The visible part of her is fully nude, wearing no bra and no underwear."),
    ("Accurate anatomy, natural pose, two hands, two legs, five fingers on each "
     "hand.", "Accurate anatomy, natural pose, realistic hands, five fingers on "
     "each hand."),
)

HIDDEN_ONLY_VISIBLE = (
    " Only the part of her that is visible in this crop is in the picture: draw "
    "exactly that part of her and keep her in the same place in the frame. Do "
    "not complete her beyond what this crop shows and do not extend the picture "
    "past the edges of the crop. Everything that stands in front of her stays "
    "in front of her."
)


def _hidden_prompt(base):
    """Промпт для фигуры, которая накрыта предметом: рисуем как есть.

    Ноги/обувь, которых в кропе нет, убираем из текста (в нашем пайплайне
    упоминание части тела = команда её нарисовать). Предмет перед ней
    остаётся на месте - девушка за ним и должна быть нарисована.
    """
    out = base
    for frag, repl in HIDDEN_STRIP:
        out = out.replace(frag, repl)
    return out + HIDDEN_ONLY_VISIBLE

# Вторая фигура видна в кропе НОРМАЛЬНО (её видно достаточно, чтобы
# называть её словами). Тогда прямо говорим: её не трогать.
OVERLAP_KEEP_OTHER = (
    " The other woman in this crop is a separate person who is not being edited: "
    "she stays exactly as she is - the same position, the same size, the same "
    "pose and the same clothes - every visible part of her stays in the same "
    "place. Do not redraw her, do not remove her and do not merge her with the "
    "woman you are editing."
)

OVERLAP_KEEP_OTHER_UNKNOWN = (
    " The other person in this crop is not being edited: she stays exactly as "
    "she is - the same position, the same size, the same pose and the same "
    "clothes - every visible part of her stays in the same place. Do not redraw "
    "her, do not remove her and do not merge her with the woman you are editing."
)

# В кропе попал только КРАЕШЕК второй фигуры (меньше OVERLAP_MIN_FRACTION её
# бокса). Называть её словами нельзя - Qwen может дорисовать её целиком.
# Поэтому говорим про "всё остальное" без упоминания людей: краешек остаётся.
OVERLAP_KEEP_REST = (
    " Everything else in this crop stays exactly as it is: every other element, "
    "every line, every edge and every overlapping shape stays in the same place "
    "and is not redrawn, moved or removed."
)


def _overlap_prompt(base, other_in_front, strong=True):
    """Промпт для кропа, где в кадре есть вторая фигура.

    other_in_front=True  - вторая фигура ПЕРЕД отдаваемой (отдаваемая на заднем
                           плане);
    other_in_front=False - вторая фигура ПОЗАДИ отдаваемой;
    other_in_front=None  - вторая фигура есть, её глубина неизвестна.
    strong=True          - её видно достаточно, чтобы называть словами;
    strong=False         - в кропе только краешек: людей не называем, говорим
                           про "всё остальное" (иначе Qwen дорисует вторую).
    """
    if other_in_front is True:
        head = ("Redraw only the woman in the background, and keep the woman "
                "in the foreground exactly as she is."
                if strong else "Redraw only the woman in the background.")
        out = base.replace("Redraw only the woman.", head)
        return out + (OVERLAP_KEEP_OTHER if strong else OVERLAP_KEEP_REST)
    if other_in_front is False:
        head = ("Redraw only the woman in the foreground, and keep the woman "
                "in the background exactly as she is."
                if strong else "Redraw only the woman in the foreground.")
        out = base.replace("Redraw only the woman.", head)
        return out + (OVERLAP_KEEP_OTHER if strong else OVERLAP_KEEP_REST)
    head = ("Redraw only the woman in this crop, and keep the other person in "
            "it exactly as she is."
            if strong else "Redraw only the woman in this crop.")
    out = base.replace("Redraw only the woman.", head)
    return out + (OVERLAP_KEEP_OTHER_UNKNOWN if strong else OVERLAP_KEEP_REST)


def _others_in_crop(dets, chosen, crop):
    """Чужие фигуры, попавшие в кроп (кроме выбранной девушки)."""
    out = []
    cx1, cy1, cx2, cy2 = crop
    for d in dets:
        if chosen is not None:
            dcx = (d[0] + d[2]) * 0.5
            dcy = (d[1] + d[3]) * 0.5
            ccx = (chosen[0] + chosen[2]) * 0.5
            ccy = (chosen[1] + chosen[3]) * 0.5
            if abs(dcx - ccx) < 4.0 and abs(dcy - ccy) < 4.0:
                continue
        if d[2] <= cx1 or d[0] >= cx2 or d[3] <= cy1 or d[1] >= cy2:
            continue
        out.append(d)
    return out


def _overlap_relation(girls, gi, scale, crop, dets, chosen):
    """Какой вариант промпта нужен девушке gi.

    Возвращает (variant, other_in_front, frac):
      variant "none"   - второй фигуры в кропе нет: промпт прежний;
      variant "soft"   - в кропе есть ЧАСТЬ второй фигуры (или она может там
                        быть, но не опознана): людей НЕ называем, говорим
                        "всё остальное остаётся как есть" - иначе Qwen нарисует
                        отсутствующую фигуру целиком;
      variant "strong" - вторая фигура видна нормально (видно не меньше трети
                        её роста): называем её (foreground/background) и говорим
                        её не трогать.
    Своих девушек узнаём по 3D-боксам манифеста; посторонние (посетители)
    в расчёт не берутся - иначе девушка на постере посчиталась бы за фигуру.
    """
    try:
        my_dist = float(girls[gi].get("dist"))
    except (TypeError, ValueError):
        my_dist = None
    cx1, cy1, cx2, cy2 = crop
    found = False
    known_front = None

    def _relate(od):
        nonlocal known_front
        if my_dist is None or od is None:
            return
        in_front = od < my_dist
        known_front = in_front if known_front is None else (known_front or in_front)

    def _girl_box(g):
        bb = g.get("bbox")
        if not bb:
            return None
        gx = float(bb[0]) * scale
        gy = float(bb[1]) * scale
        return (gx, gy, gx + float(bb[2]) * scale, gy + float(bb[3]) * scale)

    # Триггер - Detection: чужая фигура должна РЕАЛЬНО попадать в кроп.
    # Пересечение 3D-боксов само по себе не считается: кропы могут
    # пересекаться, а силуэта второй девушки в кропе нет - тогда промпт
    # трогать нельзя (Qwen дорисует отсутствующую фигуру).
    variant = "none"
    frac = 0.0
    for gj, g in enumerate(girls):
        if gj == gi:
            continue
        gb = _girl_box(g)
        if gb is None:
            continue
        # Её 3D-бокс не пересекается с кропом - её тут заведомо нет.
        if gb[2] <= cx1 or gb[0] >= cx2 or gb[3] <= cy1 or gb[1] >= cy2:
            continue
        # Дальше: она МОЖЕТ быть в кропе. Ищем её детекцию.
        her_det = None
        her_area = None
        for d in _others_in_crop(dets, chosen, crop):
            dcx = (d[0] + d[2]) * 0.5
            dcy = (d[1] + d[3]) * 0.5
            if (gb[0] - 8.0 <= dcx <= gb[2] + 8.0
                    and gb[1] - 8.0 <= dcy <= gb[3] + 8.0):
                her_det = d
                break
        if her_det is None:
            # Детекции нет (YOLO кусок не узнал) - значит в кропе, возможно,
            # только обрезок. Людей не называем: мягкий вариант.
            if variant != "strong":
                variant = "soft"
            continue
        area = max(1.0, (her_det[2] - her_det[0]) * (her_det[3] - her_det[1]))
        ix = min(her_det[2], cx2) - max(her_det[0], cx1)
        iy = min(her_det[3], cy2) - max(her_det[1], cy1)
        if ix <= 0.0 or iy <= 0.0:
            continue
        part = (ix * iy) / area
        frac = max(frac, part)
        # Видна ли она нормально? Детекция - только видимая часть, 3D-бокс -
        # вся фигура. Видно меньше трети роста - это кусок, а не фигура.
        bh3 = gb[3] - gb[1]
        visible = (her_det[3] - her_det[1]) / bh3 if bh3 > 0 else 0.0
        if part >= OVERLAP_MIN_FRACTION and visible >= OVERLAP_MIN_VISIBLE_RATIO:
            variant = "strong"
            try:
                _relate(float(g.get("dist")))
            except (TypeError, ValueError):
                pass
        elif variant != "strong":
            variant = "soft"
    return variant, known_front, frac


def girl_prompt(girl, base, variant="none", other_in_front=None,
                 hidden=False):
    """Промпт для конкретной девушки: базовый + "работа с залом" + занятие + жест.

    overlap=True - в кропе есть вторая фигура: берётся отдельная формулировка
    (foreground/background + "вторую не трогать"). При overlap=False промпт
    РОВНО тот же, что был раньше.

    ЖЕСТ - только для стоящей девушки (anim == "idle"): жест это движение
    стоящей фигуры. У танцующей (съёмка 21 кадра) жеста в 3D-кадре нет, и фраза
    жеста дорисовывала кисть, которой в кадре нет (третья рука в bar_close).
    В живой съёмке (кнопка в игре) девушка стоит в IDLE и жест ей задан.
    """
    # Живая съёмка (кнопка в игре) сама собирает текст для девушки и кладёт его
    # в манифест (prompt_extra) - тогда промптом управляет игра, и ноду менять
    # больше не нужно. Ниже - запасной путь для обычных манифестов.
    if hidden:
        base = _hidden_prompt(base)
    if variant == "strong":
        base = _overlap_prompt(base, other_in_front, True)
    elif variant == "soft":
        # Кусок второй фигуры: людей не называем, говорим "всё остальное
        # остаётся как есть" - иначе Qwen дорисует отсутствующую фигуру.
        base = _overlap_prompt(base, None, False)
    activity = ACTIVITY.get(str(girl.get("anim", "")), "")
    extra = str(girl.get("prompt_extra", ""))
    if extra != "":
        return base + extra
    if not girl.get("facing_camera"):
        if _is_back_view(girl):
            return base.replace("the same face, ", "") + BACK_VIEW + STANDING + activity
        # Флаг может быть неверным (старый манифест) - не утверждаем ракурс.
        return base.replace("the same face, ", "") + SAME_VIEW + STANDING + activity
    gesture = girl.get("gesture", "")
    if gesture in GESTURES:
        # Жест ЗАМЕНЯЕТ позу. Три правки базы:
        #   1) снимаем заморозку рук (ARM_LOCK -> остаются только ноги): жест
        #      двигает руки, а заморозка держала их как в 3D-кадре (руки вверх);
        #   2) убираем "the same pose" - жест это и есть смена позы рук;
        #   3) не говорим "She is dancing." - это подталкивает Qwen поднять
        #      руки вверх (отсюда были "руки вверх как на расстрел").
        out = base.replace(ARM_LOCK, ARM_KEEP_LEGS)
        out = out.replace("the same body, the same face, the same pose,",
                          "the same body, the same face,")
        out += ENGAGE + STANDING
        out += GESTURES[gesture]
        return out
    return base + ENGAGE + STANDING + activity


NODE_CLASS_MAPPINGS = {"GirlRefinePlain": GirlRefinePlain}
NODE_DISPLAY_NAME_MAPPINGS = {"GirlRefinePlain": "Girl Refine Plain (Qwen, per-edge feather)"}


# ============================================================================
# НОВАЯ СХЕМА (24.12): метрика -> ECC -> перегенерация кропа.
#
# Старая схема искала характерные точки (Ши-Томаси) и подгоняла трансформацию
# по ним. На периодичной текстуре (ковёр, плитка) матчер давал ложные
# соответствия, и чебышёвский фит объяснял их глобальной РАСТЯЖКОЙ кропа
# (в сломанном кадре sy=1.026 - это 14 px разнобоя на краях кропа).
#
# Теперь:
#   1) трансформацию оцениваем БЕЗ точек - ECC по картам градиента;
#   2) результат проверяем метрикой hit_rate - совпадением СИЛЬНЫХ РЁБЕР
#      кропа и патча в зоне шва (кроп минус bbox фигуры);
#   3) если метрика не проходит - кроп перерисовывается с новым seed.
# ============================================================================

EDGE_PCT = 97           # порог "сильных" рёбер (перцентиль модуля Шарра)
HIT_RADIUS = 2          # допуск поиска партнёра ребра, px
HIT_OK = 0.78           # порог метрики (новая, по размытым картам градиента)
HIT_MIN = 0.30          # ниже - патч не из этой сцены (постер, чужой кадр): не вклеиваем
METRIC_SIGMA = 0.7      # размытие карт градиента в метрике: патч после warp размазан
ALIGN_STEP = 1.0        # шаг координатного спуска по сдвигу, px (делится пополам)
ALIGN_SCALE_STEP = 0.01 # шаг координатного спуска по масштабу (делится пополам)
HIT_MIN_EDGES = 120     # меньше рёбер в зоне - метрика не считается
ECC_ITERS = 150         # итераций ECC (было 500: на 34 кропах шов не меняется,
                         # время падает в 2.4 раза - ECC сходится за ~120 итераций,
                         # остальное он просто выматывал впустую)
SIFT_RATIO = 0.75        # порог Lowe для отбора соответствий SIFT
SIFT_MIN_INLIERS = 20    # минимум инлайнеров RANSAC, иначе старт не берём
ECC_MAX_SCALE_DEV = 0.05   # допустимое отклонение масштаба (+-5 %)
CLIP_SAMPLE_HEADROOM_GB = 14   # сколько свободной VRAM нужно сэмплеру;
                         # меньше - энкодер выгружаем на время сэмпла
CLIP_KEEP_VRAM_GB = 40     # на 48 ГБ текстовый энкодер не выгружаем между
                         # девушками (он нужен каждой: кроп следующей
                         # вырезается уже с вклеенными дальними)
# Допуска на поворот нет (30.12): поворот из оценки ECC применяется как есть.


def gradient_map(img_bgr, sigma=0.0):
    """Модуль градиента Шарра - карта структуры (рёбра), а не текстуры."""
    import cv2
    if img_bgr is None or img_bgr.size == 0:
        return None
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    if sigma > 0:
        mag = cv2.GaussianBlur(mag, (0, 0), sigma)
    return mag


def edge_mask(img_bgr, pct=EDGE_PCT, mask=None, sigma=0.0):
    """Сильные рёбра картинки: порог по перцентилю модуля Шарра."""
    mag = gradient_map(img_bgr, sigma)
    if mag is None:
        return None
    thr = float(np.percentile(mag, pct))
    e = (mag >= thr).astype(np.uint8)
    if mask is not None:
        e[~mask] = 0
    return e


def _fit_upscale(cw, ch, f, total):
    """Размер апскейла кропа с СОХРАНЕНИЕМ пропорций.

    Ширину и высоту нельзя считать по отдельности: округление каждой до
    своего кратного растягивает кроп (232x601 -> 640x1648 = +0.6 % по X), и
    это растяжение потом тянется в выравнивание (ECC был вынужден искать
    масштаб). Перебираем ширину (кратно 16 - сетка модели) и берём высоту
    из неё, тогда масштаб один на обе оси.
    """
    best = None
    base = max(16, int(round(cw * f / 16.0)) * 16)
    for tw in range(base - 48, base + 49, 16):
        if tw < 16:
            continue
        th = max(16, int(round(tw * ch / float(cw) / 16.0)) * 16)
        sx = tw / float(cw)
        sy = th / float(ch)
        key = (abs(sx / sy - 1.0), abs(tw * th - total))
        if best is None or key < best[0]:
            best = (key, tw, th)
    return best[1], best[2]


def seam_region(h, w, fig_box=None, touch=None, feather=24, pad=9):
    """ЗОНА ШВА: кроп минус bbox фигуры (с запасом pad) минус полосы
    растушёвки у тех краёв кропа, что лежат на краю кадра (там шва не видно).

    Ширина зоны задаётся той же геометрией, по которой кроп и вырезается
    (bbox + expand_x/expand_y + crop_margin), поэтому параметров ноль.
    """
    reg = np.ones((h, w), dtype=bool)
    if fig_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in fig_box]
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
        reg[y1:y2, x1:x2] = False
    if touch is not None:
        top, right, bottom, left = [bool(t) for t in touch]
        if top:    reg[:feather, :] = False
        if bottom: reg[max(0, h - feather):, :] = False
        if left:   reg[:, :feather] = False
        if right:  reg[:, max(0, w - feather):] = False
    return reg


def hit_rate(crop_bgr, patch_bgr, region=None, radius=HIT_RADIUS, pct=EDGE_PCT,
             sigma=METRIC_SIGMA):
    """Доля СИЛЬНЫХ рёбер кропа, нашедших партнёра в патче.

    Партнёром считается сильное ребро патча в пределах radius px: рёбра
    патча дилатируются на диск радиуса radius (зона допуска) и пересекаются
    с рёбрами кропа.
    """
    import cv2
    ec = edge_mask(crop_bgr, pct, None, sigma)
    ep = edge_mask(patch_bgr, pct, None, sigma)
    if ec is None or ep is None:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    ed = cv2.dilate(ep, k)
    if region is not None:
        ec = ec * region
        ed = ed * region
    total = int(ec.sum())
    if total <= 0:
        return None
    return float((ec & ed).sum()) / float(total)


def sift_init_matrix(crop_bgr, patch_bgr, ratio=SIFT_RATIO,
                    min_inliers=SIFT_MIN_INLIERS):
    """Начальная гипотеза для ECC: SIFT + RANSAC по локальным соответствиям.

    ЗАЧЕМ. ECC - глобальная оптимизация: цель это сумма произведений
    модулей градиента по маске, поэтому одно яркое пятно (неон, постер,
    бутылки) перетягивает оценку - кроп поворачивается вместе с пятном,
    а вся остальная площадь кадра на это забивает (в idle_floor_pair неон
    тянул поворот до -2.57 deg, сдвиг +23.6/+19.2).

    RANSAC устроен иначе: он ищет преобразование, которое поддерживает
    БОЛЬШИНСТВО точек кадра, и отбрасывает выбросы. Пятно без поддержки
    в патче (Qwen его не нарисовал) становится выбросом, а не опорой.

    Возвращает матрицу 2x3 (crop -> patch, как у ECC) или None, если
    соответствий/инлайнеров слишком мало.
    """
    import cv2
    if crop_bgr is None or patch_bgr is None:
        return None, 0
    if crop_bgr.shape != patch_bgr.shape:
        return None, 0
    global _SIFT
    try:
        if _SIFT is None:
            _SIFT = cv2.SIFT_create(nfeatures=4000)
    except Exception:
        return None, 0
    try:
        g1 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        k1, d1 = _SIFT.detectAndCompute(g1, None)
        k2, d2 = _SIFT.detectAndCompute(g2, None)
        if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
            return None, 0
        bf = cv2.BFMatcher()
        pairs = bf.knnMatch(d1, d2, k=2)
        good = [m for m, n in pairs if m.distance < ratio * n.distance]
        if len(good) < 6:
            return None, len(good)
        src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inl = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=5000, confidence=0.999)
        ninl = int(inl.sum()) if inl is not None else 0
        if M is None or ninl < min_inliers:
            return None, ninl
        return np.asarray(M, dtype=np.float32), ninl
    except Exception:
        return None, 0


def fit_ecc(crop_bgr, patch_bgr, mask=None, iters=ECC_ITERS,
            max_scale_dev=ECC_MAX_SCALE_DEV, init=None):
    """Оценка подобия (масштаб + сдвиг) по картам градиента, БЕЗ точек.

    init - начальная матрица 2x3 (например из SIFT+RANSAC). None - старт
    с единичной матрицы.
    """
    import cv2
    if crop_bgr is None or patch_bgr is None:
        return None, -1.0
    if crop_bgr.shape != patch_bgr.shape:
        return None, -1.0
    t = gradient_map(crop_bgr); i = gradient_map(patch_bgr)
    if t is None or i is None:
        return None, -1.0
    m8 = None
    if mask is not None:
        m8 = (mask.astype(np.uint8) * 255)
    M = (np.eye(2, 3, dtype=np.float32) if init is None
         else np.ascontiguousarray(np.asarray(init, dtype=np.float32)))
    try:
        cc, M = cv2.findTransformECC(
            t, i, M, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-8), m8, 5)
    except Exception:
        return None, -1.0
    a = np.asarray(M)[:2, :2]
    det = float(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
    sc = float(np.sqrt(abs(det))) if det != 0.0 else 1.0
    rot = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    # Допуска на поворот НЕТ: оценка ECC применяется всегда (пользователь:
    # кроп вклеиваем всегда, даже если оценка не очень удачная). Ограничен
    # только масштаб (проверка выше) - поворот в оценку попадает как есть.
    if abs(sc - 1.0) > max_scale_dev:
        return None, float(cc)
    return np.asarray(M, dtype=np.float32), float(cc)


def warp_affine(patch_bgr, crop_bgr, M, fill=True):
    """Применяет матрицу 2x3 в конвенции warp: out(p) = patch(M p)."""
    import cv2
    h, w = crop_bgr.shape[:2]
    A = np.asarray(M, dtype=np.float32)
    out = cv2.warpAffine(patch_bgr, A, (w, h),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    xs = np.arange(w) * A[0, 0] + A[0, 2]
    ys = np.arange(h) * A[1, 1] + A[1, 2]
    bad_x = (xs < 0) | (xs > w - 1)
    bad_y = (ys < 0) | (ys > h - 1)
    if fill:
        # Выпавшие за кадр пиксели заливаем пикселями исходного кропа.
        # Для ОЦЕНКИ выравнивания заливку выключают (fill=False): она
        # подставляет в патч пиксели СЦЕНЫ и завышает метрику (0.81 -> 0.84)
        # и сбивает оценку масштаба.
        if bad_x.any():
            out[:, bad_x] = crop_bgr[:, bad_x]
        if bad_y.any():
            out[bad_y, :] = crop_bgr[bad_y, :]
    return out


def _align_search(crop_bgr, patch_bgr, region, dx0, dy0, sc0):
    """Максимизация метрики по (сдвиг, масштаб): координатный спуск.

    Шаг делится пополам три раза - этого хватает, чтобы дойти от оценки ECC
    до точного выравнивания (оценка ECC расходилась с истиной на ~1.8 px).
    """
    h, w = crop_bgr.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

    def score(dx, dy, sc):
        T = np.array([[sc, 0.0, cx - sc * cx + dx],
                      [0.0, sc, cy - sc * cy + dy]], dtype=np.float32)
        warped = warp_affine(patch_bgr, crop_bgr, T, fill=False)
        m = hit_rate(crop_bgr, warped, region)
        return (warped, float(m)) if m is not None else (None, -1.0)

    best_w, best_m = score(dx0, dy0, sc0)
    params = [dx0, dy0, sc0]
    steps = [ALIGN_STEP, ALIGN_STEP, ALIGN_SCALE_STEP]
    for _ in range(3):
        for i in range(3):
            for sgn in (-1, 1):
                trial = list(params)
                trial[i] += sgn * steps[i]
                if trial[2] <= 0.0:
                    continue
                wimg, m = score(trial[0], trial[1], trial[2])
                if m > best_m:
                    best_m, best_w, params = m, wimg, trial
        steps = [s / 2.0 for s in steps]
    # Для ВКЛЕЙКИ отдаём warp с заливкой выпавших пикселей кропом (иначе по
    # краям патча будут чёрные полосы). Метрику считали без заливки - она
    # честнее (заливка подставляет пиксели сцены и завышает оценку).
    T = np.array([[params[2], 0.0, cx - params[2] * cx + params[0]],
                  [0.0, params[2], cy - params[2] * cy + params[1]]], dtype=np.float32)
    final = warp_affine(patch_bgr, crop_bgr, T, fill=True)
    return final, best_m, tuple(params)


def decide_patch(crop_bgr, patch_bgr, fig_box=None, touch=None, verbose=False):
    """Выравнивание патча по оценке ECC. МЕТРИКА ВЫКЛЮЧЕНА (29.12).

    Решение принимает только ECC: сдвиг + масштаб, патч вклеивается всегда.
    Метрика (hit_rate) больше не считается: она надувалась увеличением
    масштаба и рушила выравнивание (уход на 5 px и scale 1.7 %).

    Начальная гипотеза для ECC берётся из SIFT+RANSAC: глобальная
    оптимизация ECC цепляется за одно яркое пятно (неон), а RANSAC ищет
    преобразование, которое поддерживает большинство точек кадра.
    """
    info = {"ok": True, "applied": "as-is"}
    if crop_bgr is None or patch_bgr is None:
        info["reason"] = "нет кропа/патча"
        return patch_bgr, info
    h, w = crop_bgr.shape[:2]
    if crop_bgr.shape != patch_bgr.shape:
        info["reason"] = "разные размеры"
        return patch_bgr, info
    figm = expansion_ring(h, w, fig_box) if fig_box is not None else None
    # Начальная гипотеза: SIFT+RANSAC (большинство точек кадра, а не одно
    # яркое пятно). Если соответствий мало - ECC стартует с нуля, как раньше.
    Ms, ninl = sift_init_matrix(crop_bgr, patch_bgr)
    info["sift_inl"] = int(ninl)
    M, cc = fit_ecc(crop_bgr, patch_bgr, figm, init=Ms)
    # Страховка: SIFT-старт увёл ECC за пределы допуска по масштабу -
    # пробуем ещё раз с нуля (как раньше), чтобы не вклеивать как есть.
    if M is None and Ms is not None:
        M, cc = fit_ecc(crop_bgr, patch_bgr, figm)
        info["sift_fallback"] = True
    info["ecc_mask_px"] = int(figm.sum()) if figm is not None else int(h * w)
    info["cc"] = round(float(cc), 4) if cc is not None else None
    if M is None:
        info["reason"] = "ECC не сошёлся - вклеиваем как есть"
        return patch_bgr, info
    a = np.asarray(M)[:2, :2]
    det = float(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
    sc = float(np.sqrt(abs(det))) if det != 0.0 else 1.0
    info["sx"] = round(sc, 5)
    info["sy"] = round(sc, 5)
    info["rot"] = round(float(np.degrees(np.arctan2(a[1, 0], a[0, 0]))), 3)
    info["dx"] = round(float(M[0, 2]), 2)
    info["dy"] = round(float(M[1, 2]), 2)
    info["applied"] = "ecc"
    warped = warp_affine(patch_bgr, crop_bgr, M)
    return warped, info
