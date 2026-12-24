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
    best = None
    best_score = 0.0
    for d in dets:
        # координаты кропа -> координаты кадра
        db = (d[0] + cx1, d[1] + cy1, d[2] + cx1, d[3] + cy1, d[4])
        if _box_contains(db, anchor, pad=0.25) and db[4] > best_score:
            best, best_score = db, db[4]
    if best is None and dets:
        # 3D-точка девушки выпала из бокса детекции: проход сцены (Qwen)
        # перекомпоновывает кадр, и фигура стоит не там, где её ставил 3D.
        # Тогда берём ближайшую по центру детекцию, а не устаревший 3D-бокс:
        # по 3D-боксу кроп строится со смещением, девушка в нём обрезана
        # краем и после refine остаётся двойной силуэт (idle_stage_back_two).
        bw = box3d[2] - box3d[0]
        bh = box3d[3] - box3d[1]
        limit = 0.5 * max(bw, bh) + 60.0
        best_d = 1e9
        for d in dets:
            db = (d[0] + cx1, d[1] + cy1, d[2] + cx1, d[3] + cy1, d[4])
            cx, cy = _box_center(db)
            dist = math.hypot(cx - anchor[0], cy - anchor[1])
            if dist < best_d and dist <= limit:
                best, best_d = db, dist
        if best is not None:
            best_score = best[4]
    return best, best_score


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
        rec = {"tag": tag, "girl": gi + 1}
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
                    "default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Запас вокруг фигуры (доля от её размера) - чтобы "
                               "не обрезать руки и ноги."}),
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
                verbose=False, tag="", negative=""):
        try:
            return cls._run(model, clip, vae, image, prompt, seed, steps, cfg,
                            refine_megapixels, crop_margin, feather, detector_path,
                            girls_json, detector_conf, expand_x, expand_y_bottom,
                            expand_y_top, align_shift, sampler_name, scheduler,
                            verbose, tag, negative)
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
             verbose=False, tag="", negative=""):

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
                det_box, det_score = _detect_person(bgr, box3d, anchor, w, h,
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

            x1, y1, x2, y2 = _clip_box(box, w, h, margin=crop_margin)
            cw = int(round(x2 - x1))
            ch = int(round(y2 - y1))
            if cw < 16 or ch < 16:
                continue

            # Грани кропа, лежащие на границе кадра: растушёвки там нет.
            touch = (int(y1) <= 0, int(x1) + cw >= w,
                     int(y1) + ch >= h, int(x1) <= 0)

            # Кроп -> апскейл -> VAE -> кодирование.
            # ФАЗА 1: кодируем ВСЕХ девушек, чтобы текстовый энкодер
            # загрузился в VRAM один раз, а не по разу на девушку.
            crop = scene[:, int(y1):int(y1) + ch, int(x1):int(x1) + cw, :]
            _save_debug("src_g%d" % (gi + 1), crop, tag)
            total = int(refine_megapixels * 1024 * 1024)
            f = math.sqrt(total / float(cw * ch))
            tw = max(8, int(round(cw * f / 8.0)) * 8)
            th = max(8, int(round(ch * f / 8.0)) * 8)
            big = comfy.utils.common_upscale(crop.movedim(-1, 1), tw, th, "area",
                                           "disabled")
            big = big.movedim(1, -1)

            cond_out = TextEncodeQwenImageEditPlus.execute(
                clip, girl_prompt(girl, prompt), vae, big, None, None)
            conditioning = _unwrap(cond_out)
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

            latent = vae.encode(big[:, :, :, :3])
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + gi)
            prepared.append({
                "gi": gi, "source": source, "cond": conditioning,
                "neg": neg_cond,
                "latent": latent, "noise": noise, "box": (x1, y1, cw, ch),
                "touch": touch, "fig_box": fig_box, "crop": crop,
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
                conditioning, task.get("neg") or conditioning, latent_image=latent,
                denoise=1.0, disable_noise=False, seed=seed + gi,
                callback=None, disable_pbar=True,
            )
            patch = vae.decode(samples)
            _save_debug("out_g%d" % (gi + 1), patch, tag)

            # Патч обратно в размер кропа и вклейка с растушёвкой
            patch = comfy.utils.common_upscale(patch.movedim(-1, 1), cw, ch,
                                              "area", "disabled")
            patch = patch.movedim(1, -1)

            # Компенсация сдвига фона: Qwen при перерисовке кропа слегка
            # сдвигает фон, и на границе кропа получается ступенька ("фон едет").
            # Ищем сдвиг+масштаб по КРАЯМ кропа (align.py), сдвигаем патч,
            # освободившуюся полосу заливаем оригиналом (сценой).
            if not align_shift:
                _align_log(tag, gi, {"applied": False, "reason": "align_shift=off"})
            if align_shift:
                crop_np = _np_bgr(task["crop"])
                patch_np = _np_bgr(patch)
                fb = None
                if task.get("fig_box") is not None:
                    bx1, by1, bx2, by2 = task["fig_box"]
                    fb = (bx1 - x1, by1 - y1, bx2 - x1, by2 - y1)
                if patch_np.shape != crop_np.shape:
                    if verbose:
                        print("[GirlRefine] патч %s != кроп %s - сдвиг не ищем"
                              % (patch_np.shape, crop_np.shape), flush=True)
                    _align_log(tag, gi, {"applied": False, "reason": "разные размеры",
                                         "patch": list(patch_np.shape),
                                         "crop": list(crop_np.shape),
                                         "patch_tensor": list(patch.shape),
                                         "crop_tensor": list(task["crop"].shape)})
                    patch_np = None
                aligned = None
                if patch_np is not None:
                    aligned, ainfo = align(crop_np, patch_np, fb, verbose)
                    ainfo["align_shift"] = True
                    ainfo["crop"] = [int(cw), int(ch)]
                    ainfo["fig_box"] = None if fb is None else [int(v) for v in fb]
                    _align_log(tag, gi, ainfo)
                    if verbose:
                        print("[GirlRefine] девушка %d: выравнивание %s"
                              % (gi + 1, ainfo), flush=True)
                if aligned is not None:
                    patch_np = aligned
                    patch = torch.from_numpy(
                        patch_np[:, :, ::-1].astype(np.float32) / 255.0
                    ).unsqueeze(0).to(device=patch.device, dtype=patch.dtype)

            m = _feather_mask(cw, ch, feather, out.device, out.dtype,
                              touch=task["touch"])[None, :, :, None]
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


def girl_prompt(girl, base):
    """Промпт для конкретной девушки: базовый + "работа с залом" + занятие + жест.

    ЖЕСТ - только для стоящей девушки (anim == "idle"): жест это движение
    стоящей фигуры. У танцующей (съёмка 21 кадра) жеста в 3D-кадре нет, и фраза
    жеста дорисовывала кисть, которой в кадре нет (третья рука в bar_close).
    В живой съёмке (кнопка в игре) девушка стоит в IDLE и жест ей задан.
    """
    # Живая съёмка (кнопка в игре) сама собирает текст для девушки и кладёт его
    # в манифест (prompt_extra) - тогда промптом управляет игра, и ноду менять
    # больше не нужно. Ниже - запасной путь для обычных манифестов.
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
