"""Выравнивание патча Qwen по сцене: сдвиг + масштаб.

Отдельный модуль без torch: его можно тестировать локально на отладочных
кропах (custom_nodes/girl_refine_plain/dbg/<кадр>/src_g*.png + out_g*.png).

Задача: Qwen перерисовывает кроп не пиксель-в-пиксель - содержимое патча
"уезжает" относительно сцены на масштаб + сдвиг (на 1-3 %). На границе кропа
это видно как ступенька ("фон едет"), и она бросается в глаза при вклейке.

Как это считается:
  1. Карта рёбер (Шарр) -> опорные точки в 8 зонах кропа: 4 угла + 4
     середины сторон. Берутся самые "информативные" точки: углы с сильным
     градиентом, разнесённые по зоне.
  2. Соответствия crop -> patch по нормированной кросс-корреляции 11x11 в
     окне +-SEARCH px.
  3. Отбрасывание выбросов (фигура перерисована - её точки не соответствуют).
  4. ФИТ: минимизация МАКСИМАЛЬНОГО смещения точек (Чебышёвская регрессия
     через IRLS), а не среднеквадратичного: шов портит именно худшая точка,
     а не средняя.
  5. ПРОВЕРКА: warp принимается только если шов по краю кропа стал МЕНЬШЕ.
     Если Qwen перерисовал кроп целиком (фон не сохранён) - никакое
     преобразование не поможет, и мы не трогаем кадр.
  6. Преобразование применяется к патчу; освободившиеся полосы заливаются
     пикселями ИСХОДНОЙ сцены.

Модуль ничего не знает про ComfyUI - только numpy + cv2.
"""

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


# ============================================================================
# НОВАЯ СХЕМА (24.12): метрика -> выравнивание -> перегенерация кропа.
#
# Старая схема искала характерные точки (Ши-Томаси) и подгоняла трансформацию
# по ним. На периодичной текстуре (ковёр, плитка) матчер давал ложные
# соответствия, и чебышёвский фит объяснял их глобальной РАСТЯЖКОЙ кропа
# (на сломанном кадре sy=1.026 = 14 px разнобоя на краях).
#
# Теперь:
#   1) трансформацию оцениваем БЕЗ точек - ECC по картам градиента;
#   2) результат проверяем метрикой hit_rate - совпадением СИЛЬНЫХ РЁБЕР
#      кропа и патча в зоне шва (кроп минус bbox фигуры);
#   3) если метрика не проходит - кроп перерисовывается с новым seed.
# ============================================================================

EDGE_PCT = 97           # порог "сильных" рёбер (перцентиль модуля Шарра)
HIT_RADIUS = 2          # допуск поиска партнёра ребра, px
HIT_OK = 0.85           # порог: кроп вклеивается как есть. 0.86+ = съехало на пиксель (терпимо), <0.80 = брак
HIT_MIN_EDGES = 120     # меньше рёбер в зоне - метрика не считается
ECC_ITERS = 500         # итераций ECC
ECC_MAX_SCALE_DEV = 0.05   # допустимое отклонение масштаба (+-5 %)
ECC_MAX_ROT_DEG = 0.5       # допустимый поворот, градусов


def gradient_map(img_bgr):
    """Модуль градиента Шарра - карта структуры (рёбра), а не текстуры.

    ECC по карте градиентов устойчив к тому, что Qwen перерисовал текстуру и
    яркость: совпадать должна СТРУКТУРА, а не краска.
    """
    import cv2
    if img_bgr is None or img_bgr.size == 0:
        return None
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy)


def edge_mask(img_bgr, pct=EDGE_PCT, mask=None):
    """Сильные рёбра картинки: порог по перцентилю модуля Шарра.

    mask=True - пиксели, которые МОЖНО считать (True = фон, False = фигура).
    """
    mag = gradient_map(img_bgr)
    if mag is None:
        return None
    thr = float(np.percentile(mag, pct))
    e = (mag >= thr).astype(np.uint8)
    if mask is not None:
        e[~mask] = 0
    return e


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


def hit_rate(crop_bgr, patch_bgr, region=None, radius=HIT_RADIUS, pct=EDGE_PCT):
    """Доля СИЛЬНЫХ рёбер кропа, нашедших партнёра в патче.

    Партнёром считается сильное ребро патча в пределах radius px: рёбра
    патча дилатируются на диск радиуса radius (зона допуска) и пересекаются
    с рёбрами кропа.
    """
    import cv2
    ec = edge_mask(crop_bgr, pct, None)
    ep = edge_mask(patch_bgr, pct, None)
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


def fit_ecc(crop_bgr, patch_bgr, mask=None, iters=ECC_ITERS,
            max_scale_dev=ECC_MAX_SCALE_DEV, max_rot=ECC_MAX_ROT_DEG):
    """Оценка подобия (масштаб + сдвиг) по картам градиента, БЕЗ точек.

    cv2.findTransformECC максимизирует нормированную корреляцию карт
    градиента. Возвращает матрицу 2x3 в конвенции align.warp:
    out(p) = patch(M p), то есть её можно скормить warp_affine напрямую.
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
    M = np.eye(2, 3, dtype=np.float32)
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
    if abs(sc - 1.0) > max_scale_dev or abs(rot) > max_rot:
        return None, float(cc)
    return np.asarray(M, dtype=np.float32), float(cc)


def warp_affine(patch_bgr, crop_bgr, M):
    """Применяет матрицу 2x3 в конвенции align.warp: out(p) = patch(M p).

    Пустоты (за краем патча) заливаются пикселями оригинала - как в warp().
    """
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
    if bad_x.any():
        out[:, bad_x] = crop_bgr[:, bad_x]
    if bad_y.any():
        out[bad_y, :] = crop_bgr[bad_y, :]
    return out


def decide_patch(crop_bgr, patch_bgr, fig_box=None, touch=None, verbose=False):
    """Решает, вклеивать патч как есть или с выравниванием.

    Возвращает (patch_to_paste, info). info["ok"] - можно вклеивать (метрика
    прошла); если False - ноде надо перерисовать кроп с новым seed.
    """
    info = {"ok": True, "applied": "as-is"}
    if crop_bgr is None or patch_bgr is None:
        info["reason"] = "нет кропа/патча"
        return patch_bgr, info
    h, w = crop_bgr.shape[:2]
    if crop_bgr.shape != patch_bgr.shape:
        info["reason"] = "разные размеры"
        return patch_bgr, info
    figm = figure_mask(h, w, fig_box) if fig_box is not None else None
    region = seam_region(h, w, fig_box, touch)
    ec = edge_mask(crop_bgr, EDGE_PCT, figm)
    n_edges = int((ec * region).sum()) if ec is not None else 0
    info["edges"] = n_edges
    if n_edges < HIT_MIN_EDGES:
        info["reason"] = "мало рёбер в зоне шва - метрика не считается"
        info["metric"] = None
        return patch_bgr, info
    m_raw = hit_rate(crop_bgr, patch_bgr, region)
    info["metric_raw"] = round(float(m_raw), 4)
    if m_raw >= HIT_OK:
        info["ok"] = True
        info["metric"] = round(float(m_raw), 4)
        info["applied"] = "as-is"
        return patch_bgr, info
    # метрика не прошла - подбираем трансформацию (ECC по градиентам)
    M, cc = fit_ecc(crop_bgr, patch_bgr, figm)
    info["cc"] = round(float(cc), 4) if cc is not None else None
    best_patch = patch_bgr
    best_metric = float(m_raw)
    if M is not None:
        warped = warp_affine(patch_bgr, crop_bgr, M)
        m_new = hit_rate(crop_bgr, warped, region)
        a = np.asarray(M)[:2, :2]
        det = float(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
        info["sx"] = round(float(np.sqrt(abs(det))), 5) if det != 0.0 else 1.0
        info["sy"] = info["sx"]
        info["dx"] = round(float(M[0, 2]), 2)
        info["dy"] = round(float(M[1, 2]), 2)
        if m_new is not None:
            info["metric_aligned"] = round(float(m_new), 4)
            if m_new > best_metric:
                best_metric = float(m_new)
                best_patch = warped
                info["applied"] = "ecc"
        if best_metric >= HIT_OK and best_metric >= m_raw + 0.02:
            info["ok"] = True
            info["metric"] = round(best_metric, 4)
            return best_patch, info
    else:
        info["reason"] = "ECC не сошёлся"
    info["ok"] = False
    info["metric"] = round(best_metric, 4)
    info["need_redraw"] = True
    return best_patch, info

