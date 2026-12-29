"""Разрешение ориентации/layout региона кандидатами + скоринг рекогнайзером (DET_REWORK_01, Фаза 2).

Геометрия (orientation_geom) снимает наклон и ±90 (длинная ось → горизонталь), но НЕ решает
направление чтения (0 vs 180) и НЕ отличает rotated_line от vertical_stack. Здесь строятся
кандидаты и выбираются РЕКОГНАЙЗЕРОМ (не GT), по его реальной CTC-уверенности:

  LINE_0   = oriented_crop (длинная ось горизонтальна)          — обычная/наклонённая/±90 строка
  LINE_180 = LINE_0, повёрнутый на 180                          — снятие 0/180
  STACK    = unstack_vertical_text(осевой кроп)                 — upright-глифы сверху-вниз

fast-path: уверенная почти-прямая горизонталь → один прогон (локальный deskew), без кандидатов.
ambiguous-path: вертикальная ось / near-square / низкая conf → строим и сравниваем кандидаты.

Рекогнайзер НЕ обучается и его веса не трогаются — он только scorer. Ориентационная CNN в этой
итерации НЕ обучается (см. §17): накапливаем hard-set для возможного будущего классификатора.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np
from ._validation import recognized
import cv2

from .orientation_geom import TextRegion, oriented_crop, unstack_vertical_text


@dataclass
class ResolveConfig:
    fast_conf: float = 0.80        # geometry_confidence выше → доверяем горизонтали (fast-path)
    fast_angle: float = 8.0        # |local_angle| ниже → почти-прямая строка
    fast_accept_conf: float = 0.55  # recognizer conf на LINE_0 выше → fast-path принят без кандидатов
    min_crop_px: int = 4
    try_stack_max_aspect: float = 2.5  # STACK пробуем только если регион не сильно вытянут по ширине
    fast_path: bool = True             # 1-прогон для уверенной горизонтали (прод: страница уже upright
                                       # после page-orientation). Бенч ориентации гоняем с False.
    # --- анти-регресс на обычных страницах (v2) ---
    axial_angle: float = 3.0    # |угол| ниже → осевой bbox-кроп (БЕЗ warp) = байт-в-байт как старый путь
    square_aspect: float = 1.5  # aspect ниже → near-square, ориентация неоднозначна (разрешаем арбитраж)
    flip_margin: float = 0.12   # альтернатива (180/STACK) должна БИТЬ LINE_0 на эту маржу, иначе 0°
    lowconf_probe: float = 0.35  # на ГОРИЗОНТАЛИ 180 пробуем только если conf(LINE_0) ниже (вдруг вверх ногами)


@dataclass
class ResolveResult:
    text: str
    confidence: float
    candidate: str                 # LINE_0 | LINE_180 | STACK | fast/LINE_0
    orientation_deg: Optional[int]  # 0/90/180/270 относительно страницы (None для чистого stack-layout)
    layout_type: str
    scores: Dict[str, float]       # все посчитанные кандидаты (для отчёта/hard-set)


def _score_crop(recognizer, crop: np.ndarray) -> Tuple[str, float]:
    """Прогнать кроп через рекогнайзер как full-frame quad → (text, CTC-conf). Пустой/крошечный → 0."""
    if crop is None or crop.ndim < 2 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return "", 0.0
    h, w = crop.shape[:2]
    quad = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    text, conf = recognized(recognizer.recognize(crop, [quad]), 1)[0]
    return text, float(conf)


def _cand_score(text: str, conf: float) -> float:
    """Основной скор = CTC-conf рекогнайзера. Штрафуем только пустой/односимвольный кандидат
    (анти-мусор на бланках). ⚠️ ЦИФРЫ — полноценный контент (серия/номер паспорта, ИНН, суммы),
    их НЕ штрафуем: раньше penalty был по isalpha() → чисто-цифровой вертикальный номер душился
    ×0.1 и проигрывал → терялся. Теперь считаем alnum (буквы+цифры)."""
    n_alnum = sum(ch.isalnum() for ch in text)
    if n_alnum < 2:
        return conf * 0.1
    return conf


def _digit_dominant(text: str) -> bool:
    """Цифро-доминантный ран (как в code_lock): ≥2 цифр и ≥50% цифр среди alnum.
    Перевёрнутые цифры читаются с высокой conf (мусор), поэтому lowconf-гейт пробы 180° их не ловит —
    для таких строк пробуем 180° всегда (сам флип по-прежнему только если бьёт LINE_0 на flip_margin)."""
    al = [ch for ch in text if ch.isalnum()]
    nd = sum(ch.isdigit() for ch in al)
    return nd >= 2 and nd >= 0.5 * max(len(al), 1)


def _orientation_from(region: TextRegion, cand: str) -> Tuple[int, str]:
    """orientation_deg (0/90/180/270) и layout_type по выбранному LINE-кандидату и углу оси."""
    ang = abs(region.local_angle_deg or 0.0)
    axis_vertical = ang >= 45.0
    if axis_vertical:
        # длинная ось вертикальна → строка повёрнута; калибровано на controlled-rotations
        # (warp длинной-оси-в-горизонталь + выбор 0/180): LINE_180→90° CW, LINE_0→270° CW
        return (90 if cand == "LINE_180" else 270), "rotated_line"
    else:
        return (180 if cand == "LINE_180" else 0), "horizontal"


def _axial_crop(image: np.ndarray, region: TextRegion) -> np.ndarray:
    """Осевой bbox-кроп в ориентации страницы — идентично старому пути detect() (без warp)."""
    x0, y0, x1, y1 = [int(round(v)) for v in region.bbox_xyxy]
    return image[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]


def resolve_region(image: np.ndarray, region: TextRegion, recognizer,
                   cfg: ResolveConfig = ResolveConfig()) -> ResolveResult:
    """Only degenerate geometry can fall back. Model failures propagate."""
    return _resolve_region_impl(image, region, recognizer, cfg)


def _resolve_region_impl(image, region, recognizer, cfg):
    """Drive the same decision tree for a single region."""
    steps = _candidates(image, region, cfg)
    return _finish(steps, next(steps), recognizer)


def _finish(steps, crop, recognizer):
    while True:
        result = _score_crop(recognizer, crop)
        try:
            crop = steps.send(result)
        except StopIteration as done:
            return done.value


def resolve_regions(image, regions, recognizer, cfg=ResolveConfig()):
    """Advance only candidates requested by the original arbitration rules.

    Each generator retains its region's geometry and scores. A completed
    line leaves the next round. The input index determines output order.
    """
    results = [None] * len(regions)
    # Limit live warps and logits even on pathological pages.
    limit = 128
    for start in range(0, len(regions), limit):
        pending = [(i, _candidates(image, regions[i], cfg), None)
                   for i in range(start, min(start + limit, len(regions)))]
        primary = True
        while pending:
            active = []
            for i, steps, score in pending:
                try:
                    crop = steps.send(score)
                except StopIteration as done:
                    results[i] = done.value
                else:
                    active.append((i, steps, crop))

            # Do not defer a singleton's flip: it has the same shape as
            # its primary crop, which avoids switching CUDA shapes twice.
            if primary:
                primary = False
                widths = [recognizer.input_width(c) if c is not None and c.size else None
                          for _, _, c in active]
                counts = Counter(widths)
                grouped = []
                for (i, steps, crop), width in zip(active, widths):
                    if width is not None and counts[width] > 1:
                        grouped.append((i, steps, crop))
                        continue
                    results[i] = _finish(steps, crop, recognizer)
                active = grouped
            if not active:
                break
            scores = recognizer.score_crops([crop for _, _, crop in active])
            recognized(scores, len(active))
            pending = [(i, steps, score) for (i, steps, _), score in zip(active, scores)]
    return results


def _candidates(image: np.ndarray, region: TextRegion, cfg: ResolveConfig):
    # Scoring happens in the driver, outside this geometry-only handler.
    try:
        return (yield from _geometry_candidates(image, region, cfg))
    except cv2.error as exc:
        if exc.code not in (cv2.Error.StsBadArg, cv2.Error.StsBadSize, cv2.Error.StsAssert):
            raise
    except (ValueError, OverflowError, np.linalg.LinAlgError):
        pass
    try:
        crop = _axial_crop(image, region)
    except (ValueError, OverflowError):
        crop = None
    text, conf = yield crop
    region.layout_type = "horizontal"
    region.orientation_deg = 0
    region.orientation_confidence = round(float(conf), 3)
    return ResolveResult(text, conf, "LINE_0", 0, "horizontal",
                         {"LINE_0": round(_cand_score(text, conf), 4)})


def _geometry_candidates(image, region, cfg):
    """Yield one crop at a time. Each score determines the next candidate.

    Both drivers use the same rules for probing a flip or stack and for
    selecting the winner. The generator returns the final ResolveResult.
    """
    scores: Dict[str, float] = {}
    ang = abs(region.local_angle_deg or 0.0)
    aspect = region.aspect_ratio or 1.0
    axis_vertical = ang >= 45.0
    near_square = aspect < cfg.square_aspect

    # ---- ГОРИЗОНТАЛЬ (не вертикаль, не near-square): только 0°, БЕЗ 180-арбитража ----
    if not axis_vertical and not near_square:
        crop = _axial_crop(image, region) if ang < cfg.axial_angle else oriented_crop(image, region)
        text, conf = yield crop
        scores["LINE_0"] = round(_cand_score(text, conf), 4)
        # пробуем 180: при низкой conf (вдруг вверх ногами) ИЛИ для цифро-доминантных строк
        # (перевёрнутые цифры читаются уверенным мусором → lowconf-гейт их пропускал). Флип — только с маржой.
        if conf < cfg.lowconf_probe or _digit_dominant(text):
            t180, c180 = yield cv2.rotate(crop, cv2.ROTATE_180)
            scores["LINE_180"] = round(_cand_score(t180, c180), 4)
            if scores["LINE_180"] >= scores["LINE_0"] + cfg.flip_margin:
                region.layout_type = "horizontal"; region.orientation_deg = 180
                region.orientation_confidence = round(c180, 3)
                return ResolveResult(t180, c180, "LINE_180", 180, "horizontal", scores)
        region.layout_type = "horizontal"; region.orientation_deg = 0
        region.orientation_confidence = round(conf, 3)
        return ResolveResult(text, conf, "LINE_0", 0, "horizontal", scores)

    # ---- ВЕРТИКАЛЬ / NEAR-SQUARE: кандидаты 0/180/STACK, выбор с маржой к 0° ----
    line0 = oriented_crop(image, region)
    t0, c0 = yield line0
    line180 = cv2.rotate(line0, cv2.ROTATE_180)
    t180, c180 = yield line180
    cand_text = {"LINE_0": t0, "LINE_180": t180}
    cand_conf = {"LINE_0": c0, "LINE_180": c180}
    scores["LINE_0"] = round(_cand_score(t0, c0), 4)
    scores["LINE_180"] = round(_cand_score(t180, c180), 4)

    if aspect <= cfg.try_stack_max_aspect:
        us = unstack_vertical_text(_axial_crop(image, region))
        if us.ok:
            ts, cs = yield us.image
            cand_text["STACK"] = ts; cand_conf["STACK"] = cs
            scores["STACK"] = round(_cand_score(ts, cs), 4)

    # 0° по умолчанию; альтернативу берём, только если она бьёт LINE_0 на маржу
    best = "LINE_0"
    for k, sc in scores.items():
        if k != "LINE_0" and sc >= scores["LINE_0"] + cfg.flip_margin and sc > scores[best]:
            best = k
    text = cand_text[best]; conf = cand_conf[best]
    if best == "STACK":
        region.layout_type = "vertical_stack"; region.orientation_deg = None
        region.orientation_confidence = round(conf, 3)
        return ResolveResult(text, conf, "STACK", None, "vertical_stack", scores)
    odeg, layout = _orientation_from(region, best)
    region.layout_type = layout; region.orientation_deg = odeg
    region.orientation_confidence = round(conf, 3)
    return ResolveResult(text, conf, best, odeg, layout, scores)
