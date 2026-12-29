"""Text detector (ONNX Runtime), ResNet50 backbone.

Вход 'x', RGB + ImageNet-норма, resize длинной стороной до 1280 + белый паддинг до квадрата.
Полные боксы (мало клиппинга) → надёжно на плотном тексте: и русские документы (180+ строк),
и мелкий латинский текст (40+ строк).
"""

import sys
import numpy as np
from ._validation import tensor
import cv2
from typing import List
import pyclipper


VAL = 1280                                                  # длинная сторона (как на валидации)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Same FP32 expression as the original ImageNet normalization for all byte values.
_NORMALIZED = ((np.arange(256, dtype=np.float32)[:, None] / 255.0 - MEAN) / STD).T.copy()
# CANON нашего детектора (canon-metric.md — не менять без записи в вики)
BIN_T = 0.3          # бинаризация prob-карты
SCORE_T = 0.5        # средний prob внутри контура
MIN_SIZE = 3
UNCLIP = 2.0
MAX_CAND = 500


class DBNetDetectorONNX:
    """Text detector using ONNX Runtime (ResNet50 backbone, RGB+ImageNet)."""

    def __init__(self, num_threads: int = 4, gpu: bool = False, strict_gpu: bool = False):
        from ._runtime import configure_opencv
        configure_opencv(num_threads)
        from .model_files import ensure_weight
        from ._runtime import make_session, session_on_gpu
        self.session = make_session(ensure_weight("detector_dbnet_fp32.onnx"), num_threads, gpu, strict_gpu)
        self.input_name = self.session.get_inputs()[0].name  # 'x'
        print(f"Loaded DBNet detector ({'GPU/CUDA' if session_on_gpu(self.session) else 'CPU'}, "
              f"threads={max(1, int(num_threads))})", file=sys.stderr)

    def detect(self, image: np.ndarray) -> List[np.ndarray]:
        """Detect text regions. image — RGB (как отдаёт пайплайн; наш детектор училс на RGB)."""
        orig_h, orig_w = image.shape[:2]
        input_tensor, scale = self._preprocess(image)
        raw = self.session.run(None, {self.input_name: input_tensor})[0]
        prob_map = tensor("DBNet", raw, (1, *input_tensor.shape[2:]))[0]        # 'prob' → (H,W)
        return self._postprocess(prob_map, scale, orig_w, orig_h)

    def _preprocess(self, image: np.ndarray):
        """Resize длинной стороной до VAL, белый паддинг до квадрата, RGB+ImageNet (как resize_pad)."""
        h, w = image.shape[:2]
        s = VAL / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        resized = cv2.resize(image, (nw, nh))
        if resized.dtype != np.uint8 or resized.ndim != 3 or resized.shape[-1] != 3:
            # Preserve the original conversion/errors for low-level callers.
            canvas = np.full((VAL, VAL, 3), 255, np.uint8)
            canvas[:nh, :nw] = resized
            resized = canvas
            nh = nw = VAL
        # Write CHW directly. ORT otherwise materializes a contiguous copy
        # of the transposed HWC tensor on every call.
        tensor = np.empty((1, 3, VAL, VAL), dtype=np.float32)
        # Avoid the partially built tuple in cv2.split when another thread inspects the heap.
        for i in range(3):
            channel = cv2.extractChannel(resized, i)
            plane = tensor[0, i]
            cv2.LUT(channel, _NORMALIZED[i], dst=plane[:nh, :nw])
            plane[nh:, :] = _NORMALIZED[i, 255]
            plane[:nh, nw:] = _NORMALIZED[i, 255]
        return tensor, s

    def _postprocess(self, prob_map, scale, orig_w, orig_h):
        """Точный порт canon_decode (постпроц, которым детектор ВАЛИДИРОВАЛСЯ → canon-F1 0.9016):
        бинаризация → отсев area/score → Vatti-unclip СЫРОГО контура → axis-aligned boundingRect.
        """
        binary = (prob_map > BIN_T).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > MAX_CAND:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:MAX_CAND]

        quads = []
        for c in contours:
            if cv2.contourArea(c) < MIN_SIZE * MIN_SIZE:
                continue

            mk = np.zeros(prob_map.shape, dtype=np.uint8)
            cv2.drawContours(mk, [c], -1, 1, -1)
            if not mk.any() or float(prob_map[mk > 0].mean()) < SCORE_T:
                continue

            pts = c.reshape(-1, 2)
            if len(pts) < 3:
                continue
            area = cv2.contourArea(c)
            perim = cv2.arcLength(c, True)
            if perim < 1:
                continue

            pco = pyclipper.PyclipperOffset()
            pco.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            ex = pco.Execute(area * UNCLIP / perim)
            if not ex:
                continue

            x, y, w, h = cv2.boundingRect(np.array(ex[0]).astype(np.int32))
            # координаты 1280-канваса → оригинал; axis-aligned квадрат (как canon_decode)
            x0, y0 = max(0.0, x / scale), max(0.0, y / scale)
            x1, y1 = min(float(orig_w), (x + w) / scale), min(float(orig_h), (y + h) / scale)
            quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32))

        return quads

    # ------------------------------------------------------------------
    # ORIENTED-путь (DET_REWORK_01): та же детекция, но с сохранённой геометрией угла.
    # detect()/_postprocess выше НЕ меняются — прод-путь остаётся байт-в-байт.
    # ------------------------------------------------------------------
    def detect_regions(self, image: np.ndarray):
        """Как detect(), но возвращает List[TextRegion] с ориентированной геометрией (oriented_quad,
        polygon, ось), НЕ теряя угол. Пороги/веса/анклип идентичны detect(). Опционален (флаг пайплайна)."""
        orig_h, orig_w = image.shape[:2]
        input_tensor, scale = self._preprocess(image)
        raw = self.session.run(None, {self.input_name: input_tensor})[0]
        prob_map = tensor("DBNet", raw, (1, *input_tensor.shape[2:]))[0]
        return self._postprocess_regions(prob_map, scale, orig_w, orig_h)

    def _postprocess_regions(self, prob_map, scale, orig_w, orig_h):
        """Зеркало _postprocess (те же BIN_T/SCORE_T/UNCLIP), но вместо boundingRect сохраняет
        unclipped-полигон в координатах страницы → orientation_geom.build_region (oriented-quad, ось)."""
        from .orientation_geom import build_region
        binary = (prob_map > BIN_T).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > MAX_CAND:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:MAX_CAND]

        regions = []
        for c in contours:
            if cv2.contourArea(c) < MIN_SIZE * MIN_SIZE:
                continue
            mk = np.zeros(prob_map.shape, dtype=np.uint8)
            cv2.drawContours(mk, [c], -1, 1, -1)
            if not mk.any() or float(prob_map[mk > 0].mean()) < SCORE_T:
                continue
            pts = c.reshape(-1, 2)
            if len(pts) < 3:
                continue
            area = cv2.contourArea(c)
            perim = cv2.arcLength(c, True)
            if perim < 1:
                continue
            pco = pyclipper.PyclipperOffset()
            pco.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            ex = pco.Execute(area * UNCLIP / perim)
            if not ex:
                continue
            poly = np.array(ex[0], dtype=np.float32)               # unclipped-полигон, 1280-канвас
            poly[:, 0] = np.clip(poly[:, 0] / scale, 0.0, float(orig_w))   # → координаты страницы
            poly[:, 1] = np.clip(poly[:, 1] / scale, 0.0, float(orig_h))
            regions.append(build_region(poly))

        return regions
