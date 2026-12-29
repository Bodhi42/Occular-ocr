"""Text recognizer (ONNX Runtime).

Компактный распознаватель строк: вход H48, норма [-1,1], BGR (cv2), выход [B,T,186], CTC blank=0.
Имя класса оставлено для совместимости с реестром.
"""

import sys
from ._lazy import lazy_attr
import numpy as np
from ._validation import aligned, recognized, tensor
import cv2
from typing import List, Tuple
from pathlib import Path
from itertools import groupby


INPUT_HEIGHT = 48       # высота входа
MAX_WIDTH = 640         # var-width cap

# Архитектуры распознавателя: имя -> файлы весов для русской (ru/en) и кир-12 моделей.
#   svtr_lcnet — лёгкая (LCNet-стем + 6 глобальных блоков), ~4x быстрее, качество 99.6% от svtr_t;
#   svtr_t     — крупная, исходная.
RECOGNIZER_ARCHS = {
    "svtr_lcnet": {"ru":  ("recognizer_svtr_lcnet_fp32.onnx", "recognizer_charset.txt"),
                   "cyr": ("recognizer_svtr_lcnet_cyr12_fp32.onnx", "recognizer_charset_cyr12.txt")},
    "svtr_t":     {"ru":  ("recognizer_svtr_fp32.onnx", "recognizer_charset.txt"),
                   "cyr": ("recognizer_svtr_cyr12_fp32.onnx", "recognizer_charset_cyr12.txt")},
    "svtr_lcnet_wsp": {"ru": ("recognizer_svtr_lcnet_wsp_fp32.onnx", "recognizer_charset.txt")},
}
DEFAULT_ARCH = "svtr_lcnet"
WSP_ARCH = "svtr_lcnet_wsp"


def _validate_wsp_options(arch, gpu=False, languages=None, family="ru",
                          onnx_file=None, charset_file=None):
    """Validate only the new experimental option, before any model is loaded."""
    if arch != WSP_ARCH:
        return None
    if gpu:
        raise ValueError("svtr_lcnet_wsp is experimental and CPU-only: CUDA numerical "
                         "equivalence has not passed validation. Use gpu=False (omit --gpu).")
    if family != "ru":
        raise ValueError("svtr_lcnet_wsp supports only the original RU/EN recognizer, "
                         "not Cyrillic-12 or multilingual models.")
    codes = None
    if languages:
        values = [languages] if isinstance(languages, str) else languages
        codes = [str(value).strip().lower() for value in values]
        if any(value not in {"ru", "en"} for value in codes):
            raise ValueError("svtr_lcnet_wsp supports only languages=['ru', 'en'] "
                             "(or None); multilingual languages and 'auto' are unsupported.")
    if onnx_file and onnx_file != RECOGNIZER_ARCHS[WSP_ARCH]["ru"][0]:
        raise ValueError("svtr_lcnet_wsp requires its exact pinned research checkpoint; "
                         "onnx_file cannot select another model.")
    if charset_file and charset_file != "recognizer_charset.txt":
        raise ValueError("svtr_lcnet_wsp requires the original RU/EN recognizer_charset.txt.")
    return codes


def arch_files(arch: str, family: str = "ru"):
    """(onnx_file, charset_file) для архитектуры и семейства ('ru' | 'cyr')."""
    if arch not in RECOGNIZER_ARCHS:
        raise ValueError(f"unknown recognizer architecture {arch!r}; "
                         f"available: {', '.join(RECOGNIZER_ARCHS)}")
    if arch == WSP_ARCH and family != "ru":
        _validate_wsp_options(arch, family=family)
    return RECOGNIZER_ARCHS[arch][family]


class CRNNRecognizerONNX:
    """Text recognizer via ONNX Runtime (var-width, blank=0)."""

    def __init__(self, languages: List[str] = None, num_threads: int = 4, gpu: bool = False,
                 lm: bool = True, onnx_file: str = None, charset_file: str = None,
                 arch: str = DEFAULT_ARCH, family: str = "ru", strict_gpu: bool = False,
                 decoder: str = "auto"):
        from ._decoder_backend import validate_decoder
        self.decoder_mode = validate_decoder(decoder, lm)
        # Файлы берутся из архитектуры; onnx_file/charset_file — явное переопределение.
        _validate_wsp_options(arch, gpu, languages, family, onnx_file, charset_file)
        self.arch = arch
        self.family = family                    # 'ru' (ru/en) или 'cyr' (12 кир-языков)
        _onnx, _charset = arch_files(arch, family)
        onnx_file = onnx_file or _onnx
        charset_file = charset_file or _charset
        self.languages = languages or ['ru', 'en']
        self.lm = bool(lm)          # beam-CTC + языковая модель (по умолчанию ВКЛ)
        self._onnx_file = onnx_file  # вариант модели: русская (дефолт) или кириллическая-12
        self._lm_decoder = None
        from .model_files import ensure_weight
        charset_path = Path(ensure_weight(charset_file))
        if arch == WSP_ARCH:
            import hashlib
            from .model_files import WSP_CHARSET_SHA256
            if hashlib.sha256(charset_path.read_bytes()).hexdigest() != WSP_CHARSET_SHA256:
                raise RuntimeError("svtr_lcnet_wsp requires the exact original RU/EN charset; "
                                   "recognizer_charset.txt SHA-256 mismatch.")
        # Charset: индекс 0 = CTC blank; символ для класса k = vocab[k-1] (как rec_data.Charset)
        self.vocab = charset_path.read_text(encoding='utf-8').split('\n')
        from ._runtime import configure_opencv, shared_session, session_on_gpu
        configure_opencv(num_threads)
        self.session = shared_session(ensure_weight(self._onnx_file), num_threads, gpu, strict_gpu)
        if arch == WSP_ARCH:
            classes = self.session.get_outputs()[0].shape[-1]
            if isinstance(classes, int) and classes != len(self.vocab) + 1:
                raise RuntimeError("svtr_lcnet_wsp output classes do not match its CTC charset.")
        self.input_name = self.session.get_inputs()[0].name  # 'x'
        print(f"Loaded SVTR recognizer (vocab={len(self.vocab)} chars, "
              f"{'GPU/CUDA' if session_on_gpu(self.session) else 'CPU'}, threads={max(1, int(num_threads))})",
              file=sys.stderr)

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        """batch [B,3,48,W] fp32 -> логиты [B,T,C] (ONNX Runtime, CPU или CUDA)."""
        outputs = self.session.run(None, {self.input_name: batch})
        aligned("SVTR logits", outputs, 1)
        return tensor("logits", outputs[0], (len(batch), None, len(self.vocab) + 1))

    def _ensure_lm(self):
        """Лениво построить beam+LM-декодер при первом реальном распознавании.
        LM (~268 МБ + униграммы) НЕ грузится, если распознавание так и не понадобилось
        (например, чисто-векторный PDF). Потокобезопасно."""
        if self._lm_decoder is not None:
            return self._lm_decoder
        from .decoder_lm import LMDecoder
        return lazy_attr(self, "_lm_decoder", lambda: LMDecoder(self.vocab, decoder=self.decoder_mode))

    def _decode(self, logits_1tc: np.ndarray) -> Tuple[str, float]:
        """beam+LM если включён, иначе greedy. LM строится лениво при первом вызове."""
        if self.lm:
            return self._ensure_lm().decode(logits_1tc)
        return self._ctc_decode(logits_1tc)

    def logits_per_line(self, image: np.ndarray, quads: List[np.ndarray]) -> List[np.ndarray]:
        """Логиты по каждой строке (batch-инференс с бакетингом по ширине), выровнено к quads.
        per_line[i] = [1,T,C] или None для пустого/нулевого кропа. Декод оставлен вызывающему —
        так мультиязычный роутер может декодить каждую строку своей языковой моделью."""
        per_line = [None] * len(quads)
        preprocessed, valid_indices = [], []
        for i, quad in enumerate(quads):
            crop = self._crop_quad(image, quad)
            if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
                continue
            preprocessed.append(self._preprocess_single(crop))
            valid_indices.append(i)
        if not preprocessed:
            return per_line
        # Сортируем по ширине → минимум паддинга в бакете
        width_order = sorted(range(len(preprocessed)), key=lambda i: preprocessed[i].shape[2])
        BUCKET_SIZE = 8
        for start in range(0, len(width_order), BUCKET_SIZE):
            bucket = width_order[start:start + BUCKET_SIZE]
            batch = self._create_batch([preprocessed[i] for i in bucket])
            logits = self._infer(batch)
            for bi, prep_idx in enumerate(bucket):
                per_line[valid_indices[prep_idx]] = logits[bi:bi + 1]
        return per_line

    def recognize(self, image: np.ndarray, quads: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Recognize text in given regions (batch inference with width bucketing)."""
        if not quads:
            return []
        per_line = self.logits_per_line(image, quads)
        aligned("line logits", per_line, len(quads))
        valid = [i for i, lg in enumerate(per_line) if lg is not None]
        results = [("", 0.0)] * len(quads)
        if not valid:
            return results
        # Инференс всех строк уже сделан; декод всей страницы одним вызовом. Нативный декодер
        # считает строки параллельно (GIL отпущен); на чистом Python это тот же цикл.
        if self.lm:
            decoded = self._ensure_lm().decode_many([per_line[i] for i in valid])
        else:
            decoded = [self._ctc_decode(per_line[i]) for i in valid]
        recognized(decoded, len(valid))
        for i, dec in zip(valid, decoded):
            results[i] = dec
        return results

    @staticmethod
    def input_width(crop):
        h, w = crop.shape[:2]
        return min(MAX_WIDTH, max(8, int(round(w * INPUT_HEIGHT / h))))

    def score_crops(self, crops):
        """Group identical widths only. No new pixels or CTC frames."""
        groups = {}
        result = [("", 0.0)] * len(crops)
        for i, crop in enumerate(crops):
            if crop is None or crop.ndim < 2 or min(crop.shape[:2]) < 4:
                continue
            x = self._preprocess_single(crop)
            groups.setdefault(x.shape[-1], []).append((i, x))
        indices, logits = [], []
        for width in sorted(groups):
            group = groups[width]
            for start in range(0, len(group), 16):
                batch = group[start:start + 16]
                y = self._infer(np.stack([x for _, x in batch]))
                for j, (i, _) in enumerate(batch):
                    indices.append(i)
                    logits.append(y[j:j+1])
        if indices:
            decoded = (self._ensure_lm().decode_many(logits) if self.lm else
                       [self._ctc_decode(x) for x in logits])
            recognized(decoded, len(indices))
            for i, (text, conf) in zip(indices, decoded):
                result[i] = (text, float(conf))
        return result

    def _preprocess_single(self, image: np.ndarray) -> np.ndarray:
        """RGB-кроп (из пайплайна) → BGR (модель училась на cv2-BGR), ресайз H48 var-cap640, норма [-1,1]."""
        img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        new_w = self.input_width(img)
        img = cv2.resize(img, (new_w, INPUT_HEIGHT))
        x = ((img.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)  # [-1,1], CHW
        return x

    def _create_batch(self, tensors: List[np.ndarray]) -> np.ndarray:
        """Паддинг по ширине до max-в-батче значением 1.0 (белый = (255/255-0.5)/0.5)."""
        max_w = max(t.shape[2] for t in tensors)
        batch = []
        for t in tensors:
            c, h, w = t.shape
            if w < max_w:
                padded = np.full((c, h, max_w), 1.0, dtype=np.float32)
                padded[:, :, :w] = t
                batch.append(padded)
            else:
                batch.append(t)
        return np.stack(batch, axis=0)

    def _crop_quad(self, image: np.ndarray, quad: np.ndarray) -> np.ndarray:
        quad = np.array(quad)
        x_min, x_max = int(quad[:, 0].min()), int(quad[:, 0].max())
        y_min, y_max = int(quad[:, 1].min()), int(quad[:, 1].max())
        h, w = image.shape[:2]
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w, x_max), min(h, y_max)
        return image[y_min:y_max, x_min:x_max]

    def _ctc_decode(self, logits: np.ndarray) -> Tuple[str, float]:
        """CTC best-path: argmax → схлопнуть повторы → убрать blank(0). Символ k → vocab[k-1]."""
        tensor("logits", logits, (1, None, len(self.vocab) + 1))
        if logits.shape[1] == 0:
            return "", 0.0
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)

        pred_indices = logits.argmax(axis=-1)[0]  # (T,)
        # confidence = геом. среднее max-prob по emitting-кадрам (не blank): убирает blank-инфляцию
        # и смещение по длине старого min-по-кадрам (AUC 0.91 vs 0.90).
        maxp = probs.max(axis=-1)[0]              # (T,)
        nb = pred_indices != 0
        if nb.any():
            confidence = float(np.exp(np.log(np.clip(maxp[nb], 1e-6, 1.0)).mean()))
        else:
            confidence = float(maxp.mean())

        chars = []
        for k, _ in groupby(pred_indices.tolist()):
            if k != 0 and 0 <= k - 1 < len(self.vocab):
                chars.append(self.vocab[k - 1])
        return ''.join(chars), confidence
