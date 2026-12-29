"""Beam-CTC + языковая модель — нативный Rust или резервная реализация Python.

Зачем: greedy-argmax теряет качество. beam + n-gram LM (обучена на 5М строк русского текста)
+ словарь униграмм даёт заметно меньше ошибок БЕЗ дообучения рекогнайзера.
Универсальный wheel использует _pylm.py, платформенный включает расширение.

Файлы LM (compact-формат):
  • compact_lm.npz  — n-граммы (uint64-хеши + logprob/backoff), ~270 МБ, грузится за секунды
  • unigrams.txt    — словарь (по слову на строку), ~25 МБ, для partial-word scoring

Откуда берутся (в порядке приоритета):
  1) переменная окружения OCCULAR_LM_DIR — папка с обоими файлами (локально);
  2) HuggingFace-репо LM_HF_REPO — качается один раз в кэш.

Параметры декода (подобраны абляцией): alpha=0.5, beta=1.0, beam_width=100.
"""
import sys
import os
import warnings
import numpy as np
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from ._decoder_backend import (
    DecoderInferenceError, DecoderLoadError, native_module, validate_decoder,
)
from .model_files import LM_HF_REPO
from .code_lock import lock_codes as _lock_codes, greedy_ctc as _greedy_ctc


NPZ = "compact_lm.npz"
UNIGRAMS = "unigrams.txt"
ALPHA = 0.5
BETA = 1.0
BEAM_WIDTH = 100


def _resolve_lm_files() -> tuple:
    """Вернуть (путь_к_compact_lm.npz, путь_к_unigrams.txt). Сначала OCCULAR_LM_DIR, потом HuggingFace."""
    d = os.environ.get("OCCULAR_LM_DIR")
    if d:
        npz = Path(d) / NPZ
        uni = Path(d) / UNIGRAMS
        if not npz.exists():
            raise FileNotFoundError(f"OCCULAR_LM_DIR is set, but {npz} does not exist")
        if not uni.exists():
            raise FileNotFoundError(f"OCCULAR_LM_DIR is set, but {uni} does not exist")
        return str(npz), str(uni)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "beam+LM needs huggingface_hub (pip install huggingface_hub), "
            "or set OCCULAR_LM_DIR to a folder with compact_lm.npz and unigrams.txt."
        )
    npz = hf_hub_download(LM_HF_REPO, NPZ)
    uni = hf_hub_download(LM_HF_REPO, UNIGRAMS)
    return npz, uni


def _build_native(module, labels, npz_path, uni_path, alpha, beta, beam_width):
    if module is None:
        return None
    # Check the archive itself, independent of the extension's error message language.
    with ZipFile(npz_path) as archive:
        compressed = any(info.compress_type != ZIP_STORED for info in archive.infolist())
    if compressed:
        warnings.warn("occular: loading compressed LM arrays with numpy")
    else:
        try:
            return module.Decoder.from_npz(
                labels, str(npz_path), str(uni_path), alpha=alpha, beta=beta, beam_width=beam_width,
            )
        except ValueError as exc:
            if not str(exc).startswith("mmap "):
                raise
            warnings.warn(f"occular: memory-mapping the LM failed ({exc}); loading it with numpy")
    with np.load(npz_path) as d:
        return module.Decoder(
            labels, *([d[f"{key}{o}"] for o in range(1, 5)] for key in ("k", "lp", "bo")),
            str(uni_path), alpha=alpha, beta=beta, beam_width=beam_width,
        )


def _check_beam(text, score):
    if not isinstance(text, str) or not np.isfinite(score):
        raise DecoderInferenceError("Invalid beam text or score")


def _native_call(fn, value):
    try:
        result = fn(value)
        if isinstance(value, list):
            if len(result) != len(value):
                raise ValueError(f"expected {len(value)} decoded lines, got {len(result)}")
            for text, score, greedy in result:
                if not isinstance(greedy, str):
                    raise ValueError("invalid greedy text")
                _check_beam(text, score)
        else:
            text, score = result
            _check_beam(text, score)
        return result
    except MemoryError:
        raise
    except Exception as exc:
        raise DecoderInferenceError(f"Rust decoding failed: {exc}") from exc


class LMDecoder:
    """Beam-CTC + n-gram LM. One immutable model shared by all lines of a batch."""

    def __init__(self, vocab, alpha: float = ALPHA, beta: float = BETA,
                 beam_width: int = BEAM_WIDTH, lm_files: tuple = None,
                 lock_codes: bool = True, decoder: str = "auto"):
        """lm_files=(npz_path, uni_path) — явные файлы LM (напр. пер-язычная кир-LM);
        None = русская LM по умолчанию (_resolve_lm_files).
        lock_codes=True — буквенно-цифровые коды (номера/счета/ИНН/серии/VIN) берутся из
        акустики, LM их не искажает (см. code_lock.py). Отключить: lock_codes=False."""
        validate_decoder(decoder, lm=False)
        self.beam_width = int(beam_width)
        if self.beam_width < 1 or not np.isfinite([alpha, beta]).all():
            raise ValueError("Expected positive beam_width and finite alpha/beta")
        self.chars = list(vocab)                    # для акустического greedy (code-lock)
        self.lock_codes = bool(lock_codes)
        if len(set(self.chars)) != len(self.chars) or "" in self.chars:
            raise ValueError("Expected unique non-blank vocabulary entries")
        module = native_module(decoder)
        try:
            self._load(module, lm_files, alpha, beta)
        except MemoryError:
            raise
        except Exception as exc:
            raise DecoderLoadError(f"Cannot load beam language model: {exc}") from exc
        self.backend = "rust" if self.native is not None else "python"

    def _load(self, module, lm_files, alpha, beta):
        labels = [""] + self.chars                 # index 0 = CTC blank
        npz_path, uni_path = lm_files if lm_files else _resolve_lm_files()
        size_mb = os.path.getsize(npz_path) / 1e6

        # Нативный (Rust) декодер, если установлен пакет occular_decode: страница считается
        # параллельно за один вызов (GIL отпущен), файлы LM отображаются в память (общие меж воркерами).
        self.native = _build_native(module, labels, npz_path, uni_path, alpha, beta, self.beam_width)
        if self.native is not None:
            self.decoder = None
            print(f"[occular] LM (native decoder): {Path(npz_path).name} ({size_mb:.0f} MB), "
                  f"unigrams={self.native.vocab_size()}, alpha={alpha} beta={beta} "
                  f"beam={self.beam_width}", file=sys.stderr)
            return

        from . import _pylm
        unigrams = [l.rstrip("\n") for l in open(uni_path, encoding="utf-8") if l.strip()]
        self.decoder = _pylm.build_decoder(labels, npz_path, unigrams, alpha=alpha, beta=beta)
        print(f"[occular] LM (pure Python): {Path(npz_path).name} "
              f"({size_mb:.0f} MB), unigrams={len(unigrams)}, "
              f"alpha={alpha} beta={beta} beam={self.beam_width}", file=sys.stderr)

    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        m = logits.max(axis=-1, keepdims=True)
        e = np.exp(logits - m)
        return (logits - m) - np.log(e.sum(axis=-1, keepdims=True))

    @staticmethod
    def _confidence(text: str, logit_score: float) -> float:
        """Confidence = exp(acoustic_score / len(text)) верхней beam-гипотезы: привязан к выбранному
        тексту и нормирован на длину (AUC 0.97 vs 0.90 у старого min-по-кадрам)."""
        return min(1.0, float(np.exp(logit_score / max(1, len(text)))))

    def _apply_lock(self, text: str, logits_tc: np.ndarray) -> str:
        """Замок кодов: коды берём из акустического greedy-чтения (LM их не искажает)."""
        if not (self.lock_codes and text):
            return text
        return _lock_codes(text, _greedy_ctc(logits_tc, self.chars))

    def _lock_with(self, text: str, greedy: str) -> str:
        """То же, что _apply_lock, с готовым greedy-чтением (от нативного декодера)."""
        if not (self.lock_codes and text):
            return text
        return _lock_codes(text, greedy)

    def _array(self, logits):
        x = np.asarray(logits)
        classes = len(self.chars) + 1
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != classes:
            raise ValueError(f"Expected logits [1,T,{classes}], got {x.shape}")
        data = np.ascontiguousarray(x[0], dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Expected finite logits")
        return data

    def decode(self, logits_1tc: np.ndarray) -> tuple:
        """logits [1,T,C] -> (text, confidence)."""
        data = self._array(logits_1tc)
        if not len(data):
            return "", 0.0
        if self.native is not None:
            text, logit_score = _native_call(self.native.decode, data)
            return self._apply_lock(text, data), self._confidence(text, logit_score)

        lp = self._log_softmax(data)
        try:
            beams = self.decoder.decode_beams(lp, beam_width=self.beam_width)
        except MemoryError:
            raise
        except Exception as exc:
            raise DecoderInferenceError(f"Python decoding failed: {exc}") from exc
        if not beams:
            return "", 0.0
        top = beams[0]
        _check_beam(top[0], top[-2])
        text = top[0]                                    # (text, logit_score, combined_score)
        logit_score = float(top[-2])                     # акустический score пути (без LM), ≤ 0
        return self._apply_lock(text, data), self._confidence(text, logit_score)

    def decode_many(self, logits_list) -> list:
        """Список [1,T,C] -> список (text, confidence).

        Нативный декодер считает строки страницы параллельно за один вызов, поэтому целую
        страницу выгоднее отдавать сюда, а не по строке. Без нативного декодера — обычный цикл.
        """
        if self.native is None:
            return [self.decode(lg) for lg in logits_list]
        batch = [self._array(lg) for lg in logits_list]
        if not batch:
            return []
        if any(not len(x) for x in batch):
            valid = iter(self._native_batch([x for x in batch if len(x)]))
            return [next(valid) if len(x) else ("", 0.0) for x in batch]
        return self._native_batch(batch)

    def _native_batch(self, batch):
        records = _native_call(self.native.decode_batch_greedy, batch)
        return [(self._lock_with(t, g), self._confidence(t, s)) for t, s, g in records]
