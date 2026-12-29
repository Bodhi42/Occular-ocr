"""Мультиязычный роутер: русская модель (ru/en +LM) + кириллическая-12 + per-язык декод по конфигу.

Один кир-распознаватель покрывает 12 языков: ba be bg cv kk ky mk mn sr tg tt uk. Как декодить
каждый язык — задаёт `cyr_decode_config.json` (подобран абляцией под текущую модель):
  • 8 языков — beam+CTC со СВОЕЙ пер-язычной n-gram LM и своими alpha/beta (репо occular-lm-cyr);
  • 4 языка (be cv mn tt) — greedy: LM их не улучшает (распознаватель у потолка / нет доменного корпуса).

Два сценария, один механизм:
  1) юзер задаёт языки, напр. languages=['ru','en','uk'] — если все в одной модели, грузим только её;
     если охватывают обе — по-строчный langid СРЕДИ запрошенных, каждую строку её моделью и декодом;
  2) авто (languages=None) — langid среди всех 14 (ru/en + 12 кир.), маршрутизация по-строчно.

Модели грузятся ЛЕНИВО: работа с одним кир-языком не тянет русскую модель, и наоборот.
lm=False → greedy для всех (LM игнорируется). Пер-язычная LM грузится по требованию; если её нет —
откат на greedy для этого языка (с предупреждением).
"""
import os
import time
from ._lazy import get_or_load, lazy_attr
import warnings
from ._validation import aligned, recognized
import numpy as np
from typing import List, Tuple, Optional, Dict

RU_MODEL_LANGS = {'ru', 'en'}                                   # русская модель (+beam+LM)
CYR12_LANGS = {'ba', 'be', 'bg', 'cv', 'kk', 'ky', 'mk', 'mn', 'sr', 'tg', 'tt', 'uk'}
ALL_LANGS = RU_MODEL_LANGS | CYR12_LANGS


class MultilingualRouter:
    def __init__(self, num_threads: int = 4, gpu: bool = False, lm: bool = True,
                 arch: str = None, strict_gpu: bool = False, decoder: str = "auto"):
        from ._decoder_backend import validate_decoder
        self.decoder_mode = validate_decoder(decoder, lm)
        from .recognizer_onnx import DEFAULT_ARCH
        self._arch = arch or DEFAULT_ARCH                       # одна архитектура на обе модели
        if self._arch == "svtr_lcnet_wsp":
            raise ValueError("svtr_lcnet_wsp is an RU/EN-only experimental recognizer; "
                             "use recognizer='svtr_lcnet_wsp' without multilingual routing.")
        self._num_threads = num_threads
        self._gpu = gpu
        self._strict_gpu = strict_gpu
        self._use_lm = bool(lm)
        self._ru_rec = None                                     # ленивая русская модель (ru/en)
        self._cyr_rec = None                                    # ленивая кир-модель (12 языков)
        self._cyr_lms: Dict[str, object] = {}                   # lang -> LMDecoder | None (ленивый кэш)
        self._optional = {}
        self._retry_after = {}
        from .model_files import load_cyr_decode_config
        self._cfg = load_cyr_decode_config()                    # {lang: {decode, alpha, beta, ...}}

    # --- ленивые модели -----------------------------------------------------
    @property
    def _ru(self):
        return lazy_attr(self, "_ru_rec", self._new_ru)

    def _new_ru(self):
        from .recognizer_onnx import CRNNRecognizerONNX
        return CRNNRecognizerONNX(languages=['ru', 'en'], num_threads=self._num_threads,
                                  gpu=self._gpu, strict_gpu=self._strict_gpu, lm=self._use_lm,
                                  arch=self._arch, decoder=self.decoder_mode)

    @property
    def _cyr(self):
        return lazy_attr(self, "_cyr_rec", self._new_cyr)

    def _new_cyr(self):
        from .recognizer_onnx import CRNNRecognizerONNX, arch_files
        onnx, charset = arch_files(self._arch, "cyr")
        return CRNNRecognizerONNX(languages=sorted(CYR12_LANGS), num_threads=self._num_threads,
                                  gpu=self._gpu, strict_gpu=self._strict_gpu, lm=False, arch=self._arch,
                                  family="cyr", onnx_file=onnx, charset_file=charset)

    def _optional_model(self, cache, key, load):
        # Retain None for diagnostics but allow one builder to retry after
        # a transient miss. A page can contain hundreds of consecutive rows.
        if key in cache and (cache[key] is not None or
                             time.monotonic() < self._retry_after.get(key, 0)):
            return cache[key]

        def build():
            if time.monotonic() < self._retry_after.get(key, 0):
                return None
            value = load()
            if value is None:
                self._retry_after[key] = time.monotonic() + 5.0
            return value

        return get_or_load(cache, key, build, unset=None)

    def _get_langid(self):
        return self._optional_model(self._optional, "langid", self._new_langid)

    @staticmethod
    def _new_langid():
        from ._langid import LangID
        from .model_files import ensure_weight
        try:
            path = ensure_weight("langid_models.pkl")
        except FileNotFoundError as e:
            warnings.warn(f"langid is unavailable ({e}). Set languages explicitly.")
            return None
        return LangID(path)

    def _cyr_lm(self, lang: str):
        if self._cfg.get(lang, {}).get("decode") == "beam+lm":
            return self._optional_model(self._cyr_lms, lang, lambda: self._new_lm(lang))
        return get_or_load(self._cyr_lms, lang, lambda: self._new_lm(lang))

    def _new_lm(self, lang):
        cfg = self._cfg.get(lang, {})
        if cfg.get('decode') != 'beam+lm':
            return None
        from .decoder_lm import LMDecoder
        from .model_files import ensure_cyr_lm
        from ._decoder_backend import DecoderLoadError
        try:
            files = ensure_cyr_lm(lang)
        except MemoryError:
            raise
        except Exception as e:
            if (self.decoder_mode == "rust" or os.getenv("OCCULAR_CYR_LM_DIR")
                    or not isinstance(e, FileNotFoundError)):
                raise DecoderLoadError(f"Cannot retrieve LM for {lang}") from e
            warnings.warn(f"The LM for '{lang}' is unavailable ({e}). Using greedy decoding.")
            return None
        return LMDecoder(self._cyr.vocab, lm_files=files, decoder=self.decoder_mode,
                         alpha=float(cfg.get('alpha', 0.5)), beta=float(cfg.get('beta', 1.0)))

    def _decode_cyr(self, logits: np.ndarray, lang: Optional[str]) -> Tuple[str, float]:
        """Декод кир-строки: beam+пер-язычная LM если (lm вкл, язык известен, конфиг=beam+lm, LM есть),
        иначе greedy. Пороги/alpha/beta — из `cyr_decode_config.json` (абляция под текущую модель)."""
        if self._use_lm and lang:
            lm = self._cyr_lm(lang)
            if lm is not None:
                return lm.decode(logits)
        return self._cyr._ctc_decode(logits)

    def _detect(self, text: str, cand: set) -> Optional[str]:
        """Язык строки среди кандидатов. Латиница → en; кириллица → langid среди кир-кандидатов."""
        letters = [c for c in text if c.isalpha()]
        if letters and sum(0x400 <= ord(c) <= 0x52f for c in letters) / len(letters) < 0.5:
            return 'en' if 'en' in cand else None                # латинское письмо
        lid = self._get_langid()
        if lid is None:
            return None
        cyr_cand = [c for c in cand if c in lid.models]
        return lid.identify(text, cyr_cand) if cyr_cand else None

    def recognize(self, image: np.ndarray, quads: List[np.ndarray],
                  languages: Optional[List[str]] = None) -> List[Tuple[str, float, str]]:
        """→ [(текст, уверенность, язык)] на каждую строку. languages=None → авто."""
        if not quads:
            return []
        cand = set(languages) if languages else set(ALL_LANGS)

        # быстрый путь: весь запрос — русская модель (ru/en +LM), кир-модель не грузим
        if cand <= RU_MODEL_LANGS:
            rows = recognized(self._ru.recognize(image, quads), len(quads))
            return [(t, c, 'ru/en') for t, c in rows]

        logits = self._cyr.logits_per_line(image, quads)         # логиты кир-модели, выровнены к quads

        aligned("multilingual logits", logits, len(quads))
        # быстрый путь: один кир-язык — без langid, вся страница его декодом (LM или greedy по конфигу)
        cyr_cand = cand & CYR12_LANGS
        if cand <= CYR12_LANGS and len(cyr_cand) == 1:
            lang = next(iter(cyr_cand))
            return [self._decode_cyr(lg, lang) + (lang,) if lg is not None else ("", 0.0, lang)
                    for lg in logits]

        # смешанный / авто: greedy-проход для langid → маршрут (кир-строки — свой декод; ru/en — рус. модель)
        greedy = [self._cyr._ctc_decode(lg) if lg is not None else ("", 0.0) for lg in logits]
        langs = [self._detect(t, cand) if lg is not None else None
                 for (t, _), lg in zip(greedy, logits)]
        out: List[Optional[Tuple[str, float, str]]] = [None] * len(quads)
        ru_idx = []
        for i, (lg, lang) in enumerate(zip(logits, langs)):
            if lg is None:
                out[i] = ("", 0.0, '?')
            elif lang in RU_MODEL_LANGS:
                ru_idx.append(i)                                 # соберём и прогоним русской моделью пачкой
            else:
                t, c = self._decode_cyr(lg, lang)                # кир-строка своим декодом (LM/greedy)
                out[i] = (t, c, lang or '?')
        if ru_idx:
            ru_res = self._ru.recognize(image, [quads[i] for i in ru_idx])
            recognized(ru_res, len(ru_idx))
            for j, i in enumerate(ru_idx):
                out[i] = (ru_res[j][0], ru_res[j][1], langs[i])
        return out


class MultilingualRecognizer:
    """Адаптер MultilingualRouter под интерфейс распознавателя occular.

    Совместим с CRNNRecognizerONNX: recognize(image, quads) → [(текст, уверенность)]. Языки фиксируются
    при создании (recognizer_kwargs={'languages': [...]}); None = авто-определение по строкам.
    Регистрируется как распознаватель 'multilingual'; выбирается публичным ocr(..., languages=...).
    """

    def __init__(self, languages: Optional[List[str]] = None, num_threads: int = 4,
                 gpu: bool = False, lm: bool = True, arch: str = None, strict_gpu: bool = False, decoder: str = "auto", **_ignore):
        self.languages = list(languages) if languages else None
        self._router = MultilingualRouter(num_threads=num_threads, gpu=gpu, lm=lm, arch=arch, strict_gpu=strict_gpu, decoder=decoder)

    def recognize(self, image: np.ndarray, quads: List[np.ndarray]) -> List[Tuple[str, float]]:
        return [(t, c) for t, c, _lg in self._router.recognize(image, quads, self.languages)]
