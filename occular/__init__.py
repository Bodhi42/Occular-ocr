"""
Occular OCR Package

# Для чайников (4 строки):
    from occular import ocr
    text = ocr("photo.png")
    print(text)

# Для продвинутых:
    from occular import OCRPipeline
    pipeline = OCRPipeline()
    results = pipeline.process_pdf("doc.pdf", dpi=300, workers=8)

# CLI:
    ocr photo.png
    ocr document.pdf --workers 4
"""

__version__ = "0.6.1"

import os
from typing import Union, List, Dict, Optional
from pathlib import Path

from . import _envcheck
_envcheck.check()          # конфликтующие сборки onnxruntime / opencv в одном модуле — предупредить сразу

from .registry import Registry
from .pipeline import OCRPipeline as _OCRPipelineBase, get_optimal_workers
from .model_files import (model_info, download_reading_order, reading_order_ready, WEIGHTS_DIR,
                          download_layout, layout_ready)
from .layout import LayoutDetector, LayoutRegion, LayoutResult, LAYOUT_LABELS
from .settings import GPU, Settings
from .handwritten import (read_handwritten_line, read_handwritten_lines,
                          clear_handwritten_cache, pipeline as _handwritten_pipeline)


# ============================================================================
# Регистрация компонентов
# ============================================================================

# Все модели — ONNX (CPU или CUDA через onnxruntime).
from .dbnet_detector_onnx import DBNetDetectorONNX
from .recognizer_onnx import CRNNRecognizerONNX
from .multilingual import MultilingualRecognizer, ALL_LANGS, CYR12_LANGS
Registry.register_detector("dbnet-onnx", DBNetDetectorONNX)
Registry.register_recognizer("crnn-onnx", CRNNRecognizerONNX)
# Мультиязычный роутер (русская ru/en + 12 кир-языков), выбирается через ocr(..., languages=[...]).
Registry.register_recognizer("multilingual", MultilingualRecognizer)


def TableRecognizer(*args, **kwargs):
    """Распознавание таблиц (детекция + структура + объединённые ячейки). Ленивая обёртка —
    модели грузятся только при вызове. См. occular.tables.TableRecognizer."""
    from .tables import TableRecognizer as _TR
    return _TR(*args, **kwargs)


def _ensure_registered():
    """Для совместимости — компоненты уже зарегистрированы при импорте"""
    pass


# ============================================================================
# Простой API для чайников
# ============================================================================

def _normalize_languages(languages, arch=None):
    """None/[] → русская модель по умолчанию (быстрый путь, обратная совместимость).
    Непустой список или 'auto' → мультиязычный роутер; вернуть (recognizer_name, recognizer_kwargs).
    arch — архитектура распознавателя ('svtr_lcnet' по умолчанию, 'svtr_t' — крупная)."""
    extra = {"arch": arch} if arch else {}
    if arch == "svtr_lcnet_wsp":
        from .recognizer_onnx import _validate_wsp_options
        codes = _validate_wsp_options(arch, languages=languages)
        return "crnn-onnx", {**extra, **({"languages": codes} if codes else {})}
    if not languages:
        return "crnn-onnx", (extra or None)
    if isinstance(languages, str):
        if languages.lower() == "auto":
            return "multilingual", {"languages": None, **extra}   # авто-роутинг среди всех 14 языков
        languages = [languages]
    codes = [str(c).strip().lower() for c in languages]
    unknown = [c for c in codes if c not in ALL_LANGS]
    if unknown:   # иначе неизвестный код молча уводил все строки в кир-модель без LM
        raise ValueError(f"Unsupported language code(s): {', '.join(unknown)}. "
                         f"Supported: {', '.join(sorted(ALL_LANGS))}, or 'auto'.")
    return "multilingual", {"languages": codes, **extra}


def _build_pipeline(deskew, lm, num_threads, gpu, reading_order=True, languages=None,
                    orientation=False, arch=None, tables=False, strict_gpu=False, decoder="auto", handwritten=False):
    """Собрать конвейер. languages=None → русский распознаватель (ru/en) по умолчанию;
    список языков или 'auto' → мультиязычный роутер (русская + 12 кир-языков)."""
    _ensure_registered()
    if type(handwritten) is not bool:
        raise TypeError("handwritten must be bool")
    if handwritten:
        return _handwritten_pipeline(gpu, strict_gpu, shared=True, num_threads=num_threads, recognizer=arch,
                                     languages=languages, tables=tables, orientation=orientation,
                                     decoder=decoder != "auto")
    rec_name, rec_kwargs = _normalize_languages(languages, arch)
    if decoder != "auto":
        from ._decoder_backend import validate_decoder
        validate_decoder(decoder, lm)
        rec_kwargs = dict(rec_kwargs or {}, decoder=decoder)
    return _OCRPipelineBase(detector_name="dbnet-onnx", recognizer_name=rec_name,
                            recognizer_kwargs=rec_kwargs,
                            deskew=deskew, reading_order=reading_order, lm=lm,
                            num_threads=num_threads, gpu=gpu, orientation=orientation, tables=tables, strict_gpu=strict_gpu)


def ocr(file_path: str, *, deskew: bool = True, lm: bool = True,
        num_threads: Optional[int] = None, gpu: GPU = "auto",
        languages=None, orientation: bool = False, recognizer: Optional[str] = None,
        tables: bool = False, reading_order: bool = True, strict_gpu: bool = False, decoder: str = "auto", handwritten: bool = False) -> Union[str, List[str]]:
    """
    Распознать текст из изображения или PDF.

    Args:
        handwritten: экспериментальный MC2. Все страницы PDF рендерятся целиком.
        file_path: путь к файлу (изображение или PDF)
        deskew: выпрямлять наклон скана (по умолчанию True)
        lm: beam-CTC + языковая модель для декодирования (по умолчанию True; False = быстрый greedy)
        num_threads: потоков на страницу (None = min(доступные, 8))
        gpu: "auto" выбирает CUDA при наличии, False задаёт CPU, True предупреждает об откате на CPU
        decoder: auto, python или rust для beam+LM. При lm=False используется greedy.
        strict_gpu: требовать CUDA при gpu="auto" или True. Несовместимо с gpu=False.
        orientation: определять поворот страницы (0/90/180/270°) и выпрямлять (по умолчанию False)
        recognizer: 'svtr_lcnet' (по умолчанию), 'svtr_t' или экспериментальная
            'svtr_lcnet_wsp' (только RU/EN, CPU; исходные веса остаются по умолчанию)
        tables: находить таблицы; в тексте они выводятся Markdown-таблицами на своём месте (по умолчанию False)
        reading_order: порядок чтения по layout-регионам (по умолчанию True; False = просто сверху вниз)
        languages: язык(и) текста. None (по умолчанию) — русская модель (ru/en). Список кодов —
            мультиязычный роутер: один кир-язык (напр. ['uk']) читается им, несколько (напр.
            ['ru','kk','uk']) — построчным определением языка. 'auto' — авто среди всех 14.
            Кир-языки: ba be bg cv kk ky mk mn sr tg tt uk.

    Returns:
        Для изображения: строка с распознанным текстом
        Для PDF: список строк (по одной на страницу)

    Example:
        >>> from occular import ocr
        >>> text = ocr("photo.png")                 # русский/английский
        >>> text = ocr("doc_uk.png", languages=["uk"])   # украинский
        >>> print(text)
        Привет мир
    """
    from .tables import compose_text
    pipeline = _build_pipeline(deskew, lm, num_threads, gpu, reading_order=reading_order, languages=languages,
                               orientation=orientation, arch=recognizer, tables=tables, strict_gpu=strict_gpu, decoder=decoder, handwritten=handwritten)

    path = Path(file_path)
    if path.suffix.lower() == '.pdf':
        results = pipeline.process_pdf(file_path)
        # Текст по страницам, строки в порядке конвейера — порядке чтения (таблицы — Markdown на месте первой строки)
        return [compose_text(page["results"], page.get("tables")) for page in results]
    else:
        results = pipeline.process_image(file_path)
        return compose_text(results, getattr(results, "tables", None))


def ocr_detailed(file_path: str, *, deskew: bool = True, lm: bool = True,
                 num_threads: Optional[int] = None, gpu: GPU = "auto",
                 languages=None, orientation: bool = False, recognizer: Optional[str] = None,
                 tables: bool = False, reading_order: bool = True, strict_gpu: bool = False, decoder: str = "auto", handwritten: bool = False) -> List[Dict]:
    """
    Распознать текст с полной информацией (координаты, confidence).

    Args:
        handwritten: экспериментальный MC2. Все страницы PDF рендерятся целиком.
        file_path: путь к файлу
        deskew: выпрямлять наклон скана (по умолчанию True)
        lm: beam-CTC + языковая модель для декодирования (по умолчанию True; False = быстрый greedy)
        num_threads: потоков на страницу (None = min(доступные, 8))
        gpu: "auto" выбирает CUDA при наличии, False задаёт CPU, True предупреждает об откате на CPU
        decoder: auto, python или rust для beam+LM. При lm=False используется greedy.
        strict_gpu: требовать CUDA при gpu="auto" или True. Несовместимо с gpu=False.
        orientation: определять поворот страницы (0/90/180/270°) и выпрямлять (по умолчанию False)
        recognizer: 'svtr_lcnet' (по умолчанию), 'svtr_t' или 'svtr_lcnet_wsp' (experimental, RU/EN, CPU)
        languages: язык(и) текста (см. ocr()). None — русская модель (ru/en); список кодов или
            'auto' — мультиязычный роутер (русская + 12 кир-языков).
        tables: находить таблицы (по умолчанию False): строкам в таблице добавляются ключи 'table' и
            'cell', структура таблиц — в атрибуте .tables результата (для PDF — ключ 'tables' страницы)
        reading_order: порядок чтения по layout-регионам (по умолчанию True; False = просто сверху вниз)

    Returns:
        Список словарей {"quad": [...], "text": str, "confidence": float}
        Для PDF: список страниц с результатами

    Example:
        >>> results = ocr_detailed("photo.png")
        >>> for r in results:
        ...     print(f"{r['text']} ({r['confidence']:.2f})")
    """
    pipeline = _build_pipeline(deskew, lm, num_threads, gpu, reading_order=reading_order, languages=languages,
                               orientation=orientation, arch=recognizer, tables=tables, strict_gpu=strict_gpu, decoder=decoder, handwritten=handwritten)

    path = Path(file_path)
    if path.suffix.lower() == '.pdf':
        return pipeline.process_pdf(file_path)
    else:
        return pipeline.process_image(file_path)


# ============================================================================
# Продвинутый API
# ============================================================================

def _settings_overlay(init):
    """Capture only supplied keywords before Python fills in constructor defaults."""
    from dataclasses import replace
    from functools import wraps

    @wraps(init)
    def configure(self, settings=None, **kwargs):
        if settings is not None:
            return init(self, replace(settings, **kwargs))
        return init(self, **kwargs)

    return configure


class OCRPipeline:
    """
    OCR Pipeline для продвинутых пользователей.

    gpu="auto" выбирает CUDA по активной сессии или CPU. gpu=False отключает проверку CUDA.
    Настройки — через объект Settings или отдельные kwargs (deskew, reading_order, num_threads).

    Example:
        >>> pipeline = OCRPipeline()
        >>> results = pipeline.process_image("photo.png")
        >>> text = pipeline.get_text("photo.png")
    """

    @_settings_overlay
    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        deskew: bool = True,
        reading_order: bool = True,
        lm: bool = True,
        num_threads: Optional[int] = None,
        gpu: GPU = "auto",
        detector: Optional[str] = None,
        recognizer: Optional[str] = None,
        languages=None,
        orientation: bool = False,
        unwarp: Union[bool, str] = False,
        tables: bool = False,
        strict_gpu: bool = False,
        decoder: str = "auto",
        handwritten: bool = False
    ):
        _ensure_registered()

        # Единые настройки: можно передать объект Settings, либо отдельные kwargs (совместимость).
        if settings is None:
            settings = Settings(deskew=deskew, reading_order=reading_order, lm=lm,
                                num_threads=num_threads, gpu=gpu, orientation=orientation,
                                detector=detector, recognizer=recognizer, languages=languages,
                                unwarp=unwarp, tables=tables, strict_gpu=strict_gpu, decoder=decoder, handwritten=handwritten)
        self.settings = settings
        s = settings
        if s.handwritten:
            self._pipeline = _handwritten_pipeline(
                s.gpu, s.strict_gpu, num_threads=s.num_threads, detector=s.detector, recognizer=s.recognizer,
                languages=s.languages, orientation=s.orientation, tables=s.tables,
                unwarp=s.unwarp, decoder=s.decoder != "auto")
            return

        detector = s.detector or "dbnet-onnx"
        # s.recognizer — обычно АРХИТЕКТУРА ('svtr_lcnet' | 'svtr_t'); имя из реестра
        # ('crnn-onnx', 'multilingual') тоже принимается для обратной совместимости.
        from .recognizer_onnx import RECOGNIZER_ARCHS
        if s.recognizer and s.recognizer not in RECOGNIZER_ARCHS:
            recognizer, rec_kwargs = s.recognizer, None            # старое: имя в реестре
        else:
            recognizer, rec_kwargs = _normalize_languages(s.languages, s.recognizer)

        if s.decoder != "auto":
            from ._decoder_backend import validate_decoder
            validate_decoder(s.decoder, s.lm)
            rec_kwargs = dict(rec_kwargs or {}, decoder=s.decoder)
        self._pipeline = _OCRPipelineBase(
            detector_name=detector,
            recognizer_name=recognizer,
            recognizer_kwargs=rec_kwargs,
            deskew=s.deskew,
            orientation=s.orientation,
            reading_order=s.reading_order,
            lm=s.lm,
            num_threads=s.num_threads,
            gpu=s.gpu,
            unwarp=s.unwarp,
            strict_gpu=s.strict_gpu,
            tables=s.tables
        )

    def runtime_info(self) -> Dict:
        """Requested, selected and active devices, fallback reason and live ONNX sessions.

        A CUDA session may still assign individual operations to CPU. Use ORT
        profiling for per-node placement. Call again after the first page.
        """
        if self.settings.handwritten:
            return self._pipeline.runtime_info()
        from ._runtime import runtime_info
        return runtime_info(self._pipeline)

    def process_image(self, image_path: str) -> List[Dict]:
        """
        Обработать изображение.

        Returns:
            Список {"quad": [...], "text": str, "confidence": float}; при Settings(tables=True) у строк в
            таблицах есть ключи 'table' и 'cell', а у списка — атрибут .tables (структура таблиц)
        """
        return self._pipeline.process_image(image_path)

    def process_pdf(
        self,
        pdf_path: str,
        *,
        dpi: int = 300,
        force_ocr: bool = False,
        workers: Optional[int] = None
    ) -> List[Dict]:
        """
        Обработать PDF.

        Args:
            pdf_path: путь к PDF
            dpi: разрешение рендеринга (default: 300)
            force_ocr: принудительно OCR даже для векторных PDF
            workers: сколько страниц параллельно, отдельными процессами (None = один процесс на CUDA, на CPU авто по ядрам и памяти,
                до 16; 1 = последовательно). Нужен `if __name__ == "__main__":` в главном скрипте —
                иначе потоки (до 8)

        Returns:
            Список страниц с результатами
        """
        return self._pipeline.process_pdf(
            pdf_path,
            dpi=dpi,
            force_ocr=force_ocr,
            workers=workers
        )

    def get_text(self, file_path: str, **kwargs) -> Union[str, List[str]]:
        """
        Получить только текст (без координат).

        Returns:
            Для изображения: строка
            Для PDF: список строк по страницам
        """
        from .tables import compose_text
        path = Path(file_path)
        if path.suffix.lower() == '.pdf':
            results = self.process_pdf(file_path, **kwargs)
            return [compose_text(page["results"], page.get("tables")) for page in results]
        else:
            results = self.process_image(file_path)
            return compose_text(results, getattr(results, "tables", None))


# ============================================================================
# Экспорт
# ============================================================================

__all__ = [
    # Простой API
    "ocr",
    "ocr_detailed",
    "read_handwritten_line", "read_handwritten_lines", "clear_handwritten_cache",
    # Продвинутый API
    "OCRPipeline",
    "Settings",
    # Таблицы (детекция + структура)
    "TableRecognizer",
    # Модели: где лежат и как скачать заранее
    "model_info",
    "download_reading_order",
    "reading_order_ready",
    # Layout-регионы (D-FINE-S): координаты, score, метка, размер страницы
    "LayoutDetector",
    "LayoutRegion",
    "LayoutResult",
    "LAYOUT_LABELS",
    "download_layout",
    "layout_ready",
    "WEIGHTS_DIR",
    # Утилиты
    "get_optimal_workers",
    # Низкоуровневый доступ
    "Registry",
]
