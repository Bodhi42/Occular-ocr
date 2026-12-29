"""Единые настройки Occular-OCR — один объект на всё.

    from occular import Settings, OCRPipeline

    cfg = Settings(num_threads=8, deskew=True, tables=True)
    p = OCRPipeline(cfg)

Точечно:
    cfg = Settings()
    cfg.num_threads = 2
    cfg.deskew = False

Посмотреть все параметры и дефолты:
    print(Settings())
"""
from dataclasses import dataclass
from typing import Literal, Optional, Union, List

GPU = Union[bool, Literal["auto"]]


def validate_gpu(gpu: GPU, strict_gpu: bool) -> None:
    if type(gpu) is not bool and not (type(gpu) is str and gpu == "auto"):
        raise ValueError('gpu must be True, False or "auto"')
    if strict_gpu and gpu is False:
        raise ValueError('strict_gpu=True requires gpu=True or gpu="auto"')


@dataclass
class Settings:
    """Все настройки OCR в одном месте. Меняй что нужно, остальное — разумные дефолты."""

    # --- производительность ---
    num_threads: Optional[int] = None    # потоков на страницу; None = min(доступные, 8). Много страниц — workers (процессы)
    gpu: GPU = "auto"                    # исполнять на GPU/CUDA через ONNX Runtime (библиотеки CUDA: occular-ocr[gpu]; иначе CPU)

    # --- языки ---
    # None = русская модель (ru/en). Список кодов (напр. ['uk'] или ['ru','kk','uk']) или 'auto' =
    # мультиязычный роутер (русская + 12 кир-языков: ba be bg cv kk ky mk mn sr tg tt uk).
    languages: Union[None, str, List[str]] = None

    # --- препроцессинг ---
    orientation: bool = False             # определять поворот страницы (0/90/180/270°) и выпрямлять; ВЫКЛ по умолчанию
    deskew: bool = True                   # выпрямлять наклон скана перед детекцией
    # Нейро-расправление изгиба (UVDoc, ONNX) для фото и изогнутых страниц: False = ВЫКЛ (по умолч.),
    # True = только если так читается лучше (~×2 время), "always" = всегда без проверки
    unwarp: Union[bool, str] = False

    # --- декодирование ---
    lm: bool = True                       # beam-CTC + языковая модель (−25% WER; качает LM с HF при 1-м запуске)

    # --- постпроцессинг ---
    # порядок чтения по layout-регионам (D-FINE-S + обученная модель порядка блоков); False = сверху вниз
    reading_order: bool = True

    # --- таблицы ---
    # Находить таблицы и раскладывать строки по ячейкам: строки получают ключи 'table'/'cell', структура —
    # в .tables (изображение) или 'tables' (страница PDF), текст ocr()/get_text — таблицы в Markdown.
    # Модели таблиц качаются с HF при первом использовании.
    tables: bool = False

    # --- выбор моделей ---
    # recognizer: архитектура распознавателя — 'svtr_lcnet' (по умолчанию: лёгкая, ~4x быстрее,
    # качество 99.6% от svtr_t) или 'svtr_t' (крупная, исходная). None = svtr_lcnet.
    # 'svtr_lcnet_wsp' — experimental RU/EN padding-robustness weights, CPU only, opt-in.
    detector: Optional[str] = None
    recognizer: Optional[str] = None

    strict_gpu: bool = False  # reject CPU-only sessions for requested GPU models

    decoder: str = "auto"  # beam+LM backend, ignored with lm=False

    handwritten: bool = False  # MC2, отдельный режим для всей страницы

    def __post_init__(self):
        if type(self.handwritten) is not bool:
            raise TypeError("handwritten must be bool")
        validate_gpu(self.gpu, self.strict_gpu)

    def resolved_threads(self) -> int:
        """Сколько ядер реально будет использовано."""
        if self.num_threads:
            return int(self.num_threads)
        from .parallel import available_cpus
        from .pipeline import DEFAULT_THREADS
        return min(available_cpus(), DEFAULT_THREADS)

    def __str__(self) -> str:
        return (
            "Occular-OCR settings:\n"
            f"  num_threads   = {self.num_threads}  (effective {self.resolved_threads()}; None = min(cores, 8))\n"
            f"  handwritten  = {self.handwritten}\n"
            f"  decoder       = {self.decoder}  (ignored with lm=False)\n"
            f"  strict_gpu    = {self.strict_gpu}\n"
            f"  gpu           = {self.gpu}  (GPU/CUDA; CUDA libraries: occular-ocr[gpu], otherwise CPU)\n"
            f"  languages     = {self.languages or 'ru/en (default)'}  (None = ru/en; a list of codes or 'auto' = multilingual)\n"
            f"  orientation   = {self.orientation}  (preprocessing: page rotation 0/90/180/270°)\n"
            f"  deskew        = {self.deskew}   (preprocessing: straighten skew)\n"
            f"  unwarp        = {self.unwarp!r}  (preprocessing: dewarp curved pages; True = when it reads better, 'always')\n"
            f"  lm            = {self.lm}   (beam-CTC + language model; -25% WER, downloads the LM from HF)\n"
            f"  reading_order = {self.reading_order}  (postprocessing: reading order by layout regions)\n"
            f"  tables        = {self.tables}  (tables: lines into cells, Markdown tables in text)\n"
            f"  detector      = {self.detector or 'auto'}\n"
            f"  recognizer    = {self.recognizer or 'svtr_lcnet (default)'}"
        )
