"""Registry for detectors and recognizers"""

import os
from types import FunctionType
from ._lazy import get_or_load
from typing import Dict, Type, Any


def _freeze(value):
    """Only inert, exact builtins may participate in shared cache lookups."""
    kind = type(value)
    if any(kind is t for t in (str, bytes, bool, int, float, type(None))):
        return kind, value
    if kind is dict:
        return kind, frozenset((_freeze(k), _freeze(v)) for k, v in value.items())
    if kind is list or kind is tuple:
        return kind, tuple(map(_freeze, value))
    if kind is set or kind is frozenset:
        return kind, frozenset(map(_freeze, value))
    raise TypeError("Custom values bypass the model cache")


def _cached(cache: Dict[tuple, Any], name: str, factory: Type, kwargs: dict) -> Any:
    """Один экземпляр на имя И полный набор аргументов: ключ только по (name, num_threads, gpu, lm)
    отдавал распознаватель, созданный для других languages/arch (ocr(languages=['uk']), затем
    ocr(languages=['kk']) работал украинским; recognizer='svtr_t' после дефолтного — дефолтным)."""
    if "gpu" in kwargs:
        from .settings import validate_gpu
        validate_gpu(kwargs["gpu"], kwargs.get("strict_gpu", False))
        if kwargs["gpu"] == "auto":
            from ._runtime import DeviceChoice
            choice = DeviceChoice("auto", kwargs.get("strict_gpu", False),
                                  cpu_only="wsp_cpu_only" if kwargs.get("arch") == "svtr_lcnet_wsp" else None)

            def build(cuda):
                opts = dict(kwargs, gpu=cuda)
                if getattr(factory, "__module__", "").startswith("occular."):
                    opts["strict_gpu"] = cuda
                return _cached(cache, name, factory, opts)

            return choice.first(build)
    # Callable instances and custom metaclasses may re-enter this registry
    # from hash or equality. Never pass those objects to the shared lock.
    if type(name) is not str or (type(factory) is not type and type(factory) is not FunctionType):
        return factory(**kwargs)
    try:
        env = tuple(os.environ.get(k) for k in
                    ("OCCULAR_NATIVE_DECODER", "OCCULAR_LM_DIR", "OCCULAR_CYR_LM_DIR"))
        key = (name, factory, _freeze(kwargs), env)
        hash(key)
    except TypeError:                     # нехэшируемый аргумент — без кэша
        return factory(**kwargs)
    # Limit the number of idle configurations retained across short-lived calls.
    return get_or_load(cache, key, lambda: factory(**kwargs), limit=8)


class Registry:
    """Реестр детекторов и распознавателей"""

    _detectors: Dict[str, Type] = {}
    _recognizers: Dict[str, Type] = {}
    _default_detector: str = "dbnet-onnx"
    _default_recognizer: str = "crnn-onnx"

    # Кэш инстансов (ключ: имя + все аргументы конструктора)
    _detector_cache: Dict[tuple, Any] = {}
    _recognizer_cache: Dict[tuple, Any] = {}

    @classmethod
    def register_detector(cls, name: str, detector_class: Type):
        """Регистрация детектора"""
        cls._detectors[name] = detector_class

    @classmethod
    def register_recognizer(cls, name: str, recognizer_class: Type):
        """Регистрация распознавателя"""
        cls._recognizers[name] = recognizer_class

    @classmethod
    def get_detector(cls, name: str = None, **kwargs) -> Any:
        """Получить экземпляр детектора по имени (с кэшированием)"""
        name = name or cls._default_detector
        if name not in cls._detectors:
            raise ValueError(f"Detector '{name}' not found. Available: {list(cls._detectors.keys())}")

        return _cached(cls._detector_cache, name, cls._detectors[name], kwargs)

    @classmethod
    def get_recognizer(cls, name: str = None, **kwargs) -> Any:
        """Получить экземпляр распознавателя по имени (с кэшированием)"""
        name = name or cls._default_recognizer
        if name not in cls._recognizers:
            raise ValueError(f"Recognizer '{name}' not found. Available: {list(cls._recognizers.keys())}")

        return _cached(cls._recognizer_cache, name, cls._recognizers[name], kwargs)

    @classmethod
    def list_detectors(cls) -> list:
        """Список доступных детекторов"""
        return list(cls._detectors.keys())

    @classmethod
    def list_recognizers(cls) -> list:
        """Список доступных распознавателей"""
        return list(cls._recognizers.keys())
