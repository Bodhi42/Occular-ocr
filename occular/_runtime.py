"""ONNX Runtime: создание сессий на CPU или GPU (CUDA). Все модели occular — ONNX.

GPU не требует отдельных весов — те же .onnx исполняются на CUDA через провайдер. Пакет ставит
onnxruntime-gpu (Linux/Windows; на macOS — onnxruntime), он умеет и CPU. Библиотеки CUDA/cuDNN —
системные или из pip (`pip install "occular-ocr[gpu]"`, подгружаются по списку библиотек ONNX Runtime).
При автоматическом выборе отсутствие CUDA штатно. При явном запросе предупреждаем один раз.
"""
import os
import sys
from threading import Lock
from pathlib import Path
from weakref import WeakValueDictionary
from ._lazy import get_or_load
import onnxruntime as ort

_shared = WeakValueDictionary()
_process = {}
_layout_cache = {}

_warning_lock = Lock()
_warned = False
_preloaded = False


def configure_opencv(num_threads):
    # OpenCV's pool belongs to the process. Never reconfigure it during OCR.
    def configure():
        import cv2
        cv2.setNumThreads(max(1, int(num_threads)))
        return cv2.getNumThreads()
    return get_or_load(_process, "opencv", configure)


def _preload_cuda_libs():
    """Подгрузить CUDA/cuDNN из pip-пакетов nvidia-* (extra [gpu]), если они есть. Один раз на процесс."""
    global _preloaded
    if not _preloaded:
        get_or_load(_process, "cuda", _preload)
        _preloaded = True


def _wheel_paths(windows):
    """Known CUDA 12/13 pip layouts when ORT no longer exports its private list."""
    version = str(getattr(ort, "cuda_version", "")).split(".")[0]
    if version not in ("12", "13") or not callable(getattr(ort, "preload_dlls", None)):
        return
    fft = "11" if version == "12" else "12"
    if windows:
        # The supported Windows CUDA target is x64.
        for component, name in (("cublas", f"cublasLt64_{version}"),
                                ("cublas", f"cublas64_{version}"),
                                ("cufft", f"cufft64_{fft}"),
                                ("cuda_runtime", f"cudart64_{version}")):
            folder = ("cu13", "bin", "x86_64") if version == "13" else (component, "bin")
            yield ("nvidia", *folder, name + ".dll")
        for suffix in ("_engines_runtime_compiled", "_engines_precompiled", "_heuristic",
                       "_ops", "_adv", "_graph", "", "_engines_tensor_ir"):
            yield ("nvidia", "cudnn", "bin", f"cudnn{suffix}64_9.dll")
    else:
        for component, name in (("cublas", f"libcublasLt.so.{version}"),
                                ("cublas", f"libcublas.so.{version}"),
                                ("cuda_nvrtc", f"libnvrtc.so.{version}"),
                                ("curand", "libcurand.so.10"),
                                ("cufft", f"libcufft.so.{fft}"),
                                ("cuda_runtime", f"libcudart.so.{version}")):
            yield ("nvidia", "cu13" if version == "13" else component, "lib", name)
        yield ("nvidia", "cudnn", "lib", "libcudnn.so.9")


def _preload_paths(windows):
    import inspect

    helper = getattr(ort, "_get_nvidia_dll_paths", None)
    if callable(helper):
        try:
            inspect.signature(helper).bind(windows)
        except (TypeError, ValueError):
            pass  # Incompatible signature. Do not catch errors inside the helper.
        else:
            paths = helper(windows)
            # A single string would otherwise be unpacked into individual characters.
            if isinstance(paths, (list, tuple)) and paths and all(
                isinstance(row, (list, tuple)) and len(row) >= 2 and row[0] == "nvidia"
                and all(isinstance(v, str) and v not in ("", ".", "..") and Path(v).name == v
                        for v in row)
                for row in paths
            ):
                return paths
    return _wheel_paths(windows)


def _preload():
    import ctypes
    import importlib.util

    # ORT's preload_dlls catches even MemoryError and prints to stdout.
    # Reuse its version-specific library order, then let preflight check
    # actual availability. Never redirect process-wide stdout here.
    if importlib.util.find_spec("nvidia") is None:
        return
    root = Path(ort.__file__).resolve().parent.parent
    for parts in _preload_paths(sys.platform == "win32"):
        path = root.joinpath(*parts)
        try:
            ctypes.CDLL(str(path) if path.is_file() else parts[-1])
        except OSError as exc:
            _load_error("cuda_preload", exc)  # re-raise resource exhaustion


def _warn_cpu_fallback(reason: str):
    with _warning_lock:
        _warn_once(reason)


def _warn_once(reason):
    global _warned
    if not _warned:
        from ._envcheck import ort_gpu_hint
        hint = ort_gpu_hint() or 'For GPU: pip install "occular-ocr[gpu]" (needs an NVIDIA driver).'
        print(f"[occular] gpu=True, but CUDA is unavailable ({reason}). Running on CPU. {hint}", file=sys.stderr)
        _warned = True


class CUDAUnavailableError(RuntimeError):
    """A requested CUDA session could not be created."""


def _load_error(reason, exc):
    if exc.errno == 12 or getattr(exc, "winerror", None) in (8, 14, 1455):
        raise exc
    return f"{reason} ({exc})"


def _cuda_preflight():
    """Reject impossible configurations cheaply. Only an actual session confirms CUDA."""
    import ctypes
    try:
        if sys.platform == "win32":
            # No NVIDIA driver on a typical Windows laptop. Do not load cuDNN
            # or run ORT's platform/torch discovery on this path.
            ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        elif sys.platform.startswith("linux"):
            ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        return _load_error("cuda_driver_unavailable", exc)
    _preload_cuda_libs()
    # A missing dependency can cause ORT to log an error for every session and
    # silently return CPU. Check the provider shipped by the wheel, if present.
    if sys.platform.startswith("linux") or sys.platform == "win32":
        filename = ("onnxruntime_providers_cuda.dll" if sys.platform == "win32"
                    else "libonnxruntime_providers_cuda.so")
        library = Path(ort.__file__).parent / "capi" / filename
        if library.is_file():
            try:
                ctypes.CDLL(str(library))
            except OSError as exc:
                return _load_error("cuda_provider_load_failed", exc)
            # cuDNN is optional for ORT 1.31 itself. DBNet needs it at the
            # very first Conv, after session construction has succeeded.
            try:
                if sys.platform == "win32":
                    ctypes.WinDLL("cudnn64_9.dll")
                else:
                    ctypes.CDLL("libcudnn.so.9")
            except OSError as exc:
                return _load_error("cudnn_unavailable", exc)
    return None


def cuda_unavailable_reason():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "visible").strip() in ("", "-1"):
        return "cuda_devices_hidden"
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return "cuda_provider_missing"
    # Share simultaneous cold starts. Never retain a negative result.
    return get_or_load(_process, ("cuda_ready", os.getpid()), _cuda_preflight,
                       keep=lambda reason: reason is None)


class DeviceChoice:
    """Resolve once per pipeline. Only first-session unavailability permits fallback."""

    def __init__(self, gpu, strict_gpu, *, cpu_only=None):
        from .settings import validate_gpu
        validate_gpu(gpu, strict_gpu)
        self.request = gpu
        self.strict = strict_gpu
        self.reason = None
        self.gpu = gpu is not False
        self.confirmed = False
        if self.gpu:
            reason = cpu_only or cuda_unavailable_reason()
            if reason:
                self._cpu(reason)

    def _cpu(self, reason):
        if self.strict:
            raise CUDAUnavailableError(f"CUDAExecutionProvider unavailable: {reason}")
        self.gpu = False
        self.reason = reason
        if self.request is True:
            _warn_cpu_fallback(reason)

    def first(self, build):
        """build takes a bool. A CUDA build must require an active provider."""
        if not self.gpu or self.confirmed:
            return build(self.gpu)
        try:
            model = build(True)
        except CUDAUnavailableError as exc:
            if self.strict:
                raise
            self._cpu(str(exc))
            return build(False)
        self.confirmed = True
        return model


def resolve_providers(gpu: bool = False, strict_gpu: bool = False):
    """Список провайдеров: ['CPUExecutionProvider'] или CUDA + CPU-фолбэк для неподдержанных операций."""
    if type(gpu) is not bool:
        raise ValueError("Expected a resolved boolean gpu")
    if strict_gpu and not gpu:
        raise ValueError('strict_gpu=True requires gpu=True')
    if not gpu:
        return ['CPUExecutionProvider']
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        if strict_gpu:
            raise CUDAUnavailableError("CUDAExecutionProvider is missing from onnxruntime")
        _warn_cpu_fallback("the installed onnxruntime has no CUDAExecutionProvider")
        return ['CPUExecutionProvider']
    _preload_cuda_libs()
    # TF32 выключен: иначе GPU расходится с CPU (UVDoc: 3,9 % пикселей против 0,02 %), а occular
    # обещает одинаковый результат на CPU и GPU. Цена — ~1,3× ко времени на Ampere+.
    # cudnn_conv_algo_search=HEURISTIC: EXHAUSTIVE заново перебирает алгоритмы на КАЖДУЮ новую форму входа
    # (у распознавателя ширина строки всякий раз своя), а DEFAULT на большинстве моделей уходит в медленный
    # фолбэк (svtr_lcnet ×2, детектор ×1,5). HEURISTIC — лучший или почти лучший на всех шести моделях.
    # Limit spare capacity in separate CUDA arenas for detection, layout
    # and recognition. Keep the arena itself enabled for subsequent runs.
    cuda_options = {
        "use_tf32": "0",
        "cudnn_conv_algo_search": "HEURISTIC",
        "arena_extend_strategy": "kSameAsRequested",
    }
    return [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]


# Арена памяти CPU у ONNX Runtime растёт до пика входа и назад не отдаёт: у нас размеры входов всё время
# разные (страницы, ширина строк), и процесс после нескольких страниц держит ~1.6 ГБ вместо ~0.65.
# Без арены время страницы +4 % (1 поток) … +9 % (8 потоков). Выключаем там, где память умножается
# на число процессов, — в воркерах occular.parallel; в обычном процессе арена остаётся (скорость).
LOW_MEMORY = False


def initial_session(factory, path, threads, gpu, strict_gpu):
    """Standalone public models share the same selection as OCRPipeline."""
    choice = DeviceChoice(gpu, strict_gpu)
    return choice.first(lambda cuda: factory(path, threads, cuda, cuda))


class _NoRetrySession(ort.InferenceSession):
    # Older ORT versions accept **kwargs but ignore enable_fallback during
    # construction. Disable the retry before the provider is initialized.
    def _create_inference_session(self, *args, **kwargs):
        self.disable_fallback()
        return super()._create_inference_session(*args, **kwargs)


def make_session(path, num_threads: int = 4, gpu: bool = False,
                 strict_gpu: bool = False, *, mc2: bool = False) -> "ort.InferenceSession":
    """InferenceSession для файла модели. При gpu=True проверяет, что CUDA реально поднялась
    (onnxruntime-gpu перечисляет CUDA в провайдерах даже без библиотек CUDA и молча уходит на CPU)."""
    so = ort.SessionOptions()
    if LOW_MEMORY or (mc2 and not gpu):
        so.enable_cpu_mem_arena = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, int(num_threads))
    so.inter_op_num_threads = 1
    providers = resolve_providers(gpu, strict_gpu)
    if mc2 and gpu and isinstance(providers[0], tuple):
        # MC2 varies the sequence length on every step. Reusing a memory
        # pattern across changing batch sizes can exhaust the CUDA arena.
        so.enable_mem_pattern = False
        providers[0][1].update(cudnn_conv_use_max_workspace="0",
                               gpu_mem_limit=str(3 * 1024**3))
    if providers == ['CPUExecutionProvider']:
        return ort.InferenceSession(str(path), sess_options=so, providers=providers, enable_fallback=False)
    # Avoid changing the process-wide ORT logger in concurrent constructors.
    so.log_severity_level = 3
    factory = (_NoRetrySession if hasattr(ort.InferenceSession, "_create_inference_session")
               else ort.InferenceSession)
    try:
        sess = factory(str(path), sess_options=so, providers=providers, enable_fallback=False)
    except (RuntimeError, ort.capi.onnxruntime_pybind11_state.Fail) as exc:
        # Driver errors can surface as ORT Fail instead of an inactive EP.
        # Match only initialization statuses, never arbitrary mentions of CUDA.
        import re
        if re.search(r"CUDA failure (?:35|100|803|804)\b", str(exc)):
            raise CUDAUnavailableError(str(exc)) from exc
        raise
    if 'CUDAExecutionProvider' not in sess.get_providers():
        from pathlib import Path
        reason = f"{Path(path).name}: no active CUDA provider. Check driver, CUDA and cuDNN"
        if strict_gpu:
            raise CUDAUnavailableError(reason)
        _warn_cpu_fallback(reason)
    else:
        sess.disable_fallback()
    return sess


def session_on_gpu(sess) -> bool:
    return 'CUDAExecutionProvider' in sess.get_providers()


def active_sessions(pipeline) -> dict:
    """Inspect only initialized models. Do not trigger lazy loads."""
    rec = getattr(pipeline, "recognizer", None)
    router = getattr(rec, "_router", None)
    models = {}
    for key, obj in (("detector", getattr(pipeline, "detector", None)), ("recognizer", rec),
                     ("recognizer.ru", getattr(router, "_ru_rec", None)),
                     ("recognizer.cyr", getattr(router, "_cyr_rec", None)),
                     ("layout", getattr(pipeline, "_layout", None)),
                     ("order", getattr(pipeline, "_block_order", None)),
                     ("orientation", getattr(pipeline, "_orient", None)),
                     ("unwarp", getattr(pipeline, "_unwarp", None))):
        if getattr(obj, "session", None) is not None:
            models[key] = obj.session
    tables = getattr(pipeline, "_tables", None)
    for key in ("det", "main", "merge", "merge_cpu"):
        sess = getattr(tables, "_" + key, None)
        if sess is not None and (key != "merge_cpu" or sess is not models.get("table.merge")):
            models["table." + key] = sess
    return models


def runtime_info(pipeline) -> dict:
    """Inspect already-created sessions only, including the router's lazy models."""
    from ._envcheck import _installed, _ORT
    from ._decoder_backend import decoder_info
    rec = pipeline.recognizer
    models = active_sessions(pipeline)
    request = getattr(pipeline, "requested_gpu", pipeline.gpu)
    devices = {"cuda" if session_on_gpu(s) else "cpu" for s in models.values()}
    active = "mixed" if len(devices) > 1 else next(iter(devices), "unknown")
    return {
        "requested_device": "auto" if request == "auto" else ("cuda" if request else "cpu"),
        "selected_device": "cuda" if pipeline.gpu else "cpu",
        "active_device": active,
        "fallback_reason": getattr(pipeline, "fallback_reason", None),
        "decoder": decoder_info(rec),
        "version": ort.__version__, "distributions": dict(_installed(_ORT)),
        "available": ort.get_available_providers(),
        "gpu_requested": request is True or pipeline.gpu, "strict_gpu": pipeline.strict_gpu,
        "sessions": {name: {"providers": s.get_providers(),
                            "cuda": session_on_gpu(s),
                            "options": s.get_provider_options().get("CUDAExecutionProvider", {})}
                     for name, s in models.items()},
    }


def check_inference_error(exc):
    """Never turn backend failures or memory exhaustion into a successful empty line."""
    from ._decoder_backend import DecoderError
    if (isinstance(exc, (MemoryError, CUDAUnavailableError, DecoderError))
            or type(exc).__module__.startswith("onnxruntime.")
            or (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())):
        raise exc


def shared_session(path, num_threads, gpu, strict_gpu=False):
    """Reuse a live session for identical models, without keeping its arena alive."""
    model = Path(path).resolve()
    if not model.is_file():
        return make_session(path, num_threads, gpu, strict_gpu)
    stat = model.stat()
    key = (model, stat.st_size, stat.st_mtime_ns, num_threads, gpu, strict_gpu, LOW_MEMORY)
    return get_or_load(_shared, key, lambda: make_session(path, num_threads, gpu, strict_gpu),
                       keep=lambda s: not gpu or session_on_gpu(s))


def layout_session(path, num_threads, gpu, strict_gpu):
    """Keep two default GPU layout sessions across short-lived pipelines."""
    if not gpu:
        return shared_session(path, num_threads, gpu, strict_gpu)
    model = Path(path).resolve()
    stat = model.stat()
    key = (model, stat.st_size, stat.st_mtime_ns, num_threads, strict_gpu, LOW_MEMORY)
    return get_or_load(_layout_cache, key,
                       lambda: make_session(model, num_threads, gpu, strict_gpu),
                       limit=2, keep=session_on_gpu)
