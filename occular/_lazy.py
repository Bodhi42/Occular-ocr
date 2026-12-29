"""One builder per cache/key. No lock held during construction or inference."""
from concurrent.futures import Future
from threading import Lock, get_ident

_lock = Lock()
_pending = {}
# A thread can own nested builds, but can wait on only one other thread.
_waiting = {}
_missing = object()


def get_or_load(cache, key, build, *, limit=None, keep=None, unset=_missing):
    """Publish complete values only. Current waiters share failures, later calls retry."""
    token = (id(cache), key)
    thread = get_ident()
    with _lock:
        value = cache.get(key, unset)
        if value is not unset:
            return value
        pending = _pending.get(token)
        if pending is None:
            future = Future()
            _pending[token] = (thread, future)
        else:
            owner, future = pending
            if owner == thread:
                raise RuntimeError("Recursive model initialization")
            # Check and insert atomically. A completed Future is no longer a
            # dependency, even before its waiter has been scheduled to wake up.
            cursor = owner
            while cursor in _waiting:
                cursor, dependency = _waiting[cursor]
                if dependency.done():
                    break
                if cursor == thread:
                    raise RuntimeError("Cross-thread model initialization cycle")
            _waiting[thread] = pending
    if pending is not None:
        try:
            return future.result()
        finally:
            with _lock:
                del _waiting[thread]

    try:
        value = build()
        if keep is None or keep(value):
            with _lock:
                if limit and len(cache) >= limit:
                    # Keep a reference until after leaving the lock. Destructors
                    # may release large ORT arenas or run custom Python code.
                    evicted = cache.pop(next(iter(cache)))
                cache[key] = value
    except BaseException as exc:
        future.set_exception(exc)
        raise
    else:
        future.set_result(value)
        return value
    finally:
        with _lock:
            del _pending[token]


def lazy_attr(obj, key, build):
    value = getattr(obj, key, None)
    if value is not None:
        return value
    return get_or_load(vars(obj), key, build, unset=None)
