"""Direct PyO3 boundary checks in a disposable interpreter."""

from pathlib import Path
import json
import tempfile
import numpy as np
from occular._decoder_backend import native_module

rs = native_module("rust")

with tempfile.TemporaryDirectory() as t:
    d = Path(t)
    f = d / "small.npz"
    u = d / "empty.txt"
    u.write_text("")
    a = {
        k + str(n): np.zeros(1, dtype=dtype)
        for k, dtype in [("k", "u8"), ("lp", "f4"), ("bo", "f4")]
        for n in range(1, 5)
    }
    np.savez(f, **a)

    def new(**kw):
        return rs.Decoder.from_npz(["", "A"], str(f), str(u), **kw)

    model = new()
    res = {}

    def probe(name, fn):
        try:
            fn()
        except (
            BaseException
        ) as exc:  # report PyO3 panic separately in this subprocess only
            res[name] = type(exc).__name__
        else:
            res[name] = "accepted"

    for name, x in [
        ("nan", np.nan),
        ("inf", np.inf),
        ("negative_inf", -np.inf),
        ("classes", 0),
    ]:
        bad = np.full((2, 3 if name == "classes" else 2), x, dtype="f4")
        for method in ("decode", "decode_topk", "decode_batch", "decode_batch_greedy"):
            probe(
                name + "_" + method,
                lambda: getattr(model, method)([bad] if "batch" in method else bad),
            )
    for kw in [
        dict(beam_width=0),
        dict(alpha=float("nan")),
        dict(token_min_logp=np.inf),
    ]:
        probe(next(iter(kw)), lambda: new(**kw))
    probe("empty", lambda: model.decode(np.empty((0, 2), "f4")))
    probe("batch_empty", lambda: model.decode_batch([]))
    x = np.asfortranarray(np.array([[0, 20], [0, 20], [20, 0]], "f4"))
    res["fortran"] = model.decode_batch([x])[0] == model.decode(x)
    np.savez(d / "bad.npz", **dict(a, lp1=np.array([np.nan], dtype="f4")))
    f = d / "bad.npz"
    probe("corrupt_lm", new)
    for cut in [1, 18, 30, 100]:
        f = d / f"truncated{cut}.npz"
        f.write_bytes((d / "small.npz").read_bytes()[:-cut])
        probe(f"truncated_{cut}", new)
    f = d / "wrong_shape.npz"
    np.savez(f, **dict(a, k1=np.zeros((1, 1), dtype="u8")))
    probe("wrong_shape", new)
    # Release the live NPZ mapping before TemporaryDirectory unlinks its files.
    del model
    print(json.dumps(res))
