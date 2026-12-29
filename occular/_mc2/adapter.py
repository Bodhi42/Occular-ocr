"""Optional MC2 line reader. Load only trusted, verified, local model bundles."""

from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import json
import os

import unicodedata as _ud

SPACE_CLASS = "\t\n\r\f\v \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000\u200b"


def normalize(s: str) -> str:
    """NFC + все пробельные последовательности -> один U+0020 + strip. Регистр/ё/пунктуация целы."""
    if s is None:
        return ""
    s = _ud.normalize("NFC", str(s))
    out, prev_sp = [], False
    for ch in s:
        if ch in SPACE_CLASS:
            if not prev_sp:
                out.append(" ")
            prev_sp = True
        else:
            out.append(ch)
            prev_sp = False
    return "".join(out).strip()


def decode(ids, chars):
    return [
        normalize(
            "".join(chars[i - 4] if i >= 4 else "�" if i == 3 else "" for i in row[1:])
        )
        for row in ids
    ]


def _rgb(item):

    if isinstance(item, (str, os.PathLike)):
        gray = cv2.imdecode(np.fromfile(item, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Cannot read line image")
    elif isinstance(item, np.ndarray) and item.dtype == np.uint8 and item.size:
        if item.ndim == 2:
            gray = item
        elif item.ndim == 3 and item.shape[-1] == 3:
            gray = cv2.cvtColor(item, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("Expected a grayscale or BGR line crop")
    else:
        raise TypeError("Expected a path or a nonempty uint8 image")
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def pixels(items):
    rgb = [
        np.asarray(
            Image.fromarray(_rgb(x)).resize((864, 256), Image.Resampling.BILINEAR)
        )
        for x in items
    ]
    a = (np.stack(rgb).astype(np.float64) * (1 / 255.0)).astype("f")
    return np.ascontiguousarray(((a - 0.5) / 0.5).transpose(0, 3, 1, 2))


class MC2Reader:
    """Keep attention tensors on the execution device between decoder steps."""

    def __init__(self, folder, enc, step):
        self.chars = json.loads(
            (Path(folder) / "alphabet.json").read_text(encoding="utf8")
        )
        if not self.chars or len(set(self.chars)) != len(self.chars):
            raise ValueError("Invalid MC2 alphabet")
        self.enc, self.step = enc, step
        self.device = (
            "cuda" if self.enc.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        )
        self.index = int(
            self.enc.get_provider_options()
            .get("CUDAExecutionProvider", {})
            .get("device_id", 0)
        )

    def generate(self, x):
        n = len(x)
        io = self.enc.io_binding()
        io.bind_cpu_input("pixels", x)
        io.bind_output("cross", self.device, self.index)
        self.enc.run_with_iobinding(io)
        (cross,) = io.get_outputs()
        past = ort.OrtValue.ortvalue_from_shape_and_type(
            [24, n, 16, 0, 64], np.float32, self.device, self.index
        )
        ids = np.full((n, 129), 1, np.int64)
        ids[:, 0] = 2
        done = np.zeros(n, bool)
        for i in range(128):
            tok = ids[:, i : i + 1].copy()
            pos = np.where(tok == 1, 1, i + 2).astype("int64")
            b = self.step.io_binding()
            b.bind_cpu_input("token", tok)
            b.bind_cpu_input("position", pos)
            b.bind_ortvalue_input("past", past)
            b.bind_ortvalue_input("cross", cross)
            b.bind_output("logits", "cpu")
            b.bind_output("present", self.device, self.index)
            self.step.run_with_iobinding(b)
            out, past = b.get_outputs()
            logits = out.numpy()
            if logits.shape != (n, len(self.chars) + 4):
                raise ValueError("Wrong MC2 logits shape")
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite MC2 logits")

            ids[:, i + 1] = np.where(done, 1, logits.argmax(1))
            done |= ids[:, i + 1] == 2
            if done.all():
                break
        return ids[:, : i + 2]

    def read(self, crops, batch_size=8):
        # Larger requests are split at the largest validated attention batch.
        batch_size = min(batch_size, 8)
        return [
            line
            for start in range(0, len(crops), batch_size)
            for line in decode(
                self.generate(pixels(crops[start : start + batch_size])), self.chars
            )
        ]
