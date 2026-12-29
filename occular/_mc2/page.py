"""DATA 2 inference. Raw pixel coordinates, no EXIF rotation or language correction."""

import io
import numpy as np
import cv2
from PIL import Image

PAD = 0.12


def crop(page, det, mode):
    x0, y0, x1, y1 = det["bbox"]
    if mode == "rot" and det.get("poly") and len(det["poly"]) >= 3:
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(det["poly"], np.float32))
        if w < h:
            w, h, ang = h, w, ang + 90  # длинная сторона — вдоль строки
        if ang > 45:
            ang -= 180
        if ang < -45:
            ang += 180
    else:
        cx, cy, w, h, ang = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.0
    pad = PAD * h
    hw, hh = w / 2 + pad, h / 2 + pad
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), 1.0)
    M[0, 2] -= cx - hw
    M[1, 2] -= cy - hh
    return (
        M,
        ang,
        pad,
        cv2.warpAffine(
            page,
            M,
            (max(int(round(2 * hw)), 1), max(int(round(2 * hh)), 1)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ),
    )


def png_gray(image):
    # Exact CPU PNG decoder parity with the stored DATA 2 crops. No disk writes.
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Failed to encode crop")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


class Handwriting:
    def __init__(self, reader, detector):
        self.reader = reader
        self.detector = detector

    def detect(self, source):
        if isinstance(source, np.ndarray):
            page = source
            if (
                page.dtype != np.uint8
                or page.ndim != 3
                or page.shape[2] != 3
                or not page.size
            ):
                raise ValueError("Expected nonempty BGR uint8 page")
            image = Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))
        else:
            with Image.open(source) as f:
                image = f.convert("RGB")
            page = cv2.imdecode(
                np.fromfile(source, dtype=np.uint8),
                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
            )
            if page is None or page.shape[:2] != image.size[::-1]:
                raise ValueError("Inconsistent page raster")
        w, h = image.size
        r = min(1, 2048 / max(w, h))
        if r < 1:
            image = image.resize(
                (max(1, round(w * r)), max(1, round(h * r))), Image.Resampling.LANCZOS
            )
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")
        s = min(1.0, 1024 / max(image.size))
        k = 1.0 / s / (image.width / w)
        j = image.resize(
            tuple(max(1, round(x * s)) for x in image.size), Image.Resampling.BILINEAR
        )
        x = np.ascontiguousarray(
            np.asarray(j).transpose(2, 0, 1), dtype=np.float32
        ) * np.float32(1 / 255.0)
        # Proposal counts change between pages. Release the detector's large
        # transient CUDA workspaces without unloading the model or its weights.
        options = None
        if "CUDAExecutionProvider" in self.detector.get_providers():
            from onnxruntime import RunOptions
            options = RunOptions()
            options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        out = dict(
            zip(("boxes", "scores", "masks"), self.detector.run(None, {"page": x}, options))
        )
        if (
            out["boxes"].ndim != 2
            or out["boxes"].shape[1] != 4
            or out["scores"].ndim != 1
            or out["masks"].ndim != 4
            or out["masks"].shape[1] != 1
            or not (len(out["boxes"]) == len(out["scores"]) == len(out["masks"]))
        ):
            raise RuntimeError("Inconsistent Mask R-CNN output")
        if not all(np.isfinite(out[k]).all() for k in ("boxes", "scores", "masks")):
            raise RuntimeError("Non-finite Mask R-CNN output")
        records = []
        for idx, (b, score, mk) in enumerate(
            zip(out["boxes"].tolist(), out["scores"].tolist(), out["masks"][:, 0])
        ):
            if score < 0.5:
                continue
            box = np.asarray(b, dtype=np.float32)
            center = (box[:2] + box[2:]) * 0.5
            radius = (box[2:] - box[:2]) * 0.5 * ((mk.shape[0] + 2) / mk.shape[0])
            x0, y0 = (center - radius).astype(np.int64)
            x1, y1 = (center + radius).astype(np.int64)
            m = cv2.resize(
                np.pad(mk, 1),
                (max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)),
                interpolation=cv2.INTER_LINEAR,
            )
            ys, xs = np.nonzero(m > 0.5)
            xs = xs + x0
            ys = ys + y0
            keep = (xs >= 0) & (xs < j.width) & (ys >= 0) & (ys < j.height)
            xs, ys = xs[keep], ys[keep]
            poly = (
                (
                    cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32)).reshape(
                        -1, 2
                    )
                    * k
                ).tolist()
                if len(xs) >= 3
                else None
            )
            d = dict(
                raw_index=idx,
                score=score,
                bbox=[v * k for v in b],
                poly=poly if poly and len(poly) >= 3 else None,
            )
            M, ang, pad, c = crop(page, d, "rot")
            a, b = c.shape[:2]
            inv = cv2.invertAffineTransform(M)
            q = np.array([[0, 0], [b, 0], [b, a], [0, a]], float)
            fp = q @ inv[:, :2].T + inv[:, 2]
            d.update(
                angle=ang,
                pad=pad,
                wh=[b, a],
                M=M.tolist(),
                inverse=inv.tolist(),
                footprint=fp.tolist(),
            )
            records.append((d, c))
        return sorted(
            records,
            key=lambda z: ((z[0]["bbox"][1] + z[0]["bbox"][3]) / 2, z[0]["bbox"][0]),
        )

    def recognize(self, records, batch_size=8):
        texts = self.reader.read([png_gray(c) for _, c in records], batch_size)
        if len(texts) != len(records):
            raise RuntimeError("MC2 output count mismatch")
        return [dict(d, text=t) for (d, _), t in zip(records, texts)]

    def read_page(self, source, batch_size=8):
        return self.recognize(self.detect(source), batch_size)
