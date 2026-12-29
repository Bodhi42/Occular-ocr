"""Validate model boundaries before indexing, filtering or zipping results."""
import math

import numpy as np


def tensor(name, x, shape, *, integer=False):
    if (not isinstance(x, np.ndarray) or x.ndim != len(shape)
            or any(n is not None and n != s for n, s in zip(shape, x.shape))
            or x.dtype.kind not in ("iu" if integer else "f")):
        raise ValueError(f"Invalid {name}: expected {shape}, got {getattr(x, 'shape', None)}")
    if not integer and not np.isfinite(x).all():
        raise ValueError(f"Expected finite {name}")
    return x


def detections(labels, boxes, scores):
    tensor("detection boxes", boxes, (1, None, 4))
    tensor("detection labels", labels, boxes.shape[:2], integer=True)
    tensor("detection scores", scores, boxes.shape[:2])


def aligned(name, rows, count):
    if len(rows) != count:
        raise ValueError(f"{name}: expected {count} results, got {len(rows)}")
    return rows


def recognized(rows, count):
    for text, confidence in aligned("recognizer", rows, count):
        if not isinstance(text, str) or not math.isfinite(confidence):
            raise ValueError("Invalid recognizer text or confidence")
    return rows
