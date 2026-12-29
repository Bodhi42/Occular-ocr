"""Exercise arbitration independently of CUDA. The backend sees original widths."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from occular import orientation_resolve as orient
from occular.recognizer_onnx import CRNNRecognizerONNX


def horizontal(x, width=15):
    return SimpleNamespace(
        local_angle_deg=0, aspect_ratio=3, bbox_xyxy=(x, 0, x + width, 6)
    )


class Scorer:
    input_width = staticmethod(CRNNRecognizerONNX.input_width)

    def __init__(self):
        self.rounds = []

    @staticmethod
    def recognize(crop, quads):
        if crop[0, 0, 0] == 1:
            return [("124", 0.4)]
        if crop[0, 0, 0] == 2:
            return [("rotated", 0.96)]
        if crop[0, 0, 0] == 4:
            return [("stack", 0.99)]
        return [("ok", 0.65)]

    def score_crops(self, crops):
        self.rounds.append(len(crops))
        return [orient._score_crop(self, crop) for crop in crops]


def test_arbitration_rounds_and_order(monkeypatch):
    page = np.zeros((6, 95, 3), dtype=np.uint8)
    page[:, 0] = 1
    page[:, 14] = 2
    regions = [
        horizontal(0),
        horizontal(18),
        horizontal(35, 17),
        horizontal(53),
        horizontal(72),
    ]
    regions[3].local_angle_deg = 90
    regions[3].aspect_ratio = 1.2
    monkeypatch.setattr(orient, "oriented_crop", orient._axial_crop)
    monkeypatch.setattr(
        orient,
        "unstack_vertical_text",
        lambda crop: SimpleNamespace(ok=True, image=np.full_like(crop, 4)),
    )
    scorer = Scorer()
    expected = [orient.resolve_region(page, r, scorer) for r in copy.deepcopy(regions)]
    out = orient.resolve_regions(page, regions, scorer)
    assert out == expected
    assert out[0].orientation_deg == 180
    assert out[3].layout_type == "vertical_stack"
    assert out[3].orientation_deg is None
    assert scorer.rounds[-2:] == [2, 1]


def test_exact_width_preserves_lengths_and_empty_crops():
    r = CRNNRecognizerONNX.__new__(CRNNRecognizerONNX)
    r.lm = False
    batches = []

    def infer(batch):
        batches.append(batch.shape)
        return batch[:, 0, :1, :]

    r._infer = infer
    r._ctc_decode = lambda x: (str(x.shape[-1]), 0.75)
    sizes = [31, 29, 31, 0, 3, 1200, 850] + [60] * 37
    crops = [np.zeros((48, w, 3), np.uint8) for w in sizes]
    out = r.score_crops(crops)
    assert [x[0] for x in out] == [str(min(640, w)) if w >= 4 else "" for w in sizes]
    assert max(x[0] for x in batches) == 16
    assert len(batches) == 6


def test_many_regions_and_empty():
    page = np.zeros((6, 20, 3), np.uint8)
    scorer = Scorer()
    assert orient.resolve_regions(page, [], scorer) == []
    results = orient.resolve_regions(page, [horizontal(0) for _ in range(257)], scorer)
    assert [v.text for v in results] == ["ok"] * 257
    assert max(scorer.rounds) <= 128


def test_batch_oom_escapes():
    class Broken(Scorer):
        def score_crops(self, crops):
            raise MemoryError("simulated")

    with pytest.raises(MemoryError):
        orient.resolve_regions(
            np.ones((6, 20, 3), np.uint8), [horizontal(0), horizontal(0)], Broken()
        )
