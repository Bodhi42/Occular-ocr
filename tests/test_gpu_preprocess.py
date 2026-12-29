import numpy as np
import cv2
import pytest
from occular.dbnet_detector_onnx import DBNetDetectorONNX, MEAN, STD, VAL


@pytest.mark.parametrize(
    "shape", [(197, 112), (20, 273), (258, 258), (1, 1), (48, 640)]
)
def test_original_tensor_exact(shape):
    image = np.random.default_rng(4).integers(0, 256, shape + (3,), dtype=np.uint8)
    tensor, scale = DBNetDetectorONNX._preprocess(None, image)
    h, w = shape
    assert scale == VAL / max(h, w)
    x = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    expected = np.full((VAL, VAL, 3), 255, np.uint8)
    expected[: x.shape[0], : x.shape[1]] = x
    expected = ((expected.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    np.testing.assert_array_equal(tensor[0], expected)
    assert tensor.flags.c_contiguous


def test_dbnet_does_not_build_opencv_channel_tuple(monkeypatch):
    """CPython 3.12 + OpenCV 4.11: a concurrent heap snapshot can break split()."""
    def unsafe(*args):
        raise SystemError("tupleobject.c:116: bad argument to internal function")

    monkeypatch.setattr(cv2, "split", unsafe)
    row = np.arange(256, dtype=np.uint8)
    image = np.tile(np.stack([row, row[::-1], row ^ 0x55], axis=-1), (2, 5, 1))
    result, scale = DBNetDetectorONNX._preprocess(None, image)
    assert scale == 1
    expected = ((image.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    np.testing.assert_array_equal(result[0, :, :2, :], expected)
