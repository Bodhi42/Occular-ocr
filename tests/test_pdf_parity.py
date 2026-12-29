"""A rendered PDF page must use the same transforms and coordinate frame as an image."""
from types import SimpleNamespace

import numpy as np
import pytest

from occular import parallel, pipeline


@pytest.mark.parametrize("mode", [False, True, "always"])
@pytest.mark.parametrize("deskew", [True, False])
@pytest.mark.parametrize("orient", [True, False])
def test_pdf_raster_pipeline(monkeypatch, tmp_path, mode, deskew, orient):
    fitz = pipeline.pymupdf()
    path = tmp_path / "pages.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=120, height=100)
        page.set_rotation(90)
        doc.save(path)

    p = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    p.tables = True
    p.deskew = deskew
    p.orientation = orient
    p.reading_order = False
    p._unwarp_model, p._unwarp_always = pipeline._unwarp_mode(mode)
    calls = []

    def deskewed(x):
        calls.append("deskew")
        return x, 0

    def corrected(x):
        assert x.shape == (120, 100, 3)  # /Rotate applied once by the renderer
        calls.append("orientation")
        return np.rot90(x), 90, 1.0

    def dewarp(x):
        calls.append("unwarp")
        return np.zeros_like(x)

    def recognize(x):
        calls.append("ocr")
        return [{"text": str(x[0, 0, 0])}]

    def tables(image, lines):
        calls.append("tables")
        assert lines[0]["text"] == str(image[0, 0, 0])
        return lines, [list(image.shape)]

    monkeypatch.setattr("occular.deskew.deskew_image", deskewed)
    monkeypatch.setattr(parallel, "_PIPE", p)
    p._orient = SimpleNamespace(correct=corrected)
    p._unwarp = SimpleNamespace(unwarp=dewarp)
    p._ocr_whole = recognize
    p._find_tables = tables
    p._use_dewarp = lambda original, candidate: False
    transforms = ["deskew"] * int(deskew) + ["orientation"] * int(orient)
    transforms += ["ocr"] * int(mode is True) + ["unwarp"] * int(bool(mode))
    expected = transforms + ["ocr", "tables"]
    for route in (
        lambda: p.process_pdf(path, workers=1, dpi=72, force_ocr=True)[0],
        lambda: p._render_and_ocr_page(str(path), 0, 72),
        lambda: parallel._run_task_inner(("pdf", str(path), 0, 72, True)),
    ):
        calls.clear()
        page = route()
        assert calls == expected
        assert page == {"page": 1, "method": "ocr",
                        "results": [{"text": "0" if mode == "always" else "255"}],
                        "tables": [[100, 120, 3] if orient else [120, 100, 3]]}


def test_text_layer_bypasses_corrections_and_force_propagates_errors(tmp_path, monkeypatch):
    fitz = pipeline.pymupdf()
    path = tmp_path / "text.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((75, 75), "Native text")
        doc.save(path)
    p = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    p.orientation = True
    p.tables = p.deskew = p.reading_order = False

    def fail(x):
        raise RuntimeError("orientation failed")

    p._orient = SimpleNamespace(correct=fail)
    p._ocr_whole = lambda img: []
    monkeypatch.setattr(parallel, "_PIPE", p)
    for force in [False, True]:
        for route in (lambda: p.process_pdf(path, workers=1, dpi=72, force_ocr=force)[0],
                      lambda: parallel._run_task_inner(("pdf", str(path), 0, 72, force))):
            if force:
                with pytest.raises(RuntimeError, match="orientation failed"):
                    route()
            else:
                page = route()
                assert page["method"] == "text"
                assert page["results"][0]["text"] == "Native text"
