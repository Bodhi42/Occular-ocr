"""Verify document lifetime and page equivalence in the single-worker path."""
from types import SimpleNamespace

import pytest

from occular import pipeline


@pytest.mark.parametrize("fail_at", [None, 1])
def test_sequential_pdf_owns_one_document(monkeypatch, tmp_path, fail_at):
    fitz = pipeline.pymupdf()
    path = tmp_path / "pages.pdf"
    with fitz.open() as doc:
        for i in range(4):
            page = doc.new_page(width=140, height=120)
            page.insert_text((12, 28), f"Page {i}")
        doc.save(path)
    with fitz.open(path) as original:
        expected = [p.get_pixmap(matrix=fitz.Matrix(2, 2)).samples for p in original]
    opened = []

    def record(*args):
        doc = fitz.open(*args)
        opened.append(doc)
        return doc

    monkeypatch.setattr(pipeline, "pymupdf", lambda: SimpleNamespace(open=record, Matrix=fitz.Matrix))
    pipe = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)

    def observe(image, index):
        assert image.tobytes() == expected[index]
        if index == fail_at:
            raise RuntimeError("inference failed")
        return index

    pipe._ocr_image = observe
    if fail_at is None:
        assert pipe.process_pdf(path, dpi=144, workers=1, force_ocr=True) == list(range(4))
    else:
        with pytest.raises(RuntimeError, match="inference failed"):
            pipe.process_pdf(path, dpi=144, workers=1, force_ocr=True)
    assert len(opened) == 1
    assert opened[0].is_closed


def test_document_closed_when_classification_fails(monkeypatch, tmp_path):
    path = tmp_path / "sample.pdf"
    path.touch()
    closed = []

    class Document:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            raise ValueError("bad page")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(pipeline, "pymupdf", lambda: SimpleNamespace(open=lambda _: Document()))
    pipe = pipeline.OCRPipeline.__new__(pipeline.OCRPipeline)
    with pytest.raises(ValueError, match="bad page"):
        pipe.process_pdf(path, workers=1)
    assert closed == [True]
