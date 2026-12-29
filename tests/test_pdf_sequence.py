import pytest

from occular.pipeline import OCRPipeline, pymupdf


@pytest.mark.parametrize("reading_order", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_text_sequence_and_mixed_pages(tmp_path, reading_order, workers):
    pdf = tmp_path / "mixed.pdf"
    with pymupdf().open() as doc:
        page = doc.new_page()
        page.insert_text((30, 40), "701")
        doc.new_page()
        doc.new_page().insert_text((30, 40), "703")
        doc.save(pdf)
    p = OCRPipeline.__new__(OCRPipeline)
    p.tables, p.gpu, p.reading_order = False, False, reading_order
    p._recognize_raster = lambda image: [{"text": "702"}]
    pages = p.process_pdf(pdf, workers=workers, dpi=72)
    assert [(x["page"], x["method"], x["results"][0]["text"]) for x in pages] == [
        (1, "text", "701"), (2, "ocr", "702"), (3, "text", "703")]
    with pymupdf().open() as doc:
        page = doc.new_page()
        for i, xy in enumerate([(300, 200), (300, 300), (30, 40), (30, 100)]):
            page.insert_text(xy, str(901 + i))
        lines = p._extract_text_from_page(page, 0)["results"]
        assert [r["text"] for r in lines] == ["901", "902", "903", "904"]
