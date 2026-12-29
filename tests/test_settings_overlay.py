import pytest

import occular
from occular import OCRPipeline, Settings


def test_explicit_options_win(monkeypatch):
    monkeypatch.setattr(occular, "_OCRPipelineBase", lambda **opts: opts)
    s = Settings(orientation=True, languages=["uk"], tables=True, decoder="python",
                 num_threads=2, gpu=True, strict_gpu=True)
    p = OCRPipeline(s, gpu=False, strict_gpu=False, decoder="auto", languages=None,
                    deskew=False, orientation=False, num_threads=None)
    opts = p._pipeline
    assert opts["gpu"] is False and not opts["strict_gpu"]
    assert not opts["deskew"] and not opts["orientation"]
    assert opts["tables"] and opts["num_threads"] is None
    assert opts["recognizer_kwargs"] is None
    assert OCRPipeline(settings=s, gpu="auto").settings.gpu == "auto"
    assert OCRPipeline(s).settings == s
    assert s.orientation and s.languages == ["uk"] and s.gpu and s.strict_gpu
    assert OCRPipeline(Settings(), gpu=False).settings.gpu is False
    assert OCRPipeline(Settings(), strict_gpu=True).settings.strict_gpu
    assert "decoder" in str(s) and "python" in str(s)
    with pytest.raises(ValueError):
        OCRPipeline(s, gpu=False)
    with pytest.raises(ValueError):
        OCRPipeline(s, gpu=1)
    with pytest.raises(TypeError):
        OCRPipeline(s, workers=1)


def test_unwarp_budget(monkeypatch):
    import occular.unwarp_uvdoc as uv
    from occular.pipeline import OCRPipeline as Base
    monkeypatch.setattr(uv, "UVDocUnwarper", lambda **opts: opts)
    p = Base.__new__(Base)
    p.gpu, p.num_threads, p._unwarp, p._unwarp_model = False, 2, None, "local"
    p._ensure_unwarp()
    assert p._unwarp["num_threads"] == 2
