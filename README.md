<div align="center">

# Occular-OCR

## 📖 [Read the Wiki](https://github.com/Bodhi42/Occular-ocr/wiki) · [Вики на русском](https://github.com/Bodhi42/Occular-ocr/wiki/Home-RU)

**Russian document OCR for images and PDFs**

[![Version: 0.6.1](https://img.shields.io/badge/version-0.6.1-2f5ff0.svg)](https://github.com/Bodhi42/Occular-ocr/blob/main/CHANGELOG.md)
[![Code License: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-2f5ff0.svg)](https://github.com/Bodhi42/Occular-ocr/blob/main/LICENSE)
[![Weights: OpenRAIL-M](https://img.shields.io/badge/Weights-AI%20Pubs%20OpenRAIL--M-e0533a.svg)](https://github.com/Bodhi42/Occular-ocr/blob/main/WEIGHTS_LICENSE.md)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-16181d.svg)](#installation)
[![pip install](https://img.shields.io/badge/install-pip-0f9d58.svg)](#installation)

<sub>🇬🇧 **English** &nbsp;·&nbsp; <a href="#русская-версия">🇷🇺 Русский</a></sub>

</div>

Occular-OCR reads Russian and English documents, including receipts, forms and multi-column scans.
It combines DBNet line detection with SVTR recognition and a language model. Install with
`pip install occular-ocr` and call `ocr("document.jpg")`. A GPU is optional.

[Quick start](#quick-start) · [Handwriting (Experimental)](#handwriting-experimental) · [Command line](#command-line)

---

## See it in action

📖 [See it in action — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Home#from-receipt-to-text)

<p align="center">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_passport.png" width="24%" alt="Detected lines on a specimen passport">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_2ndfl.png"    width="24%" alt="Detected lines on a synthetic income certificate">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_book.png"     width="24%" alt="Detected lines on a printed book page">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_schet.png"    width="37%" alt="Detected lines on a synthetic VAT invoice">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_invoice.png"  width="37%" alt="Detected lines on a synthetic payment invoice">
</p>

<p align="center"><sub>Detected text lines on <b>synthetic / specimen / public-domain</b> documents — a passport, a tax certificate, a printed book page, a VAT invoice, a payment invoice.</sub></p>

## Why Occular-OCR

The OpenDocs chart compares character error rates on the same 113 pages.
It records an earlier printed OCR benchmark. It does not measure this release or handwriting.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/benchmark_opendocs_dark.png">
    <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/benchmark_opendocs.png" width="90%" alt="opendocs page-level benchmark — Occular-OCR ranks #1 by character error rate against large vision-language models, Yandex Vision, Surya, Tesseract, RapidOCR and others">
  </picture>
</p>
<p align="center"><sub>Character error rate (per-page mean, capped) on <b>113 real Russian document pages</b>, scored against an independent, per-page ground truth built with Fable. Lower is better.</sub></p>

The pages are a cross-section of everyday Russian paperwork — powers of attorney, bank
statements, invoices and VAT invoices, passports and IDs, contracts, certificates, applications
and receipts. Because every page is a genuine document carrying private individuals' personal
data, **the benchmark itself is not published.**

- **Russian language model.** The default beam decoder uses word context. Use `lm=False` for greedy decoding.
- **Two printed recognizers.** The compact `svtr_lcnet` is the default. Select `recognizer="svtr_t"` for the larger model.
- **Handles sideways pages.** Turn on `orientation=True` and Occular detects a 0/90/180/270°
  rotation and straightens the page before reading it — for phone photos and bulk scans that come
  in rotated. Off by default; it only rotates when it is confident.
- **No decoder build step.** Compatible platform wheels include Rust. The universal wheel uses Python.
- **Automatic device selection.** Occular uses CUDA when available and otherwise runs on CPU.
- **Batteries included.** Images and PDF, folder → `.txt`, tables (Markdown or cell by cell), reading
  order, automatic deskew, and multi-page work spread across CPU workers.

---

## Installation

📖 [Installation — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Getting-started#installation)

```bash
pip install occular-ocr
```

Use a fresh virtual environment. For a compiler-free start, we recommend **64-bit CPython 3.12**.
Model files download from Hugging Face on first use. Compatible wheels include version 0.2.2 of the native Rust decoder.
You do not need a Rust toolchain or a separate decoder package.

| Native wheel | Verified configuration |
|---|---|
| Linux x86_64, manylinux 2.28 (glibc ≥ 2.28) | CPython 3.12 |
| Windows x64 | CPython 3.13 |
| macOS ARM64, Apple Silicon | macOS 15.5, CPython 3.12, CPU |

The package declares Python ≥ 3.8. The `cp38-abi3` tag and macOS 11 deployment target describe
the extension. Dependencies can require a newer OS or Python. On ARM Macs with Python 3.8,
pip needed a source build of PyYAML. The Windows x64 Python wheel and universal wheel use
the Python decoder when no compatible extension is available. Other architectures depend on
third-party wheels. Windows ARM is untested here. To forbid source builds, pass `--only-binary=:all:`
to pip. Installation fails if a required wheel is missing.

On Windows x64, pip installs a pinned `msvc-runtime` for CPython 3.8–3.14.
If the system runtime is missing, import `occular` before ONNX Runtime or PyTorch.
Occular loads verified files by absolute path, without a startup hook. Avoid sharing
a `pip --user` installation between Python versions.

### GPU (optional)

📖 [GPU (optional) — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Performance-and-GPU#have-an-nvidia-gpu)

On Linux x86_64 and Windows x64 with Python ≥ 3.10 the base package uses `onnxruntime-gpu`
without installing CUDA or cuDNN. To get those libraries from pip, use the following command
with a compatible NVIDIA driver. Apple Silicon uses CPU.

```bash
pip install "occular-ocr[gpu]"
```

By default, `gpu="auto"` checks the provider on the first model. An unavailable CUDA installation selects CPU quietly. Use `gpu=False` to skip CUDA or `gpu=True` to warn once on fallback.
TF32 is disabled to reduce numerical differences from CPU inference.

Pass `strict_gpu=True` with the default or `gpu=True` to `OCRPipeline`, `ocr` or `ocr_detailed` to raise an error if
a requested CUDA session cannot start. Call `pipe.runtime_info()` after processing a page to see
the active providers and options for each loaded model. Lazy models appear once used.
A CUDA session can still run individual operations on CPU.

The driver must support the CUDA version used by the installed runtime. A graphics card alone
is insufficient. `strict_gpu=True` conflicts with `gpu=False`. The beam decoder runs on CPU.
A table with only one row or column can also use a dedicated CPU merge session.

```python
from occular import OCRPipeline

pipe = OCRPipeline()
pipe.process_image("document.jpg")
info = pipe.runtime_info()
print(info["requested_device"], info["active_device"], info["fallback_reason"])
print(info["sessions"], info["decoder"]["active"])
```

---

## Quick start

📖 [Quick start — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Getting-started#read-the-sample-image)

Use your own images, PDF and input directory in the examples below.

```python
from occular import ocr

text = ocr("document.jpg")
print(text)

pages = ocr("document.pdf")
print(pages)
```

An image returns a string. A PDF returns a list of strings in page order.

Line-level output with coordinates and confidence:

```python
from occular import ocr_detailed

for line in ocr_detailed("document.png"):
    print(line["text"], round(line["confidence"], 2), line["quad"])
```

A whole folder → text files, from the command line:

```bash
ocr ./scans ./out          # writes ./out/<name>.txt for every image/PDF
```

## Handwriting (Experimental)

The base installation includes MC2 via ONNX Runtime. Handwriting is off by default.
It runs on CPU and has been tested with CUDA on Linux. No PyTorch or additional extra is required.

```python
from occular import ocr, read_handwritten_line, read_handwritten_lines

text = ocr("handwritten.jpg", handwritten=True)
print(text)
line = read_handwritten_line("line.png")
texts = read_handwritten_lines(["line1.png", "line2.png"])
print(line, texts)
```

```bash
ocr handwritten.jpg --handwritten
ocr handwritten.pdf --handwritten --workers 1 --json
```

`handwritten=True` selects the handwriting pipeline for the **entire page**.
It does not separate printed and handwritten regions. Printed text can be lost on mixed pages.
PDF pages are rasterized even with a text layer and processed sequentially. Leave printed-only
options such as `tables`, `orientation`, `unwarp`, `languages` and `decoder` at their defaults.
Some lines may be missed, duplicated or split incorrectly. Generation stops at 128 tokens per line.
Detailed output has a `detection_score` and `confidence=None`.

The first page call downloads about **1.3 GB** of [ONNX resources](https://huggingface.co/Shivin11/occular-ocr/tree/main/handwritten/mc2-r864-e40-onnx-v1/).
Pre-cropped lines need about 1.13 GB and skip the detector. The batch result follows input order.
The loader checks SHA256 and reuses the local cache. Printed OCR never requests these files.

## Configuration

📖 [Configuration — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API#configure-a-reusable-pipeline)

Explicit keywords override individual fields in `OCRPipeline(settings, ...)`. Use the pipeline for `detector` and `unwarp`. The short calls accept a subset. Print the
current defaults at any time:

```python
from occular import Settings
print(Settings())
```

| Setting | Default | What it does |
|---|---|---|
| `num_threads` | `None` | CPU threads per page. `None` → `min(cores, 8)`. For many pages use `workers`. |
| `strict_gpu` | `False` | Require CUDA with `gpu="auto"` or `True`. |
| `decoder` | `"auto"` | Language model decoder. Also accepts `"rust"` and `"python"`. |
| `handwritten` | `False` | Experimental whole-page MC2 mode. |
| `gpu` | `"auto"` | Prefer available CUDA. `False` forces CPU. `True` requests CUDA with a warning on fallback. `strict_gpu=True` requires CUDA and conflicts with `gpu=False`. |
| `orientation` | `False` | Detect a 0/90/180/270° page rotation and straighten it before detection — for phone photos and bulk scans that arrive sideways. Applied only when the model is at least 0.8 confident. |
| `deskew` | `True` | Auto-correct skewed scans (a few degrees) before detection. |
| `unwarp` | `False` | Neural dewarping (UVDoc, ONNX) for curved or photographed pages. `True` → dewarp only when the text then reads better (each page is recognized twice, ~2× time); `"always"` → always dewarp, without the check (hurts flat pages). The model is downloaded on first use. |
| `lm` | `True` | Beam search + language model (best quality). `False` → fast greedy decoding, skips the LM download. |
| `reading_order` | `True` | Reading order by layout regions: multi-column pages are read column by column (see [below](#reading-order)). `False` = plain top to bottom. |
| `tables` | `False` | Find tables and put the recognized lines into their cells; in plain text tables come out as Markdown tables. See [Tables](#tables). |
| `languages` | `None` | Text language(s). `None` → Russian/English. A list of codes (e.g. `["uk"]`) or `"auto"` enables the multilingual model (12 more Cyrillic-script languages). See [Languages](#languages). |
| `detector` | `None` | Explicit detector name. `None` → default. |
| `recognizer` | `None` | Recognizer architecture: `"svtr_lcnet"` (default) or `"svtr_t"` (the larger model). Both run on CPU and GPU. The optional `"svtr_lcnet_wsp"` requires RU/EN and CPU. |

### Full pipeline with every setting

📖 [Full pipeline with every setting — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API#configure-a-reusable-pipeline)

```python
from occular import OCRPipeline, Settings

pipe = OCRPipeline(Settings(
    num_threads=8,        # CPU threads per page (None -> min(cores, 8))
    gpu="auto",           # prefer CUDA when available
    strict_gpu=False,
    decoder="auto",
    handwritten=False,
    languages=None,
    orientation=False,    # detect 0/90/180/270 rotation and straighten the page
    deskew=True,          # auto-correct skewed scans
    unwarp=False,         # dewarp curved/photo pages: True -> only when it reads better, "always" -> always
    lm=True,              # beam + language model; False -> greedy (faster, no LM download)
    reading_order=True,   # reading order by layout regions; False = top to bottom
    tables=False,         # find tables: lines get table/cell keys, text gets Markdown tables
    detector=None,        # None = default detector
    recognizer=None,      # None = svtr_lcnet; "svtr_t" = the larger model
))

result = pipe.process_image("document.png")
# -> [{"quad": [[x, y], ...], "text": "...", "confidence": 0.97}, ...]
```

### PDF: render DPI and parallel workers

📖 [PDF: render DPI and parallel workers — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/PDFs-and-coordinates)

```python
from occular import OCRPipeline

pipe = OCRPipeline()
pages = pipe.process_pdf(
    "document.pdf",
    dpi=300,          # render resolution for scanned PDFs (default 300)
    force_ocr=False,  # True: OCR even PDFs that already have a text layer
    workers=None,     # pages in parallel, as separate processes (None = auto; 1 = sequential)
)
```

With an active CUDA detector, `workers=None` reuses the current pipeline for all pages.
Explicitly requesting multiple processes creates additional CUDA sessions and uses more VRAM.

CPU workers can each hold their own models. Use `workers=1` to limit memory.
Guard multiprocessing entry points in scripts. Occular can fall back to threads
when safe process creation is unavailable.

```python
from occular import OCRPipeline

if __name__ == "__main__":
    pages = OCRPipeline().process_pdf("document.pdf", workers=2)
```

| PDF option | Default | What it does |
|---|---|---|
| `dpi` | `300` | Render resolution for scanned PDFs. Lower to `200` for speed on large batches. |
| `force_ocr` | `False` | OCR even PDFs that already contain a text layer. |
| `workers` | `None` | `None` uses one pipeline on CUDA or up to 16 workers based on CPU cores and free RAM. Use `1` for sequential execution or set a larger worker count. |

### One-liners

📖 [One-liners — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API)

```python
from occular import ocr

ocr("document.png")                 # automatic device selection
ocr("document.png", gpu=True)       # GPU: CUDA via ONNX Runtime (CUDA libs: occular-ocr[gpu])
ocr("document.png", lm=False)             # fast greedy mode, no LM download
ocr("document.png", deskew=False)         # skip deskew
ocr("photo.jpg",    orientation=True)     # straighten a sideways page first
ocr("document.png", recognizer="svtr_t")  # the larger recognizer instead of the default
ocr("document.png", num_threads=2)  # limit CPU threads
```

### Languages

📖 [Languages — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Languages)

By default Occular reads **Russian and English**. Pass `languages=` to switch on the multilingual
model, which adds **12 more Cyrillic-script languages**: Bashkir (`ba`), Belarusian (`be`),
Bulgarian (`bg`), Chuvash (`cv`), Kazakh (`kk`), Kyrgyz (`ky`), Macedonian (`mk`), Mongolian (`mn`),
Serbian (`sr`), Tajik (`tg`), Tatar (`tt`), Ukrainian (`uk`).

```python
from occular import ocr

ocr("doc_uk.png", languages=["uk"])          # a single language — fastest
ocr("mixed.png",  languages=["ru", "kk"])    # several — language is detected per line
ocr("scan.png",   languages="auto")          # auto-detect across all supported languages
```

```bash
ocr doc_uk.png --languages uk                # or --lang uk
ocr mixed.png  --languages ru,kk
ocr scan.png   --languages auto
```

The right language weights download from the Hub on first use (only the ones you ask for). More
languages are added over time in minor releases.

### Command line

📖 [Command line — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Command-line)

```bash
# Single file — text to stdout
ocr document.png
ocr document.pdf --workers 4 --dpi 300

# Whole folder → one .txt per file
ocr ./scans ./out              # results in ./out/<name>.txt
ocr ./scans                    # .txt next to the source files

# One file → JSON with coordinates
ocr document.png --out result.json
```

The CLI keeps existing files on reruns. Folder collisions use file.png.txt, file.png.2.txt and so on. Choose an unused --out path. Saving requires hard link support.

`ocr` is installed as a console command; `python -m occular <args>` is equivalent.

| Flag | Default | What it does |
|---|---|---|
| `--gpu` | off | Explicitly request CUDA. Warn if unavailable. By default the selection is automatic. |
| `--handwritten` | off | Experimental MC2. Sequential processing only. |
| `--cpu` | off | Use CPU only. Incompatible with `--gpu` and `--strict-gpu`. |
| `--languages L` / `--lang L` | ru/en | Text language(s), comma-separated (`uk`, `ru,kk`), or `auto`. |
| `--orientation` | off | Detect and straighten 0/90/180/270° page rotation. |
| `--tables` | off | Find tables: Markdown tables in the text output, cells and structure in JSON. |
| `--no-reading-order` | off | Print lines top to bottom instead of in reading order. |
| `--model M` | `svtr_lcnet` | `svtr_lcnet`, `svtr_t` or `svtr_lcnet_wsp` (CPU only). |
| `--dpi N` | `300` | PDF render resolution. |
| `--force-ocr` | off | OCR even vector PDFs. |
| `--workers N` | auto | Pages in parallel, as worker processes (~1.1 GB each), for a PDF and for a whole folder (all files and PDF pages share one queue). |
| `--out FILE` / `--output FILE` / `-o FILE` | — | Save JSON to a new file. Existing paths are refused. |
| `--json` | off | Print full JSON (with coordinates) to stdout. |
| `--strict-gpu` | off | Request CUDA and report provider failures instead of falling back to CPU. |
| `--decoder auto/python/rust` | auto | Select the language model decoder. |
| `--unwarp auto/always` | off | Compare the original and UVDoc candidates or always use the corrected one. |

For a folder, a unique stem keeps `name.txt` only when the path is free.
Shared stems (case insensitive) and occupied destinations use e.g. `act.pdf.txt` and `act.png.txt`.
Reserved or existing names in this group get a number starting with `act.pdf.2.txt`.
A failed file leaves any earlier result in place. Check stderr and the exit code
(1 on initialization or processing failure, 2 on argument parsing errors). Use either `--json` or `--out` for a single file.

Auto uses one worker with active CUDA sessions. Explicit worker counts can replicate models.
Page corrections apply to images and OCR-rendered PDF pages. OCR coordinates refer to pixels
in the chosen corrected image. Text-layer pages retain PDF points unless forced through OCR.

### Reading order

📖 [Reading order — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Layout-and-reading-order)

On by default (`reading_order=True`): lines come out in reading order, so multi-column pages are read
column by column, not across. occular finds the layout regions of the page (`LayoutDetector`), puts
each line into the text region that covers most of it (more than 30 %) — a line that no region covers
becomes its own object — and a small trained model (ONNX) puts the regions and
these lines in order; inside a region lines go top to bottom. The weights (~55 MB) are downloaded on
first use (or ahead of time with `download_reading_order()`). Lines and their text do not depend on
the order; each line also gets `layout_region` (index or `None`) and `layout_label`.

Measured on 755 English pages of OmniDocBench with human-annotated order (share of line pairs from
different blocks that come in the right order):

| | all pages | one column | two columns | three columns |
|---|---|---|---|---|
| `reading_order=True` (default) | 92.0 % | 98.6 % | 84.3 % | 79.3 % |
| `reading_order=False` (top to bottom) | 85.4 % | 99.3 % | 72.8 % | 63.5 % |

```python
from occular import OCRPipeline

pipe = OCRPipeline()  # Use reading_order=False for top-to-bottom order.
for line in pipe.process_image("page.png"):
    print(line["layout_label"], line["text"])
```

The model sees only the boxes, labels and scores of the regions, not the image. When a region spans
two columns, the lines of those columns are read top to bottom together; when regions are missed, the
order rests on single lines. Separate documents photographed in one frame are not told apart.
Text-layer PDF pages keep the order of their text layer.

> 📓 Earlier examples are available in the notebook: **[`examples.ipynb`](https://github.com/Bodhi42/Occular-ocr/blob/main/examples.ipynb)**.

---

## Layout regions

📖 [Layout regions — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Layout-and-reading-order#get-page-regions-for-your-application)

`LayoutDetector` returns the regions of a page — box, confidence and label — as a geometric basis
for reading order and downstream processing:

```python
from occular import LayoutDetector

layout = LayoutDetector().detect("page.png")     # path, PIL image or RGB numpy array
print(layout.width, layout.height)              # page size the boxes refer to
for r in layout.regions:                        # sorted by score
    x1, y1, x2, y2 = r.bbox                     # pixels of the image you passed
    print(r.label, round(r.score, 2), (x1, y1, x2, y2))

layout.to_dict()                                 # {"width", "height", "regions": [{"bbox", "score", "label", "label_id"}]}
```

The model is a D-FINE-S detector (ONNX, weights ~42 MB,
downloaded on first use). It predicts one of 18 labels: `Caption`, `Code`, `Equation`, `Figure`,
`Footnote`, `Form`, `ListItem`, `PageFooter`, `PageHeader`, `Picture`, `SectionHeader`, `Table`,
`TableOfContents`, `Text`, `TextInlineMath`, `stamp`, `signature`, `handwritten_text`. Regions below
`score_threshold` (default 0.6) are dropped.

Treat the boxes as the main output and the labels as hints. Occular never removes or skips text
because of a label: lines inside a `Picture` region are still recognized, and tables come from the
table models (`tables=True`, `TableRecognizer`), not from these labels. Label conventions are not guaranteed to follow any particular annotation
guideline. In particular, a photographed document is sometimes labelled `Picture` as a whole, and
tables are often labelled `Form`.

## Tables

📖 [Tables — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Tables)

Turn on `tables` like any other setting. The pipeline finds tables on the same page image it reads
(after deskew/rotation/dewarp), reconstructs each table's grid and merged cells (`colspan`/`rowspan`)
and puts the recognized lines into cells:

```python
from occular import ocr, OCRPipeline, Settings

print(ocr("invoice.png", tables=True))     # tables come out as Markdown tables in place

pipe = OCRPipeline(Settings(tables=True))
lines = pipe.process_image("invoice.png")  # the usual list of lines…
for t in lines.tables:                     # …plus .tables
    print(t["n_rows"], "×", t["n_cols"], t["bbox"])
    for c in t["cells"]:                   # {"r", "c", "rowspan", "colspan", "text"}
        print(c["r"], c["c"], c["text"])
```

Lines inside a table get two extra keys: `table` (its index) and `cell` (`r`, `c`, `rowspan`,
`colspan`). For PDFs each page has a `tables` key; on pages with a text layer tables are found on a
rendered copy of the page and given in PDF points, like the lines. When the line detector glues text
from two neighbouring cells into one line, the line is divided at the whitespace by the cell border
(such lines are marked `"split": True`); the parts keep the original recognized text, and text that
runs across a ruling line without a gap is left whole. In plain text a merged cell's text goes into
its top-left slot. On the command line: `ocr invoice.png --tables`.

`TableRecognizer` is the low-level part — the grid and merged cells without text:

```python
from occular import TableRecognizer
import cv2

tr = TableRecognizer()
page = cv2.imread("report.png")
for t in tr(page):
    x0, y0, x1, y1, conf = t["bbox"]
    print(f"table at {(x0, y0, x1, y1)}: {len(t['rows'])} rows × {len(t['cols'])} cols, "
          f"{len(t['cells'])} cells")
```

Detection, the row/column grid and merged cells all run on ONNX (CPU or `gpu=True`), with no extra
dependencies. The detector returns one box per table (default threshold 0.75; `tr.detect(page, thr=...)`).
Tables taller than half their width are read in overlapping horizontal strips to reduce
the risk of skipping rows. On held-out real documents: detection F1 0.82, grid F1 0.92, merged cells F1 0.83.

## Beam decoder

Compatible native wheels include the Rust decoder (0.2.2) for printed OCR. With `decoder="auto"`,
an absent extension selects Python. An incompatible extension triggers a warning.
After processing a page, check `pipe.runtime_info()["decoder"]["active"]`.
`pending` means that the language model has not loaded yet.

`decoder="auto"` prefers Rust. Use `decoder="python"` for the reference implementation or
`decoder="rust"` to require a compatible extension. `lm=False` and greedy-only languages
skip beam decoding. Numeric scores and close hypotheses can differ between implementations.

---

## How it works

📖 [How it works — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/How-OCR-works)

```
image ─▶ deskew ─▶ DBNet detector ─▶ crops ─▶ SVTR recognizer ─▶ beam + n-gram LM ─▶ text
```

Optional steps plug into this chain: page rotation (`orientation`) and dewarping (`unwarp`) before
detection; tables (`tables`) and reading order (`reading_order`) after
recognition. The recognizer is a compact SVTR + CTC model exported to ONNX; the decoder is a CTC prefix
beam search guided by a 4-gram Russian language model. The same weights work with both beam decoders.

---

### Experimental: Weight-Space Programming

An AI coding agent identified padding-induced errors in the SVTR-LCNet
recognizer. A targeted edit changed 385 existing parameters (384 weights and
one bias) without gradient-based training or additional operations.
Original weights remain the default; the experimental alternative is opt-in:

```python
from occular import ocr
text = ocr("document.png", recognizer="svtr_lcnet_wsp", gpu=False)
```

```bash
ocr document.png --model svtr_lcnet_wsp --cpu
```

The strongest confirmed benefit is padding robustness, not general OCR
improvement. CPU evaluation is supported; CUDA numerical equivalence has
not passed validation. WSP accepts only RU/EN; multilingual routing and
`languages="auto"` are rejected. The WSP checkpoint downloads only when
selected and is not bundled with the wheel.

[Usage and limits](https://github.com/Bodhi42/Occular-ocr/blob/main/docs/weight-space-programming.md) ·
[Research materials and frozen reproduction](https://github.com/Bodhi42/Occular-ocr/tree/main/research/weight_space_programming)

## Models & weights

📖 [Models & weights — Wiki](https://github.com/Bodhi42/Occular-ocr/wiki/Models-and-offline-use)

Weights are fetched automatically on first use and cached:

| Component | What it does |
|---|---|
| DBNet text detector | finds text lines on the page |
| SVTR recognizer | reads text inside each line |
| Page-orientation model *(optional)* | detects 0/90/180/270° page rotation (`orientation=True`) |
| Table detector + structure *(optional)* | tables → row/column grid + merged cells (`tables=True`, `TableRecognizer`) |
| UVDoc *(optional)* | dewarps curved/photographed pages (`unwarp=...`) |
| Language model | rescoring for the beam decoder |
| Reading-order model *(optional)* | orders lines for multi-column layouts |
| Layout detector D-FINE-S *(optional)* | page regions: box, score, label (`LayoutDetector`) |
| Mask R-CNN and MC2 *(optional)* | detect and read handwritten lines |

For offline use, run each required mode online with readable lines in each language.
A PDF with a text layer may skip OCR and leave models uncached. Before disconnecting,
test with `HF_HUB_OFFLINE=1` set before Python starts and reuse the same cache.
For a prepared MC2 directory, set `OCCULAR_HANDWRITTEN_DIR`. Set `HF_HOME` before downloading to choose
a cache directory. The Russian LM can also use a trusted `OCCULAR_LM_DIR` containing
`compact_lm.npz` and `unigrams.txt` (one dictionary entry per line).
There is no `dictionary` keyword in `ocr()`. Printed line confidence is an estimate.
Handwriting exposes detection scores separately. See [the model repository](https://huggingface.co/Shivin11/occular-ocr).

Inspect what's present locally:

```python
from occular import model_info
model_info()
```

---

## Licensing

- **Code — Apache License 2.0.** See [`LICENSE`](https://github.com/Bodhi42/Occular-ocr/blob/main/LICENSE).
- **Model weights — Modified AI Pubs OpenRAIL-M.** See [`WEIGHTS_LICENSE.md`](https://github.com/Bodhi42/Occular-ocr/blob/main/WEIGHTS_LICENSE.md).
  Free for personal non-commercial use, researchers and academics, self-employed individuals
  without employees, non-profits and organizations below **both** thresholds (annual revenue
  under **20 000 000 ₽** and fewer than **8** employees). Organizations at or above either threshold
  need a commercial license for production (**300 000 ₽ per year per organization**).
  This includes MC2, its Mask R-CNN detector and SVTR. Use restrictions and attribution apply.
  Commercial enquiries: **user26665@gmail.com** · Telegram **[@Bodhi_b](https://t.me/Bodhi_b)**.
- **Exception — the page-orientation model** (`orientation_orinet_fp32.onnx`) is licensed under
  **Apache-2.0**, not OpenRAIL-M — free for any use, including commercial, attribution only.

---

## Citation

```bibtex
@software{occular_ocr,
  title  = {Occular-OCR: State-of-the-art OCR for Russian documents},
  year   = {2026},
  url    = {https://github.com/Bodhi42/Occular-ocr}
}
```

---

<div align="center">

# Русская версия

**Распознавание русскоязычных документов в изображениях и PDF**

</div>

[English](#occular-ocr) · [Быстрый старт](#быстрый-старт) · [Рукопись (Experimental)](#рукопись-experimental) · [Командная строка](#командная-строка)

Occular-OCR читает русские и английские документы, включая чеки, бланки и многоколоночные сканы.
DBNet находит строки, SVTR распознаёт их, а языковая модель учитывает контекст.
Установите библиотеку командой `pip install occular-ocr` и вызовите `ocr("document.jpg")`.
Видеокарта необязательна.

---

## Демонстрация

📖 [Демонстрация — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Home-RU#документ--результат)

<p align="center">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_passport.png" width="24%" alt="Строки на образце паспорта">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_2ndfl.png"    width="24%" alt="Строки на синтетической справке о доходах">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_book.png"     width="24%" alt="Строки на печатной книжной странице">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_schet.png"    width="37%" alt="Строки на синтетическом счёте-фактуре">
  <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/demo_invoice.png"  width="37%" alt="Строки на синтетическом счёте на оплату">
</p>

<p align="center"><sub>Найденные строки текста на <b>синтетических / образцовых / public-domain</b> документах — паспорт (образец), справка о доходах, книжная страница, счёт-фактура, счёт на оплату.</sub></p>

## Почему Occular-OCR

График OpenDocs сравнивает долю ошибок в символах на одних и тех же 113 страницах.
Это исторический тест печатного OCR. Он не измеряет качество этой версии или рукописи.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/benchmark_opendocs_dark.png">
    <img src="https://raw.githubusercontent.com/Bodhi42/Occular-ocr/main/assets/benchmark_opendocs.png" width="90%" alt="Постраничный бенчмарк opendocs — Occular-OCR на 1-м месте по ошибке символов против больших vision-language моделей, Yandex Vision, Surya, Tesseract, RapidOCR и других">
  </picture>
</p>
<p align="center"><sub>Ошибка символов (средняя по страницам, с отсечкой) на <b>113 реальных страницах русских документов</b>, против независимой постраничной эталонной разметки, сделанной с помощью Fable. Меньше — лучше.</sub></p>

Страницы — срез повседневного российского документооборота: доверенности, банковские выписки,
счета и счёта-фактуры, паспорта и удостоверения, договоры, свидетельства, заявления и чеки.
Поскольку каждая страница — настоящий документ с персональными данными физлиц, **сам бенчмарк
не публикуется.**

- **Русская языковая модель.** Декодер по умолчанию учитывает контекст. Для жадного декодирования укажите `lm=False`.
- **Два печатных распознавателя.** По умолчанию работает компактная модель `svtr_lcnet`. Для более крупной модели укажите `recognizer="svtr_t"`.
- **Справляется со страницами боком.** Включите `orientation=True` — Occular определит поворот
  0/90/180/270° и выпрямит страницу перед чтением: для фото с телефона и массовых сканов, приходящих
  повёрнутыми. По умолчанию выключено; поворачивает, только когда уверен.
- **Без сборки декодера.** Совместимые платформенные wheel включают Rust. Универсальный wheel использует Python.
- **Автоматический выбор устройства.** При доступной CUDA модели работают на GPU,
  в остальных случаях на CPU.
- **Всё в комплекте.** Картинки и PDF, папка → `.txt`, таблицы (Markdown или по ячейкам), порядок
  чтения, автоматическое выпрямление наклона, многостраничная обработка в нескольких процессах на CPU.

---

## Установка

📖 [Установка — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Getting-started-RU#установка)

```bash
pip install occular-ocr
```

Используйте новое виртуальное окружение. Для установки без компиляции рекомендуем **64-битный CPython 3.12**.
Веса скачиваются с Hugging Face при первом обращении. В совместимые платформенные пакеты встроен
декодер на Rust версии 0.2.2. Отдельно устанавливать Rust или пакет декодера не нужно.

| Нативный wheel | Проверенная конфигурация |
|---|---|
| Linux x86_64, manylinux 2.28 (glibc ≥ 2.28) | CPython 3.12 |
| Windows x64 | CPython 3.13 |
| macOS ARM64, Apple Silicon | macOS 15.5, CPython 3.12, CPU |

Пакет объявляет Python ≥ 3.8. Тег `cp38-abi3` и минимальная версия macOS 11 относятся к расширению.
Зависимости могут требовать более новую ОС или Python. На Mac ARM64 с Python 3.8
pip собирал PyYAML из исходников. Резервный пакет Windows x64 и универсальный wheel
используют Python при отсутствии совместимого расширения. Другие архитектуры зависят от
доступности сторонних wheel. Windows ARM здесь не проверялась. Чтобы запретить сборку
из исходников, передайте pip флаг `--only-binary=:all:`. Если нужного wheel нет, установка прервётся.

В Windows x64 pip устанавливает закреплённую версию `msvc-runtime` для CPython 3.8–3.14.
Если системного Runtime нет, импортируйте `occular` до ONNX Runtime или PyTorch.
Occular загружает проверенные файлы по абсолютным путям при импорте. Избегайте общей
установки `pip --user` для нескольких версий Python.

### GPU (опционально)

📖 [GPU (опционально) — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Performance-and-GPU-RU#есть-nvidia-gpu)

На Linux x86_64 и Windows x64 с Python ≥ 3.10 базовая установка использует `onnxruntime-gpu`
без установки CUDA и cuDNN. Для получения этих библиотек через pip нужен совместимый
драйвер NVIDIA и следующая команда. На Apple Silicon используется CPU.

```bash
pip install "occular-ocr[gpu]"
```

По умолчанию `gpu="auto"` проверяет провайдер первой модели. Если CUDA недоступна, используется CPU без предупреждения. При `gpu=True` библиотека один раз предупредит об откате.
Для работы на CPU без проверки CUDA передайте `gpu=False`. TF32 отключён, чтобы уменьшить численные расхождения с CPU.

Передайте `strict_gpu=True` с автоматическим выбором или `gpu=True` в `OCRPipeline`, `ocr` или `ocr_detailed`, чтобы получить
исключение, если запрошенную CUDA-сессию не удалось создать. Вызовите `pipe.runtime_info()`
после обработки страницы. Метод покажет провайдеры и параметры уже загруженных моделей.
Ленивые модели появятся после первого использования. Отдельные операции CUDA-сессии
могут выполняться на CPU.

Драйвер должен поддерживать версию CUDA установленной сборки ONNX Runtime. Одной
видеокарты недостаточно. `strict_gpu=True` несовместим с `gpu=False`. Beam-декодер печатного OCR работает на CPU.
Для таблицы с одной строкой или колонкой объединение ячеек может выполняться на CPU.

```python
from occular import OCRPipeline

pipe = OCRPipeline()
pipe.process_image("document.jpg")
info = pipe.runtime_info()
print(info["requested_device"], info["active_device"], info["fallback_reason"])
print(info["sessions"], info["decoder"]["active"])
```

---

## Быстрый старт

📖 [Быстрый старт — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Getting-started-RU#распознайте-изображение-из-примера)

В примерах ниже укажите пути к своим изображениям, PDF и папке с документами.

```python
from occular import ocr

text = ocr("document.jpg")
print(text)

pages = ocr("document.pdf")
print(pages)
```

Для изображения результатом будет строка, для PDF — список строк по порядку страниц.

Построчный вывод с координатами и confidence:

```python
from occular import ocr_detailed

for line in ocr_detailed("document.png"):
    print(line["text"], round(line["confidence"], 2), line["quad"])
```

Целая папка → текстовые файлы, из командной строки:

```bash
ocr ./scans ./out          # пишет ./out/<имя>.txt для каждого изображения/PDF
```

## Рукопись (Experimental)

MC2 работает через ONNX Runtime и входит в базовую установку. По умолчанию режим выключен.
Поддерживается CPU, на Linux проверена CUDA. PyTorch и дополнительные пакеты для рукописи не нужны.

```python
from occular import ocr, read_handwritten_line, read_handwritten_lines

text = ocr("handwritten.jpg", handwritten=True)
print(text)
line = read_handwritten_line("line.png")
texts = read_handwritten_lines(["line1.png", "line2.png"])
print(line, texts)
```

```bash
ocr handwritten.jpg --handwritten
ocr handwritten.pdf --handwritten --workers 1 --json
```

`handwritten=True` включает рукописный режим для **всей страницы**. Он не разделяет
печатные и рукописные области. В смешанном документе печатный текст может потеряться.
Страницы PDF обрабатываются последовательно как изображения даже при наличии текстового слоя.
Оставьте параметры печатного OCR, включая `tables`, `orientation`, `unwarp`, `languages` и `decoder`,
по умолчанию. Возможны пропуски, дубли, ошибки пробелов и разбиения строк. Предел генерации —
128 токенов на строку. В подробном результате есть `detection_score`, а `confidence=None`.

Для первой страницы потребуется около **1,3 ГБ** [ресурсов ONNX](https://huggingface.co/Shivin11/occular-ocr/tree/main/handwritten/mc2-r864-e40-onnx-v1/).
Для готовых строк достаточно 1,13 ГБ без детектора. Порядок результатов соответствует входному списку.
Загрузчик проверяет SHA256 и повторно использует кэш. При печатном OCR эти веса не скачиваются.

## Настройки

📖 [Настройки — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API-RU#переиспользуемый-конвейер-с-настройками)

Явные аргументы `OCRPipeline(settings, ...)` заменяют отдельные настройки. Для `detector` и `unwarp` используйте конвейер. Короткие вызовы поддерживают часть параметров. Посмотреть
текущие дефолты можно в любой момент:

```python
from occular import Settings
print(Settings())
```

| Настройка | По умолчанию | Что делает |
|---|---|---|
| `num_threads` | `None` | CPU-потоков на страницу. `None` → `min(ядра, 8)`. Для многих страниц — `workers`. |
| `gpu` | `"auto"` | CUDA при наличии. `False` задаёт CPU. `True` предупреждает при откате. `strict_gpu=True` требует CUDA и несовместим с `gpu=False`. |
| `strict_gpu` | `False` | Требовать CUDA при `gpu="auto"` или `True`. |
| `decoder` | `"auto"` | Декодер языковой модели. Также `"rust"` и `"python"`. |
| `handwritten` | `False` | Экспериментальный режим MC2 для всей страницы. |
| `orientation` | `False` | Определять поворот страницы 0/90/180/270° и выпрямлять до детекции — для фото с телефона и массовых сканов, приходящих боком. Срабатывает только при уверенности модели ≥ 0.8. |
| `deskew` | `True` | Автовыпрямление наклонённых сканов (несколько градусов) перед детекцией. |
| `unwarp` | `False` | Нейро-расправление изгиба (UVDoc, ONNX) для изогнутых и сфотографированных страниц. `True` → расправлять, только если текст так читается лучше (страница распознаётся дважды, время ~×2); `"always"` → расправлять всегда, без проверки (вредит плоским страницам). Модель качается при первом использовании. |
| `lm` | `True` | Beam + языковая модель (лучшее качество). `False` → быстрое жадное декодирование, без скачивания LM. |
| `reading_order` | `True` | Порядок чтения по layout-регионам: многоколоночная страница читается по колонкам (см. [ниже](#порядок-чтения)). `False` — просто сверху вниз. |
| `tables` | `False` | Находить таблицы и раскладывать распознанные строки по ячейкам; в обычном тексте таблицы выводятся Markdown-таблицами. См. [Таблицы](#таблицы). |
| `languages` | `None` | Язык(и) текста. `None` → русский/английский. Список кодов (напр. `["uk"]`) или `"auto"` включает многоязычную модель (ещё 12 языков на кириллице). См. [Языки](#языки). |
| `detector` | `None` | Явное имя детектора. `None` → по умолчанию. |
| `recognizer` | `None` | Архитектура распознавателя: `"svtr_lcnet"` (по умолчанию) или `"svtr_t"` (крупная). Обе работают и на CPU, и на GPU. Для `"svtr_lcnet_wsp"` нужны RU/EN и CPU. |

### Пайплайн со всеми настройками

📖 [Пайплайн со всеми настройками — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API-RU#переиспользуемый-конвейер-с-настройками)

```python
from occular import OCRPipeline, Settings

pipe = OCRPipeline(Settings(
    num_threads=8,        # CPU-потоков на страницу (None -> min(ядра, 8))
    gpu="auto",           # CUDA при наличии
    strict_gpu=False,
    decoder="auto",
    handwritten=False,
    languages=None,
    orientation=False,    # определять поворот 0/90/180/270 и выпрямлять страницу
    deskew=True,          # автовыпрямление наклона
    unwarp=False,         # расправить изгиб: True -> только если читается лучше, "always" -> всегда
    lm=True,              # beam + языковая модель; False -> жадное (быстрее, без скачивания LM)
    reading_order=True,   # порядок чтения по layout-регионам; False — сверху вниз
    tables=False,         # таблицы: у строк ключи table/cell, в тексте — Markdown-таблицы
    detector=None,        # None = детектор по умолчанию
    recognizer=None,      # None = svtr_lcnet; "svtr_t" = крупная модель
))

result = pipe.process_image("document.png")
# -> [{"quad": [[x, y], ...], "text": "...", "confidence": 0.97}, ...]
```

### PDF: DPI рендеринга и параллельные воркеры

📖 [PDF: DPI рендеринга и параллельные воркеры — вики](https://github.com/Bodhi42/Occular-ocr/wiki/PDFs-and-coordinates-RU)

```python
from occular import OCRPipeline

pipe = OCRPipeline()
pages = pipe.process_pdf(
    "document.pdf",
    dpi=300,          # разрешение рендеринга сканов (по умолчанию 300)
    force_ocr=False,  # True: OCR даже для PDF с текстовым слоем
    workers=None,     # страниц параллельно, отдельными процессами (None = авто; 1 = последовательно)
)
```

При активном детекторе CUDA режим `workers=None` использует текущий конвейер для всех страниц.
Явный запуск нескольких процессов создаёт дополнительные CUDA-сессии и требует больше видеопамяти.

На CPU каждый процесс может загружать собственные модели. Для экономии памяти
укажите `workers=1`. Защитите точку входа в скрипт. Если безопасный запуск процессов
недоступен, библиотека может перейти на потоки.

```python
from occular import OCRPipeline

if __name__ == "__main__":
    pages = OCRPipeline().process_pdf("document.pdf", workers=2)
```

| Опция PDF | По умолчанию | Что делает |
|---|---|---|
| `dpi` | `300` | Разрешение рендеринга сканов. Снизьте до `200` ради скорости на больших пачках. |
| `force_ocr` | `False` | OCR даже для PDF, где уже есть текстовый слой. |
| `workers` | `None` | `None` использует один конвейер на CUDA или до 16 воркеров на CPU по числу ядер и свободной памяти. `1` задаёт последовательный режим. Можно явно указать большее число. |

### Однострочники

📖 [Однострочники — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Python-API-RU)

```python
from occular import ocr

ocr("document.png")                 # автоматический выбор устройства
ocr("document.png", gpu=True)       # GPU: CUDA через ONNX Runtime (библиотеки CUDA: occular-ocr[gpu])
ocr("document.png", lm=False)       # быстрый жадный режим, без скачивания LM
ocr("document.png", deskew=False)   # без выпрямления наклона
ocr("photo.jpg",    orientation=True)     # сначала выпрямить страницу, лежащую боком
ocr("document.png", recognizer="svtr_t")  # крупный распознаватель вместо дефолтного
ocr("document.png", num_threads=2)  # ограничить CPU-потоки
```

### Языки

📖 [Языки — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Languages-RU)

По умолчанию Occular читает **русский и английский**. Аргумент `languages=` включает многоязычную
модель — ещё **12 языков на кириллице**: башкирский (`ba`), белорусский (`be`), болгарский (`bg`),
чувашский (`cv`), казахский (`kk`), киргизский (`ky`), македонский (`mk`), монгольский (`mn`),
сербский (`sr`), таджикский (`tg`), татарский (`tt`), украинский (`uk`).

```python
from occular import ocr

ocr("doc_uk.png", languages=["uk"])          # один язык — быстрее всего
ocr("mixed.png",  languages=["ru", "kk"])    # несколько — язык определяется построчно
ocr("scan.png",   languages="auto")          # авто-определение среди всех поддерживаемых
```

```bash
ocr doc_uk.png --languages uk                # или --lang uk
ocr mixed.png  --languages ru,kk
ocr scan.png   --languages auto
```

Веса нужного языка скачиваются с Hub при первом обращении (только те, что запросили). Новые языки
добавляются со временем в минорных релизах.

### Командная строка

📖 [Командная строка — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Command-line-RU)

```bash
# Один файл — текст в stdout
ocr document.png
ocr document.pdf --workers 4 --dpi 300

# Целая папка → по .txt на каждый файл
ocr ./scans ./out              # результаты в ./out/<имя>.txt
ocr ./scans                    # .txt рядом с исходными файлами

# Один файл → JSON с координатами
ocr document.png --out result.json
```

При повторном запуске CLI сохраняет предыдущие результаты. Для папки при совпадении имён появятся file.png.txt, file.png.2.txt и далее. Для --out укажите свободное имя. Запись требует поддержки жёстких ссылок.

`ocr` ставится как консольная команда; `python -m occular <аргументы>` — эквивалент.

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--gpu` | выкл | Запросить CUDA с предупреждением при откате. По умолчанию выбор автоматический. |
| `--handwritten` | выкл | Экспериментальный MC2. Последовательная обработка. |
| `--cpu` | выкл | Только CPU. Несовместимо с `--gpu` и `--strict-gpu`. |
| `--languages L` / `--lang L` | ru/en | Язык(и) текста через запятую (`uk`, `ru,kk`) или `auto`. |
| `--orientation` | выкл | Определять и выпрямлять поворот страницы 0/90/180/270°. |
| `--tables` | выкл | Находить таблицы: в тексте — Markdown-таблицы, в JSON — ячейки и структура. |
| `--no-reading-order` | выкл | Печатать строки сверху вниз, а не в порядке чтения. |
| `--model M` | `svtr_lcnet` | `svtr_lcnet`, `svtr_t` или `svtr_lcnet_wsp` (только CPU). |
| `--dpi N` | `300` | Разрешение рендеринга PDF. |
| `--force-ocr` | выкл | OCR даже для векторных PDF. |
| `--workers N` | авто | Страниц параллельно, процессами-воркерами (~1.1 ГБ каждый), для PDF и для целой папки (все файлы и страницы PDF — одна очередь). |
| `--out FILE` / `--output FILE` / `-o FILE` | — | Записать JSON в новый файл. Занятый путь вызывает ошибку. |
| `--json` | выкл | Вывести полный JSON (с координатами) в stdout. |
| `--strict-gpu` | выкл | Запросить CUDA и сообщать об ошибке провайдера при недоступности GPU. |
| `--decoder auto/python/rust` | auto | Выбрать декодер языковой модели. |
| `--unwarp auto/always` | выкл | Сравнить исходную и исправленную страницы или всегда использовать результат UVDoc. |

В папке одиночное имя сохраняет формат `имя.txt` только для свободного пути.
Для совпадающих имён без учёта регистра и при занятом пути
используется полное имя, например, `акт.pdf.txt` и `акт.png.txt`.
Если такое имя уже занято или зарезервировано, добавится номер начиная с `акт.pdf.2.txt`.
При ошибке старый результат останется на месте. Проверяйте stderr и код завершения
(1 при ошибке инициализации или обработки, 2 при ошибке разбора аргументов). Для одного файла выбирайте либо `--json`, либо `--out`.

При активных сессиях CUDA автоматически используется один обработчик. Явный выбор
нескольких процессов может создать копии моделей. Коррекция страницы применяется к изображениям
и отрендеренным страницам PDF при OCR. Координаты OCR даны в пикселях выбранного растра после
коррекции. У страниц с текстовым слоем без принудительного OCR остаются координаты в точках PDF.

### Порядок чтения

📖 [Порядок чтения — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Layout-and-reading-order-RU)

Включён по умолчанию (`reading_order=True`): строки выдаются в порядке чтения, многоколоночная
страница читается по колонкам, а не поперёк. occular находит layout-регионы страницы
(`LayoutDetector`), относит строку к текстовому региону, который покрывает её больше чем на 30 %
(строка вне регионов — отдельный объект), и небольшая обученная модель (ONNX)
выстраивает регионы и такие строки по порядку; внутри региона строки идут сверху вниз. Веса (~55 МБ)
качаются при первом использовании (или заранее — `download_reading_order()`). Строки и их текст от
порядка не зависят; у каждой строки также есть `layout_region` (индекс или `None`) и `layout_label`.

Замер на 755 английских страницах OmniDocBench с порядком, размеченным людьми (доля пар строк из
разных блоков, идущих в правильном порядке):

| | все страницы | одна колонка | две колонки | три колонки |
|---|---|---|---|---|
| `reading_order=True` (по умолчанию) | 92.0 % | 98.6 % | 84.3 % | 79.3 % |
| `reading_order=False` (сверху вниз) | 85.4 % | 99.3 % | 72.8 % | 63.5 % |

```python
from occular import OCRPipeline

pipe = OCRPipeline()  # Для порядка сверху вниз укажите reading_order=False.
for line in pipe.process_image("page.png"):
    print(line["layout_label"], line["text"])
```

Модель видит только рамки, метки и уверенность регионов, а не саму картинку. Если регион захватил две
колонки, их строки читаются вместе сверху вниз; при пропущенных регионах порядок держится на отдельных
строках. Несколько документов в одном кадре не различаются. Страницы PDF с текстовым слоем сохраняют
порядок текстового слоя.

> 📓 Примеры предыдущих версий есть в ноутбуке: **[`examples.ipynb`](https://github.com/Bodhi42/Occular-ocr/blob/main/examples.ipynb)**.

---

## Layout-регионы

📖 [Layout-регионы — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Layout-and-reading-order-RU#получите-области-страницы-для-своего-приложения)

`LayoutDetector` возвращает регионы страницы — прямоугольник, уверенность и метку — как
геометрическую основу для порядка чтения и дальнейшей обработки:

```python
from occular import LayoutDetector

layout = LayoutDetector().detect("page.png")     # путь, PIL-картинка или RGB numpy
print(layout.width, layout.height)              # размер страницы, в которой заданы боксы
for r in layout.regions:                        # по убыванию score
    x1, y1, x2, y2 = r.bbox                     # пиксели переданной картинки
    print(r.label, round(r.score, 2), (x1, y1, x2, y2))

layout.to_dict()                                 # {"width", "height", "regions": [{"bbox", "score", "label", "label_id"}]}
```

Модель — детектор D-FINE-S (ONNX, веса ~42 МБ, качаются при
первом использовании). Метки — одна из 18: `Caption`, `Code`, `Equation`, `Figure`, `Footnote`,
`Form`, `ListItem`, `PageFooter`, `PageHeader`, `Picture`, `SectionHeader`, `Table`,
`TableOfContents`, `Text`, `TextInlineMath`, `stamp`, `signature`, `handwritten_text`. Регионы ниже
`score_threshold` (по умолчанию 0.6) отбрасываются.

Основной результат — боксы, метки — подсказки. Occular никогда не удаляет и не пропускает текст из-за
метки: строки внутри `Picture` распознаются, а таблицы находят табличные модели (`tables=True`,
`TableRecognizer`), а не эти метки.
Соответствие меток какой-либо инструкции по разметке не гарантируется. В частности, сфотографированный
документ иногда целиком помечается `Picture`, а таблицы часто — `Form`.

## Таблицы

📖 [Таблицы — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Tables-RU)

Таблицы включаются как любая другая настройка — `tables`. Конвейер ищет таблицы на той же картинке,
по которой читает текст (после выпрямления, поворота и расправления), восстанавливает сетку и
объединённые ячейки (`colspan`/`rowspan`) и раскладывает распознанные строки по ячейкам:

```python
from occular import ocr, OCRPipeline, Settings

print(ocr("invoice.png", tables=True))     # таблицы — Markdown-таблицами на своём месте

pipe = OCRPipeline(Settings(tables=True))
lines = pipe.process_image("invoice.png")  # обычный список строк…
for t in lines.tables:                     # …и .tables
    print(t["n_rows"], "×", t["n_cols"], t["bbox"])
    for c in t["cells"]:                   # {"r", "c", "rowspan", "colspan", "text"}
        print(c["r"], c["c"], c["text"])
```

Строки внутри таблицы получают два ключа: `table` (номер таблицы) и `cell` (`r`, `c`, `rowspan`,
`colspan`). У страниц PDF — ключ `tables`; на страницах с текстовым слоем таблицы ищутся на
отрендеренной копии страницы и даются в точках PDF, как и строки. Если детектор строк склеил текст двух
соседних ячеек в одну строку, она делится по пробелу у границы ячейки (у таких строк `"split": True`);
текст частей — исходный распознанный, а текст, переходящий через линию без пробела, не режется. В обычном тексте текст объединённой ячейки стоит в её левой верхней клетке.
В командной строке: `ocr invoice.png --tables`.

`TableRecognizer` — низкоуровневая часть: сетка и объединённые ячейки без текста:

```python
from occular import TableRecognizer
import cv2

tr = TableRecognizer()
page = cv2.imread("report.png")
for t in tr(page):
    x0, y0, x1, y1, conf = t["bbox"]
    print(f"таблица {(x0, y0, x1, y1)}: строк {len(t['rows'])} × столбцов {len(t['cols'])}, "
          f"ячеек {len(t['cells'])}")
```

Детекция, сетка строк/столбцов и объединённые ячейки — всё на ONNX (CPU или `gpu=True`), без
доп. зависимостей. Детектор даёт по рамке на таблицу (порог по умолчанию 0.75; `tr.detect(page, thr=...)`).
Таблицы выше половины своей ширины читаются перекрывающимися горизонтальными полосами. Это снижает
риск пропуска строк. На отложенных реальных документах: детекция F1 0.82, сетка F1 0.92,
объединённые ячейки F1 0.83.

## Выбор декодера

Совместимые нативные пакеты включают декодер на Rust версии 0.2.2 для печатного OCR.
При `decoder="auto"` отсутствие расширения приводит к выбору Python.
О несовместимом расширении библиотека предупреждает. После обработки страницы
проверьте `pipe.runtime_info()["decoder"]["active"]`. Значение `pending` означает, что языковая модель ещё не загружена.

По умолчанию `decoder="auto"` предпочитает Rust. Для сравнения можно указать
`decoder="python"` или потребовать нативный декодер через `decoder="rust"`.
При `lm=False` и для языков с greedy-декодированием выбор не влияет на результат.
Численные оценки и выбор между близкими гипотезами могут различаться.

---

## Как это работает

📖 [Как это работает — вики](https://github.com/Bodhi42/Occular-ocr/wiki/How-OCR-works-RU)

```
картинка ─▶ deskew ─▶ DBNet-детектор ─▶ кропы ─▶ SVTR-распознаватель ─▶ beam + n-gram LM ─▶ текст
```

Необязательные шаги встраиваются в эту цепочку: поворот страницы (`orientation`) и расправление
(`unwarp`) — до детекции; таблицы (`tables`) и порядок чтения (`reading_order`) — после
распознавания. Распознаватель — компактная SVTR + CTC модель,
экспортированная в ONNX; декодер — CTC prefix beam search с 4-gram русской языковой моделью. Обе
реализации читают одни и те же веса.

---

### Экспериментальный режим Weight-Space Programming

Для уменьшения зависимости результата от ширины дополнения входа в SVTR-LCNet
изменены 385 параметров без дообучения. Это отдельный набор весов для CPU
и штатного распознавателя RU/EN. Он загружается только при явном выборе.
Многоязычная маршрутизация и `languages="auto"` несовместимы с WSP.
Преимущество в устойчивости к дополнению входа не гарантирует общего улучшения OCR.

```python
from occular import ocr
text = ocr("document.png", recognizer="svtr_lcnet_wsp", gpu=False)
```

```bash
ocr document.png --model svtr_lcnet_wsp --cpu
```

[Применение и ограничения](https://github.com/Bodhi42/Occular-ocr/blob/main/docs/weight-space-programming.md) ·
[Исследование и воспроизведение](https://github.com/Bodhi42/Occular-ocr/tree/main/research/weight_space_programming)

## Модели и веса

📖 [Модели и веса — вики](https://github.com/Bodhi42/Occular-ocr/wiki/Models-and-offline-use-RU)

Веса скачиваются автоматически при первом запуске и кэшируются:

| Компонент | Что делает |
|---|---|
| DBNet-детектор текста | находит строки текста на странице |
| SVTR-распознаватель | читает текст внутри каждой строки |
| Модель ориентации страницы *(опц.)* | определяет поворот страницы 0/90/180/270° (`orientation=True`) |
| Детектор + структура таблиц *(опц.)* | таблицы → сетка строк/столбцов + объединённые ячейки (`tables=True`, `TableRecognizer`) |
| UVDoc *(опц.)* | расправляет изогнутые/сфотографированные страницы (`unwarp=...`) |
| Языковая модель | rescoring для beam-декодера |
| Модель порядка чтения *(опц.)* | упорядочивает строки для многоколоночных макетов |
| Layout-детектор D-FINE-S *(опц.)* | регионы страницы: бокс, score, метка (`LayoutDetector`) |
| Mask R-CNN и MC2 *(опц.)* | находят и распознают рукописные строки |

Для работы без сети запустите нужные режимы с интернетом на читаемых строках каждого языка.
PDF с текстовым слоем может обойтись без OCR и не заполнить кэш. До отключения сети
проверьте работу с тем же кэшем, задав `HF_HUB_OFFLINE=1` перед запуском Python.
Для готового каталога MC2 укажите `OCCULAR_HANDWRITTEN_DIR`. Путь к кэшу можно выбрать через
`HF_HOME` до скачивания. Для русской языковой модели можно указать доверенный каталог
`OCCULAR_LM_DIR` с `compact_lm.npz` и `unigrams.txt` (одна словарная запись на строку).
У `ocr()` нет параметра `dictionary`. Уверенность для печатной строки — оценка.
Для рукописи отдельно возвращается оценка детектора. См. [репозиторий моделей](https://huggingface.co/Shivin11/occular-ocr).

Посмотреть, что есть локально:

```python
from occular import model_info
model_info()
```

---

## Лицензирование

- **Код — Apache License 2.0.** См. [`LICENSE`](https://github.com/Bodhi42/Occular-ocr/blob/main/LICENSE).
- **Веса моделей — Modified AI Pubs OpenRAIL-M.** См. [`WEIGHTS_LICENSE.md`](https://github.com/Bodhi42/Occular-ocr/blob/main/WEIGHTS_LICENSE.md).
  Бесплатно для личного некоммерческого использования, исследователей, учёных,
  самозанятых без сотрудников, НКО и организаций с выручкой менее **20 000 000 ₽** в год
  **и** штатом менее **8** человек. При достижении любого порога организациям для промышленного
  использования нужна лицензия за **300 000 ₽ в год на организацию**. Это касается и MC2,
  детектора Mask R-CNN и SVTR. Действуют ограничения использования и требования атрибуции.
  Коммерческие вопросы: **user26665@gmail.com** · Telegram **[@Bodhi_b](https://t.me/Bodhi_b)**.
- **Исключение — модель ориентации** (`orientation_orinet_fp32.onnx`) под лицензией **Apache-2.0**,
  а не OpenRAIL-M — свободно для любого использования, включая коммерческое, только с атрибуцией.

---

## Цитирование

```bibtex
@software{occular_ocr,
  title  = {Occular-OCR: State-of-the-art OCR for Russian documents},
  year   = {2026},
  url    = {https://github.com/Bodhi42/Occular-ocr}
}
```
