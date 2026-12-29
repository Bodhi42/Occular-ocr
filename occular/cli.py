"""
CLI для OCR

Использование:
    # Один файл (текст в stdout)
    ocr photo.png
    ocr document.pdf

    # Папка → .txt на каждый файл (батч)
    ocr ./scans ./out            # результаты в ./out/<имя>.txt
    ocr ./scans                  # .txt рядом с исходными файлами
    ocr ./scans ./out --workers 4 --dpi 300

    # С опциями
    ocr document.pdf --out result.json   # один файл → JSON с координатами
    ocr photo.png --gpu                  # на GPU/CUDA (CUDA-библиотеки: pip install "occular-ocr[gpu]")
    ocr invoice.png --tables             # таблицы — Markdown-таблицами на своём месте

    # Через python -m
    python -m occular photo.png
"""

import argparse
from collections import Counter
import os
import tempfile
import unicodedata
import json
import sys
from pathlib import Path

# Расширения, которые батч-режим берёт из папки
BATCH_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".pdf"}


def _utf8_stdio():
    """Вывод в UTF-8, если stdout/stderr не в нём. На Windows при перенаправлении (`ocr scan.pdf > out.txt`,
    pipe) Python пишет в кодировке локали (cp1252), и русский текст или справка падали с UnicodeEncodeError.
    В консоли Windows и на Linux/macOS вывод уже UTF-8 — там ничего не меняется."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main():
    """Точка входа CLI"""
    _utf8_stdio()

    parser = argparse.ArgumentParser(
        description="Occular OCR - text recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ocr photo.png                      # Recognize an image (text to stdout)
  ocr document.pdf                   # Recognize a PDF
  ocr ./scans ./out                  # Folder -> ./out/<name>.txt for every file
  ocr ./scans --workers 8            # Folder with 8 workers (.txt next to the files)
  ocr photo.png --gpu                # On GPU/CUDA (CUDA libraries: pip install "occular-ocr[gpu]")
  ocr photo.png --out result.json    # One file -> JSON with coordinates
  ocr invoice.png --tables           # Tables as Markdown tables in place

Batch outputs use <stem>.txt (existing files are kept). Shared or occupied stems
use <filename>.txt with a numeric suffix if needed. A skipped input exits 1.
        """
    )

    # Позиционные: вход (файл или папка) и опциональный выход
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to an image/PDF or a folder of them"
    )
    parser.add_argument(
        "output",
        nargs="?",
        help="Folder for the .txt files (only when the input is a folder). Default: next to the source files"
    )

    # Для обратной совместимости
    parser.add_argument("--image", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--pdf", type=str, help=argparse.SUPPRESS)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", dest="gpu", action="store_const", const=True, default="auto",
                        help="Request CUDA and warn on CPU fallback (default: automatic selection)")
    device.add_argument("--cpu", dest="gpu", action="store_const", const=False,
                        help="Force CPU without probing CUDA")
    parser.add_argument("--strict-gpu", action="store_true",
                        help="Require CUDA sessions instead of CPU fallback (implies --gpu)")
    parser.add_argument("--handwritten", action="store_true",
                        help="Experimental ONNX MC2 for all lines, including PDF rasterization (workers=1)")
    parser.add_argument("--decoder", choices=["auto", "python", "rust"], default="auto",
                        help="Language model decoder (default: auto)")
    parser.add_argument("--unwarp", choices=["auto", "always"],
                        help="Dewarp OCR pages: compare candidates or always use UVDoc (default: off)")
    parser.add_argument(
        "--languages", "--lang",
        type=str,
        default=None,
        help="Text language(s), comma-separated: default ru/en; e.g. 'uk' or 'ru,kk,uk'; "
             "'auto' = detect automatically. Cyrillic-script languages: ba be bg cv kk ky mk mn sr tg tt uk",
    )

    # PDF опции
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PDF render DPI (default: 300)"
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="OCR even PDFs that have a text layer"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Pages in parallel (worker processes, ~1.1 GB each) for a PDF or a folder; "
             "default: one on CUDA, otherwise auto by cores and memory, up to 16"
    )

    # Вывод (для одиночного файла)
    parser.add_argument(
        "--out", "--output", "-o",
        type=str,
        help="Save the result for a single file as JSON (refuses existing paths)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON (with coordinates)"
    )

    parser.add_argument(
        "--orientation",
        action="store_true",
        help="Detect page rotation (0/90/180/270°) and straighten before OCR"
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Find tables: Markdown tables in the text output, lines by cell and the structure in JSON"
    )
    parser.add_argument(
        "--no-reading-order",
        action="store_true",
        help="Print lines top to bottom instead of in reading order by layout regions"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["svtr_lcnet", "svtr_t", "svtr_lcnet_wsp"],
        default=None,
        help="Recognizer architecture: svtr_lcnet (default), svtr_t (larger), "
             "or svtr_lcnet_wsp (experimental RU/EN, CPU only; opt-in weights)"
    )

    # Продвинутые опции
    parser.add_argument("--detector", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--recognizer", type=str, help=argparse.SUPPRESS)

    args = parser.parse_args()

    # Определяем вход
    if sum(x is not None for x in (args.input, args.image, args.pdf)) > 1:
        parser.error("specify only one input")
    if args.gpu is False and args.strict_gpu:
        parser.error("--cpu cannot be combined with --strict-gpu")
    if args.handwritten and args.workers not in (None, 1):
        parser.error("--handwritten requires sequential execution (--workers 1)")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if args.json and args.out is not None:
        parser.error("choose either --json or --out")
    if args.out == "":
        parser.error("--out needs a file path")
    input_file = args.input or args.image or args.pdf
    if not input_file:
        parser.print_help()
        sys.exit(1)

    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: path not found: {input_file}", file=sys.stderr)
        sys.exit(1)

    if input_path.is_dir():
        if args.json or args.out:
            parser.error("--json and --out require a single file")
    elif args.output is not None:
        parser.error("the positional output folder requires a directory input, use --out for JSON")

    # Импортируем и регистрируем компоненты
    from . import _ensure_registered, OCRPipeline
    _ensure_registered()

    detector = args.detector or "dbnet-onnx"
    # --languages: 'auto' или список кодов через запятую. Если задан явный --recognizer, он в приоритете.
    languages = None
    if args.languages is not None:
        languages = args.languages.strip() if args.languages.strip().lower() == "auto" \
            else [c.strip() for c in args.languages.split(",") if c.strip()]

        if not languages:
            parser.error("--languages needs at least one language")

        if not args.recognizer:
            from . import _normalize_languages
            try:
                _normalize_languages(languages, args.model)
            except ValueError as exc:
                parser.error(str(exc))

    # Some ORT preload versions print diagnostics directly to stdout.
    from contextlib import redirect_stdout
    try:
        with redirect_stdout(sys.stderr):
            pipeline = OCRPipeline(
                detector=args.detector if args.handwritten else detector,
                handwritten=args.handwritten,
                # --model задаёт архитектуру (svtr_lcnet по умолчанию); --recognizer — скрытая
                # опция для имени из реестра, она имеет приоритет.
                recognizer=args.recognizer or args.model,
                languages=languages,
                orientation=args.orientation,
                gpu=args.gpu,
                strict_gpu=args.strict_gpu,
                decoder=args.decoder,
                unwarp="always" if args.unwarp == "always" else args.unwarp == "auto",
                tables=args.tables,
                reading_order=not args.no_reading_order
            )
    except Exception as e:
        print(f"Initialization error: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        _dispatch(pipeline, input_path, args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Error processing {input_path}: {exc}", file=sys.stderr)
        sys.exit(1)


def _dispatch(pipeline, input_path, args):
    if input_path.is_dir():
        _run_batch(pipeline, input_path, args)
        return

    # Одиночный файл
    _run_single(pipeline, input_path, args)


def _plain_text(pipeline, file_path: Path, args) -> str:
    """Распознать один файл и вернуть только текст (страницы PDF разделены пустой строкой)."""
    from .tables import compose_text
    is_pdf = file_path.suffix.lower() == ".pdf"
    if is_pdf:
        results = pipeline.process_pdf(
            str(file_path), dpi=args.dpi, force_ocr=args.force_ocr, workers=args.workers
        )
        return "\n\n".join(compose_text(page["results"], page.get("tables")) for page in results)
    results = pipeline.process_image(str(file_path))
    return compose_text(results, getattr(results, "tables", None))


def _output_paths(files, out_dir):
    """Reserve ordinary names first, then disambiguate the rest before dispatch."""
    def key(name):
        return unicodedata.normalize("NFC", name).casefold()

    stems = Counter(key(f.stem) for f in files)
    reserved = {key(p.name) for p in out_dir.iterdir()}
    paths = {}
    for f in files:
        if stems[key(f.stem)] == 1:
            name = f.stem + ".txt"
            target = out_dir / name
            if key(name) in reserved:
                continue
            paths[f] = target
            reserved.add(key(name))
    for f in files:
        if f in paths:
            continue
        name = f.name + ".txt"
        number = 1
        while key(name) in reserved:
            number += 1
            name = f"{f.name}.{number}.txt"
        paths[f] = out_dir / name
        reserved.add(key(name))
    return paths


def _save(path, text):
    """Publish only a complete file. Keep the old result if writing fails."""
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        # Publish the completed inode exclusively, fail closed without hard links.
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _run_batch(pipeline, input_dir: Path, args):
    """Папка → .txt на каждый файл. Выход: args.output или рядом с исходниками.
    Все картинки и все страницы всех PDF — одна очередь задач для процессов-воркеров (--workers,
    по умолчанию авто): страницы не ждут друг друга в пределах файла, .txt пишется, как только готов
    весь файл. Если процессы нельзя (см. occular.parallel) — по одному файлу, как раньше."""
    files = sorted(p for p in input_dir.iterdir()
                   if p.suffix.lower() in BATCH_EXTS
                   and (p.is_file() or (p.is_symlink() and not p.exists())))
    if not files:
        print(f"No images/PDFs in {input_dir} ({', '.join(sorted(BATCH_EXTS))})",
              file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output) if args.output else input_dir
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = _output_paths(files, out_dir)
    except OSError as exc:
        for f in files:
            print(f"  [skipped] {f.name}: {exc}", file=sys.stderr)
        print(f"Done: 0/{len(files)} files, .txt in {out_dir}")
        sys.exit(1)

    from .parallel import select_workers, can_use_processes, processes_safe, run_tasks, threads_per_worker
    base = pipeline._pipeline
    tasks, owner, bad = [], [], {}
    for f in files:
        if not f.is_file():
            bad[f] = "missing or inaccessible input"
            continue
        if f.suffix.lower() == ".pdf":
            try:
                from .pipeline import pymupdf
                fitz = pymupdf()
                with fitz.open(str(f)) as d:
                    n = len(d)
                    if not n:
                        raise ValueError("PDF has no pages")
            except Exception as e:
                bad[f] = str(e)
                continue
            for p in range(n):
                tasks.append(("pdf", str(f), p, args.dpi, args.force_ocr)); owner.append(f)
        else:
            tasks.append(("image", str(f))); owner.append(f)
    workers = 1 if getattr(args, "handwritten", False) else select_workers(base, len(tasks), args.workers)

    saved = set()

    def publish(f, text):
        _save(outputs[f], text)
        saved.add(f)
        print(f"  {f.name} → {outputs[f]}")

    if workers > 1 and can_use_processes(base) and processes_safe():
        from .tables import compose_text
        left = Counter(owner)
        parts = {f: {} for f in left}

        def on_done(i, res):
            f = owner[i]
            parts[f][i] = res
            left[f] -= 1
            if left[f]:
                return
            pages = parts.pop(f)
            got = [pages[k] for k in sorted(pages)]
            for number, page in enumerate(got, 1):
                if isinstance(page, Exception):
                    bad[f] = f"page {number}: {page}" if tasks[i][0] == "pdf" else str(page)
                    return
            try:
                if tasks[i][0] == "image":
                    lines, tables = got[0]
                    text = compose_text(lines, tables)
                else:
                    text = "\n\n".join(compose_text(pg["results"], pg.get("tables")) for pg in got)
                publish(f, text)
            except Exception as exc:
                bad[f] = str(exc)

        try:
            tpw = threads_per_worker(workers, base.num_threads)
            run_tasks(base, tasks, workers, tpw, on_done=on_done)
        except Exception as exc:
            # An executor failure can leave files without any completion callback.
            for f in parts:
                bad[f] = str(exc)
    else:
        for f in files:
            if f in bad:
                continue
            try:
                publish(f, _plain_text(pipeline, f, args))
            except Exception as exc:
                bad[f] = str(exc)

    for f in files:
        if f not in saved:
            reason = bad.get(f, "incomplete worker results")
            print(f"  [skipped] {f.name}: {reason}", file=sys.stderr)
    print(f"Done: {len(saved)}/{len(files)} files, .txt in {out_dir}")
    if len(saved) != len(files):
        sys.exit(1)


def _run_single(pipeline, input_path: Path, args):
    """Один файл: stdout-текст, либо --json / --out."""
    if args.out:
        target = Path(args.out)
        if os.path.lexists(target):
            print("Error: output already exists, refusing to overwrite", file=sys.stderr)
            sys.exit(1)
    is_pdf = input_path.suffix.lower() == ".pdf"
    try:
        if is_pdf:
            results = pipeline.process_pdf(
                str(input_path), dpi=args.dpi, force_ocr=args.force_ocr, workers=args.workers
            )
        else:
            results = pipeline.process_image(str(input_path))
    except Exception as e:
        print(f"Processing error: {e}", file=sys.stderr)
        sys.exit(1)

    from .tables import compose_text
    # изображение с --tables: строки и таблицы рядом (у PDF таблицы уже в ключе 'tables' страницы)
    data = results
    if not is_pdf and args.tables:
        data = {"results": list(results), "tables": getattr(results, "tables", [])}

    if args.out:
        _save(target, json.dumps(data, ensure_ascii=False, indent=2))
        print(f"Saved: {args.out}")
    elif args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        # Простой вывод текста (сверху вниз; таблицы — Markdown на своём месте)
        if is_pdf:
            for page in results:
                print(f"--- Page {page['page']} ---")
                print(compose_text(page["results"], page.get("tables")))
        else:
            print(compose_text(results, getattr(results, "tables", None)))


if __name__ == "__main__":
    main()
