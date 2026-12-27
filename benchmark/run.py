"""Scores readers on the made-up pages, clean and blurred.

    python -m benchmark.run work/bench/dev.pkl --readers ours tesseract ppocr

Readers: `ours` (the reader as it comes), `ours-1x`, `ours-2x` (one reading
each), `ours+tess` (with Tesseract as a helper), `tesseract`, `ppocr` (PP-OCRv6 as RapidOCR ships it),
`ppocr-2x`, and `merged` (PP-OCRv6 at both sizes plus Tesseract, joined by the
same rules as ours). `--model` picks another trained file for `ours`.
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from textreader.reader import SECOND, TextReader, Word
from textreader.recognizer import MODEL

os.environ.setdefault("OMP_THREAD_LIMIT", "1")          # one core each, so times compare
cv2.setNumThreads(1)

from .pages import soften  # noqa: E402
from .score import score, total  # noqa: E402

_ours = _pp = None


def stock(image, scale):
    """PP-OCRv6 small as shipped, split into words at its own spaces."""
    global _pp
    if _pp is None:
        from rapidocr import RapidOCR
        _pp = RapidOCR(params={"Global.log_level": "critical", "Global.return_word_box": True, "Global.max_side_len": 8192,
                               "Global.return_single_char_box": True, "EngineConfig.onnxruntime.intra_op_num_threads": 1})
    big = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    r = _pp(big[:, :, ::-1])
    out = []
    for text, line in zip(r.txts or (), r.word_results or ()):
        chars, at = list(line), 0
        for word in text.split():
            part = chars[at:at + len(word)]
            at += len(word)
            if part:
                q = np.concatenate([np.asarray(c[2], float) for c in part]) / scale
                out.append(Word(word, (*q.min(0), *q.max(0)), min(float(c[1]) for c in part), f"ppocr@{scale}x"))
    return out


def read_all(job):
    """Every reading of one picture that the chosen readers need, with its time."""
    global _ours
    image, names, model, second = job
    if _ours is None:
        _ours = TextReader(model, threads=1, second=second)
    parts, times = {}, {}

    def get(key, fn):
        if key not in parts:
            t = time.time()
            parts[key] = fn()
            times[key] = time.time() - t
        return parts[key]

    a = {1: lambda: get("o1", lambda: _ours.read_once(image, 1)), 2: lambda: get("o2", lambda: _ours.read_once(image, 2))}
    b = {1: lambda: get("p1", lambda: stock(image, 1)), 2: lambda: get("p2", lambda: stock(image, 2))}

    def ours():
        return get("ours", lambda: _ours.readings(image))

    def tess():
        return get("t", lambda: _ours.read_tesseract(image))

    recipe = {"ours": ours, "ours+tess": lambda: [*ours(), tess()], "ours-1x": lambda: [a[1]()],
              "ours-2x": lambda: [a[2]()], "tesseract": lambda: [tess()], "ppocr": lambda: [b[1]()], "ppocr-2x": lambda: [b[2]()],
              "merged": lambda: [b[2](), b[1](), tess()]}
    uses = {"ours": ("ours",), "ours+tess": ("ours", "t"), "ours-1x": ("o1",), "ours-2x": ("o2",), "tesseract": ("t",),
            "ppocr": ("p1",), "ppocr-2x": ("p2",), "merged": ("p2", "p1", "t")}
    out = {}
    for n in names:
        readings = recipe[n]()
        start = time.time()
        words = readings[0] if n in ("tesseract", "ppocr", "ppocr-2x") else _ours.combine(readings)
        out[n] = ([(w.text, w.box) for w in words], sum(times[k] for k in uses[n]) + time.time() - start)
    return out, {k: [list(r) for r in v] if k == "ours" else list(v) for k, v in parts.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pages", type=Path)
    p.add_argument("--readers", nargs="+", default=["ours", "tesseract", "ppocr", "merged"])
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--second", default=str(SECOND), help="the larger recogniser, 'none' to do without")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, help="save scores as JSON")
    p.add_argument("--dump", type=Path, help="save every reading, to look at mistakes")
    a = p.parse_args()
    pages = pickle.loads(a.pages.read_bytes())[:a.limit]
    results, dump = {}, []
    with ProcessPoolExecutor(a.workers) as pool:
        for look in ("clean", "blurred"):
            images = [x["image"] if look == "clean" else soften(x["image"]).copy() for x in pages]
            done = list(pool.map(read_all, [(im, a.readers, a.model, None if a.second == "none" else a.second) for im in images]))
            dump.append((look, done))
            for n in a.readers:
                row = total([score(x, d[0][n][0]) for x, d in zip(pages, done)])
                row["seconds"] = round(sum(d[0][n][1] for d in done) / len(done), 2)
                results[f"{look} {n}"] = row
    if a.dump:
        a.dump.write_bytes(pickle.dumps(dump))
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))
    print("| Picture | Reader | Words right | On photos | Emojis right | Wrong or extra words | Icons misread | Seconds a page |")
    print("|---|---|---|---|---|---|---|---|")

    def share(r, k):
        return f"{r[k + '_right'] / max(1, r[k + '_words']):.1%} ({r[k + '_words'] - r[k + '_right']} missed)"

    for k, r in results.items():
        look, n = k.split(" ")
        print(f"| {look} | {n} | {share(r, 'text')} | {share(r, 'photo')} | {share(r, 'emoji')} | {r['junk']} | "
              f"{r['icons_misread']} of {r['icons']} | {r['seconds']} |")


if __name__ == "__main__":
    main()
