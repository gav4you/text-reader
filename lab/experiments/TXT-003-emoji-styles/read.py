"""Reads pages of emojis once and writes down which emoji it named in the place of each. Go's half, main.go, counts.

    python read.py answers.json new apple.pkl noto.pkl ...            # with the reader of this repository
    python read.py answers.json before apple.pkl ... --reader ../v1    # with a checkout of an earlier commit

    python read.py mixed.json new alike-apple.pkl ... --alike         # pages of look-alikes: what was read in each place

The pages come from `python -m emojireader.benchmark.pages STYLE --group test --seed 300 --out apple.pkl`, those of
look-alikes from `python -m emojireader.benchmark.alike draw STYLE --group test --seed 300 --out alike-apple.pkl`.
"""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

NOTHING = "·"
HERE = Path(__file__).resolve().parents[3]


def read(image):
    global reader
    if "reader" not in globals():
        import cv2

        from textreader import TextReader
        cv2.setNumThreads(1)
        reader = TextReader(threads=1)
    return [(w.text, w.box) for w in reader.read(image)]


def answers(page, words, known, same_place):
    """What was named in the place of each emoji: itself, another one, or nothing."""
    want, got = [], []
    for true in page["words"]:
        emojis = [c for c in true["text"] if c in known]
        if not emojis or len(emojis) < len(true["text"].replace("\ufe0f", "")):
            continue                                                             # a word, or an emoji that is glued to one
        here = [c for text, box in words if same_place(box, true["box"]) for c in text if c in known]
        wrong = [c for c in here if c not in emojis]
        for e in emojis:
            want.append(e)
            got.append(e if e in here else wrong.pop(0) if wrong else NOTHING)
    return "".join(want), "".join(got)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name", help="what to call this reader in the answers")
    p.add_argument("pages", nargs="+", type=Path)
    p.add_argument("--reader", type=Path, default=HERE)
    p.add_argument("--alike", action="store_true", help="the pages are look-alikes")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(a.reader.resolve()))
    from benchmark.pages import soften
    from benchmark.score import same_place, score, total
    import emojireader.benchmark
    emojireader.benchmark.__path__.append(str(HERE / "emojireader/benchmark"))   # an earlier commit doesn't have it
    from emojireader.benchmark.alike import mixed
    known = set((a.reader / "emojireader/emojis.txt").read_text("utf8")) - {"\n"}
    for file in a.pages:
        pages = pickle.loads(file.read_bytes())
        for kind in ("clean", "blurred"):
            all_ = json.loads(a.out.read_text("utf8")) if a.out.exists() else {}
            style = all_.setdefault(file.stem, {"readers": {}} if a.alike else {"want": "", "readers": {}})
            if f"{a.name}, {kind}" in style["readers"]:
                continue                                                         # every page is read once
            with ProcessPoolExecutor(a.workers, get_context("spawn")) as pool:
                words = list(pool.map(read, [x["image"] if kind == "clean" else soften(x["image"]).copy() for x in pages]))
            if a.alike:
                every = [m for x, w in zip(pages, words) for m in mixed(x, w)]
                style["readers"][f"{a.name}, {kind}"] = [m[:3] for m in every]
                a.out.write_text(json.dumps(all_, ensure_ascii=False) + "\n", "utf8")
                print(file.stem, a.name, kind, sum(m[3].startswith("taken") for m in every), "of", len(every), "mixed up", flush=True)
                continue
            both = [answers(x, w, known, same_place) for x, w in zip(pages, words)]
            t = total([score(x, w) for x, w in zip(pages, words)])
            style["want"] = "".join(w for w, _ in both)
            style["readers"][f"{a.name}, {kind}"] = dict(got="".join(g for _, g in both), words=t["text_words"], words_right=t["text_right"], extra=t["junk"])
            a.out.write_text(json.dumps(all_, ensure_ascii=False, indent=1) + "\n", "utf8")
            print(file.stem, a.name, kind, sum(w == g for x in both for w, g in zip(*x)), "of", len(style["want"]), flush=True)


if __name__ == "__main__":
    main()
