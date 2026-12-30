"""Lines of real Egyptian receipts with known words, as training lines.

    python -m training.slips --out work/slips

They come from the train split of CORU, also called ReceiptSense (CC BY 4.0), fetched when needed and never kept
in this repository. Its pictures hold one printed line each, from one edge of the receipt to the other, and its
answers a list of words. The reader takes such a line in pieces, so the line finder cuts it here as well, and the answer is
shared out among the pieces. As in `training.photographs`, two recognisers that hadn't learned from
these receipts read every piece, and pieces whose answer they surely contradict are left out. Lines with Arabic are left alone,
and so are the few pictures that show a passport.
"""
import argparse
import difflib
import json
import pickle
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .photographs import JUDGES, doubtful, fetch, rows

CORU = "https://huggingface.co/datasets/abdoelsayed/CORU/resolve/main/OCR/train.zip"


def shared(words, pieces):
    """The answer of each piece of a line: `words` is the whole line's, `pieces` what a recogniser read on each.
    None where it isn't clear which words a piece holds, or where a space belongs."""
    label, starts = "", set()
    for w in " ".join(words).split():
        starts.add(len(label))
        label += w
    seen, home, gaps = "", [], set()                            # what was read, the piece of each letter, and spaces before letters
    for i, text in enumerate(pieces):
        for part in text.split():
            gaps.add(len(seen))
            seen += part
            home += [i] * len(part)
    match = difflib.SequenceMatcher(None, seen, label, False)
    if not seen or match.ratio() < 0.6:
        return [None] * len(pieces)
    out, bad = [""] * len(pieces), set()
    for op, a, b, c, d in match.get_opcodes():
        if op == "equal":
            for i, j in zip(range(a, b), range(c, d)):
                if i in gaps and out[home[i]]:
                    if j in starts:
                        out[home[i]] += " "
                    else:
                        bad.add(home[i])
                elif j in starts and out[home[i]] and i not in gaps and out[home[i]][-1].isalnum() and label[j].isalnum():
                    bad.add(home[i])
                out[home[i]] += label[j]
            continue
        near = {home[i] for i in range(max(0, a - 1), min(len(home), b + 1))}
        if len(near) > 1 or any(j in starts for j in range(c + (op != "insert"), d)):       # a word that nobody read may lie outside the box
            bad |= near
            continue
        i = near.pop()
        out[i] += (" " if c in starts and a in gaps and out[i] else "") + label[c:d]
    return [None if i in bad else t or None for i, t in enumerate(out)]


TALL, EDGE = 48, 40           # each line is made this high, with this much paper around it
_tools = None


def boxes(finder, lines):
    """The boxes the line finder draws on each of some pictures of one line, from left to right. They are stacked on one page, because it enlarges a flat one enormously."""
    deep = TALL + 2 * EDGE
    page = np.full((deep * len(lines), max(p.shape[1] for p in lines), 3), 255, np.uint8)
    for i, p in enumerate(lines):
        page[i * deep:(i + 1) * deep, :p.shape[1]] = p
    out = [[] for _ in lines]
    for q in finder.find_lines(page):
        i, middle = divmod(float(q[:, 1].mean()), deep)
        if EDGE + 0.25 * TALL < middle < EDGE + 0.75 * TALL:       # not the feet and heads of its neighbours
            out[int(i)].append(np.float32(q) - np.float32([0, i * deep]))
    return [sorted(found, key=lambda q: q[:, 0].min()) for found in out]


def pieces(job):
    """The training rows of some lines, with what both recognisers read on each."""
    global _tools
    from textreader.image import crop_quad

    from .train import cut
    path, names, judges = job
    if _tools is None:
        from textreader.reader import TextReader
        from textreader.recognizer import Recognizer
        cv2.setNumThreads(1)
        _tools = TextReader(threads=1, namer=None), [Recognizer(j, 1) for j in judges], zipfile.ZipFile(path)
    finder, both, files = _tools

    def read(recognise, crops):
        return [("".join(c[0] for c in chars).strip(), min((c[1] for c in chars if not c[0].isspace()), default=0)) for chars, *_ in recognise(crops)] if crops else []

    out, pictures, flat = [], [], []
    for name in names:
        img = cv2.imdecode(np.frombuffer(files.read(name + ".jpg"), np.uint8), 1)
        room = round(EDGE * img.shape[0] / TALL)
        pictures.append(cv2.copyMakeBorder(img, *[room] * 4, cv2.BORDER_REPLICATE))
        s = TALL / img.shape[0]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        flat.append(cv2.copyMakeBorder(img, *[EDGE] * 4, cv2.BORDER_REPLICATE)[:, :, ::-1])
    for name, img, line, quads in zip(names, pictures, flat, boxes(finder, flat)):
        there = [text for text, _ in read(both[0], [crop_quad(line, q)[0] for q in quads])]
        back = []
        for q, text in zip(quads, shared(json.loads(files.read(name + ".txt").decode()), there)):
            if text:
                back += rows(img, [(text, q * (img.shape[0] / line.shape[0]))])
        crops = [cut(r) for r in back]
        out.append(list(zip(back, *(read(j, crops) for j in both))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("work/fetched"))
    p.add_argument("--out", type=Path, default=Path("work/slips"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    judges = [fetch(JUDGES.format(name), a.cache / f"judge-{name}.onnx") for name in ("latin-large", "latin")]
    path = fetch(CORU, a.cache / "coru-train.zip")
    with zipfile.ZipFile(path) as z:
        held = set(z.namelist())
        names = sorted(n[:-4] for n in held if n.endswith(".txt") and n[:-4] + ".jpg" in held)
        said = {n: "".join(json.loads(z.read(n + ".txt").decode())) for n in names}
    slip = {n: n.rsplit("_line", 1)[0] for n in names}
    papers = {slip[n] for n in names if "<<" in said[n]}        # a few pictures show passports instead: nobody's papers belong in here
    names = [n for n in names if slip[n] not in papers and re.fullmatch(r"[\x20-\x7e£€]+", said[n])]
    slip = {n: slip[n] for n in names}
    last = set(sorted(set(slip.values()))[-len(set(slip.values())) // 20:])        # the last twentieth of the receipts, for practice
    jobs = [(path, names[i:i + 8], judges) for i in range(0, len(names), 8)]
    with ProcessPoolExecutor(a.workers) as pool:
        got = [line for part in pool.map(pieces, jobs) for line in part]
    good = {"slips": [], "dev": []}
    for name, line in zip(names, got):
        good["dev" if slip[name] in last else "slips"] += [row for row, large, small in line if not doubtful("receipts", row[2], large, small)]
    print(len(names), "lines,", sum(map(len, got)), "pieces")
    for folder, kept in good.items():
        (a.out / folder).mkdir(parents=True, exist_ok=True)
        (a.out / folder / "slips.pkl").write_bytes(pickle.dumps(kept))
        print(len(kept), "lines in", a.out / folder)


if __name__ == "__main__":
    main()
