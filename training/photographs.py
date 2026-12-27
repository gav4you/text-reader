"""Real photographs of print with known words, as training lines.

    python -m training.photographs --photos 5000 --out work/photographs

Two openly licensed sets, fetched when needed and never kept in this repository:
the train split of CORD (photographed Indonesian receipts, CC BY 4.0) and the
train split of TextOCR (words on signs and things, CC BY 4.0) on photos from
Open Images (CC BY 2.0). Their other splits are left alone, for tests. CORD has some
photos twice, also across its splits, so those are skipped.

Some of their answers are wrong, and a wrong answer teaches wrong letters. So two recognisers read
every line (always the same two, which hadn't learned from these photos), and lines whose answer they surely contradict are left out. The lines go into the folders
`receipts` and `signs`. The last twentieth of each set, from other photos, goes into `dev`, for practice:
never train on that one.
"""
import argparse
import difflib
import json
import math
import pickle
import random
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .charset import LATIN

CORD = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/train-{}.parquet"
PARTS = ("00000-of-00004-b4aaeceff1d90ecb", "00001-of-00004-7dbbe248962764c5",
         "00002-of-00004-688fe1305a55e5cc", "00003-of-00004-2d0cd200555ed7fd")
TEXTOCR = "https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_train.json"
PHOTO = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
KNOWN = frozenset(LATIN) | {" "}
REPEATS = frozenset((          # photos of CORD's train split, counted from 0, that are also in its test or validation split, or earlier in this one
    6, 15, 44, 56, 84, 97, 107, 109, 133, 148, 164, 207, 215, 221, 227, 234, 251, 256, 263, 283, 285, 325, 353, 354, 360, 391, 405, 420, 426,
    428, 463, 466, 470, 483, 489, 504, 525, 533, 552, 566, 578, 589, 593, 615, 626, 627, 636, 641, 646, 648, 650, 654, 658, 663, 665, 673,
    679, 684, 691, 698, 703, 704, 723, 726, 732, 733, 746, 753, 760, 764, 765, 766, 773, 785, 792, 797, 798))
JUDGES = "https://raw.githubusercontent.com/gav4you/text-reader/ffbcdd0aee659772f9fb66feb66cbd1d800f07bd/textreader/models/{}.onnx"
LEAST = 9             # pixels; smaller letters can't be made out
STEEP = 25            # degrees; the line finder gives upright lines


def fetch(url, path):
    if not path.exists():
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as f:
            size = 0
            while block := r.read(1 << 20):
                size += f.write(block)
        if size != int(r.headers.get("Content-Length", size)):
            raise OSError(f"{url} broke off")
        part.rename(path)
    return path


def tall(q):
    return (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2


def runs(words):
    """Words that stand side by side on one line, joined as the line finder would: [(text or None, corners)] in, the same out.
    A word that nobody could read (None) spoils its run."""
    left = sorted(words, key=lambda w: w[1][0][0])
    out = []
    while left:
        run = [left.pop(0)]
        while len(run) < 9:
            last = run[-1][1]
            h, end, way = tall(last), (last[1] + last[2]) / 2, last[1] - last[0]
            way = way / max(1e-6, np.linalg.norm(way))
            near = []
            for w in left:
                step = (w[1][0] + w[1][3]) / 2 - end
                along, across = step @ way, abs(step[0] * way[1] - step[1] * way[0])
                if -0.3 * h < along < 1.1 * h and across < 0.3 * h and 0.6 < tall(w[1]) / h < 1.6:
                    near.append((along, id(w), w))
            if not near:
                break
            nearest = min(near)[2]
            left = [w for w in left if w is not nearest]
            run.append(nearest)
        if all(t for t, _ in run):
            quad = run[0][1]
            if len(run) > 1:                                    # the straight box around them all
                way = (run[-1][1][1] + run[-1][1][2]) - (run[0][1][0] + run[0][1][3])
                way = way / max(1e-6, np.linalg.norm(way))
                turn = np.array([way, [-way[1], way[0]]])
                flat = np.concatenate([q for _, q in run]) @ turn.T
                (x0, y0), (x1, y1) = flat.min(0), flat.max(0)
                quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ turn
            out.append((" ".join(t for t, _ in run), np.float32(quad)))
    return out


def rows(img, words):
    """Training rows, laid straight, with room around them for the crop to move in."""
    out = []
    for text, q in runs(words):
        h, w = tall(q), (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        way = q[1] - q[0]
        if h < LEAST or w < 0.15 * h or not KNOWN.issuperset(text) or w / h < 0.28 * len(text) * 0.6:
            continue
        if abs(math.degrees(math.atan2(way[1], way[0]))) > STEEP:
            continue
        s = min(1.0, 64 / h)                                    # a strip is 48 high, so more is waste
        W, H, m = max(2, round(w * s)), max(2, round(h * s)), round(0.6 * h * s)
        to = np.float32([[m, m], [m + W, m], [m + W, m + H], [m, m + H]])
        size = (W + 2 * m, H + 2 * m)
        part = img
        if s < 0.6:
            part, q = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), q * s
        crop = cv2.warpPerspective(part, cv2.getPerspectiveTransform(np.float32(q), to), size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out.append((cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 96])[1].tobytes(), (m, m, m + W, m + H), text))
    return out


def receipts(job):
    """The lines of every receipt in one file, whose first one is number `at` of the split."""
    import pyarrow.parquet as pq
    path, at = job
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
        for r in batch.to_pylist():
            at += 1
            if at - 1 in REPEATS:
                continue
            img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), 1)
            words = [(w["text"], np.float32([[w["quad"][f"x{k}"], w["quad"][f"y{k}"]] for k in range(1, 5)]))
                     for line in json.loads(r["ground_truth"])["valid_line"] for w in line["words"]]
            out.append(rows(img, words))
    return out


def photo(job):
    try:
        return fetch(*job)
    except OSError:                                             # a few photos are gone
        return None


def signs(job):
    path, words = job
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
    return [] if img is None else rows(img, [(t, np.float32(q)) for t, q in words])


def doubtful(kind, label, large, small):
    """Whether the answer is likely wrong. `large` and `small`: what each recogniser read, and how sure it was of its least sure letter."""
    (a, sure), (b, _) = large, small
    def bare(text): return text.replace(" ", "")
    if kind == "signs" and any(c in "'\"’‘“”´`" for c in label + a):    # TextOCR writes every quote the same way
        return True
    if label in (a, b):
        return False
    if bare(a) == bare(label):
        if kind == "receipts" and len(a.split()) > len(label.split()):  # "25. 000" is the reader's own fault, and worth teaching
            return False
        return sure > 0.9 or a == b
    if bare(a).replace(",", ".") == bare(label).replace(",", "."):      # CORD often swaps them
        return True
    if sure > 0.9 or (a and a == b and sure > 0.6):
        return True
    return kind == "signs" and (a.lower() == label.lower() or difflib.SequenceMatcher(None, a.lower(), label.lower()).ratio() < 0.55)


_readers = None


def reread(job):
    """What the larger and the smaller recogniser read on each line."""
    global _readers
    from textreader.recognizer import Recognizer

    from .train import cut
    rows, judges = job
    _readers = _readers or [Recognizer(path, 1) for path in judges]
    crops = [cut(r) for r in rows]
    return list(zip(*([("".join(c[0] for c in chars).strip(), min((c[1] for c in chars if not c[0].isspace()), default=0))
                       for chars, *_ in reader(crops)] for reader in _readers)))


def keep(kind, photos, pool, out, judges):
    """Saves the lines worth learning from, and practice lines from other photos. `photos` holds the lines of each photo."""
    found = [r for lines in photos for r in lines]
    parts = [(found[i:i + 64], judges) for i in range(0, len(found), 64)]
    read = [r for part in pool.map(reread, parts) for r in part]
    good = [not doubtful(kind, row[2], *r) for row, r in zip(found, read)]
    split = sum(map(len, photos[:int(len(photos) * 0.95)]))
    for folder, some in ((kind, range(split)), ("dev", range(split, len(found)))):
        rows = [found[i] for i in some if good[i]]
        (out / folder).mkdir(parents=True, exist_ok=True)
        (out / folder / f"{kind}.pkl").write_bytes(pickle.dumps(rows))
        print(len(rows), f"lines in {out / folder}", flush=True)


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser()
    p.add_argument("--photos", type=int, default=5000, help="how many photos of signs and things")
    p.add_argument("--cache", type=Path, default=Path("work/fetched"))
    p.add_argument("--out", type=Path, default=Path("work/photographs"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    (a.cache / "photos").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        judges = [fetch(JUDGES.format(name), a.cache / f"judge-{name}.onnx") for name in ("latin-large", "latin")]
        files, at = [], 0
        for k in PARTS:
            path = fetch(CORD.format(k), a.cache / f"cord-{k}.parquet")
            files.append((path, at))
            at += pq.ParquetFile(path).metadata.num_rows
        if at != 800:
            raise SystemExit(f"CORD's train split has {at} photos now, not 800, so REPEATS no longer names the right ones")
        keep("receipts", [lines for part in pool.map(receipts, files) for lines in part], pool, a.out, judges)
        marks = json.loads(fetch(TEXTOCR, a.cache / "textocr-train.json").read_bytes())
        jobs = []
        for k in random.Random(a.seed).sample(sorted(marks["imgs"]), len(marks["imgs"])):
            words = [marks["anns"][n] for n in marks["imgToAnns"].get(k, [])]
            words = [(None if w["utf8_string"] == "." else w["utf8_string"], np.reshape(w["points"], (-1, 2)).tolist()) for w in words if len(w["points"]) == 8]
            if sum(t is not None for t, _ in words) >= 4:
                jobs.append((PHOTO.format(k), a.cache / "photos" / f"{k}.jpg", words))
            if len(jobs) == a.photos:
                break
        del marks
        with ThreadPoolExecutor(24) as get:                     # many small files
            got = list(get.map(photo, [j[:2] for j in jobs]))
        keep("signs", list(pool.map(signs, [j[1:] for j, ok in zip(jobs, got) if ok], chunksize=16)), pool, a.out, judges)


if __name__ == "__main__":
    main()
