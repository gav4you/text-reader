"""Fetches real pictures without emojis, for the finder to learn what to leave alone.

    python -m emojireader.training.empty          # 700 pictures, about 150 MB, into work/no-emojis

Drawn pages alone left it seeing emojis in the creases and specks of scanned
receipts and in the logos on photographed signs. Only training splits are used:
receipts from CORD (CC BY 4.0) and street and shop photos from TextOCR (words
CC BY 4.0, photos from Open Images, CC BY 2.0). Reading CORD needs pyarrow.
"""
import argparse
import io
import json
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

CORD = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/train-{}.parquet"
PARTS = ("00000-of-00004-b4aaeceff1d90ecb", "00001-of-00004-7dbbe248962764c5")
# Photos in those parts, counted from 0, that CORD also has in a test split or repeats
REPEATS = frozenset((6, 15, 44, 56, 84, 97, 107, 109, 133, 148, 164, 207, 215, 221, 227, 234, 251, 256, 263, 283, 285, 325, 353, 354, 360, 391))
TEXTOCR = "https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_train.json"
PHOTO = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
MOST = 1800        # pixels along the longer side


def get(url):
    try:
        with urlopen(url, timeout=120) as r:
            return r.read()
    except OSError as e:
        print("left out", url, e)


def smaller(picture):
    img = cv2.imdecode(np.frombuffer(picture, np.uint8), 1)
    scale = MOST / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()


def signs(rng, many):
    names = sorted(json.loads(get(TEXTOCR))["imgs"])
    rng.shuffle(names)
    with ThreadPoolExecutor(8) as pool:
        return [p for p in pool.map(lambda n: get(PHOTO.format(n)), names[:many]) if p]


def receipts(rng, many):
    import pyarrow.parquet as pq
    rows = [r["bytes"] for part in PARTS for r in pq.read_table(io.BytesIO(get(CORD.format(part))), columns=["image"])["image"].to_pylist()]
    rows = [r for i, r in enumerate(rows) if i not in REPEATS]
    rng.shuffle(rows)
    return rows[:many]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signs", type=int, default=450)
    p.add_argument("--receipts", type=int, default=250)
    p.add_argument("--out", type=Path, default=Path("work/no-emojis"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, some in (("signs", signs(random.Random(5), a.signs)), ("receipts", receipts(random.Random(5), a.receipts))):
        (a.out / f"{name}.pkl").write_bytes(pickle.dumps([smaller(x) for x in some]))
        print(name, len(some))


if __name__ == "__main__":
    main()
