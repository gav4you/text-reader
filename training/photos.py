"""Fetches photos to draw training lines on.

    python -m training.photos --out work/photos

They come from https://picsum.photos, which serves photos from Unsplash under
the Unsplash licence. None is stored in this repository, and none is in the
benchmark, whose photos come with scikit-image and scikit-learn.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

from .fonts import get

SOURCE = "https://picsum.photos/id/{}/960/540"


def fetch(job):
    number, out = job
    path = out / f"{number}.jpg"
    if not path.exists():
        try:
            path.write_bytes(get(SOURCE.format(number)))
        except HTTPError as e:
            if e.code != 404:                              # some numbers have no photo
                raise
    return path.exists()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("work/photos"))
    p.add_argument("--count", type=int, default=500, help="how many numbers to ask for")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        print(sum(pool.map(fetch, [(i, a.out) for i in range(a.count)])), "photos")


if __name__ == "__main__":
    main()
