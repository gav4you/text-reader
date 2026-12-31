"""TXT-005: draws icons, letters and digits that the check was not trained on, and counts how often it takes one for the other.

    python test.py FOLDER [--seed NUMBER]

It fails if the check misses more than the record allows, or if the same answers in another order pass, too.
"""
import argparse
import random
import re
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from textreader.icons import LIMITS, IconCheck  # noqa: E402
from training.fonts import GROUPS, fetch, package  # noqa: E402
from training.lines import LETTERED  # noqa: E402

LOOKS = {"clean": 0, "blurred": 0.07, "badly blurred": 0.11, "in a frame": 0.04}            # the blur, as a share of the letters' size
SIGNS = "0011223344556677889ABCDEFGHIKLMNOPQRSTUVWXYZabcdefghkmnopqrstuvwxyz"
LEAST = {"clean": 0.75, "blurred": 0.5, "badly blurred": 0.25, "in a frame": 0.5}          # icons that have to be seen as such
MOST = {"clean": 0.002, "blurred": 0.005, "badly blurred": 0.02, "in a frame": 0.005}        # letters and digits that may be taken for icons

MARKED = {"in a frame": 0.05}                                           # and those that may be marked as unsure


def tabler():
    """The icons as a font, and the sign for each that shows no letter, digit or mark."""
    files, version, _ = package("@tabler/icons-webfont")
    css = files["dist/tabler-icons.css"].decode()
    found = re.findall(r"\.ti-([\w-]+):before\s*\{\s*content:\s*\"\\([0-9a-f]+)\"", css)
    print("Tabler", version)
    return files["dist/fonts/tabler-icons.ttf"], [chr(int(code, 16)) for name, code in found if not LETTERED.search(name)]


def picture(r, middle, font, face, size, blur, framed=False):
    """A line with `middle` between two words, and the box of it. `framed` puts it in a ring, a badge or a key."""
    paper, ink = r.choice([("#ffffff", "#111111"), ("#ffffff", "#666666"), ("#1c1c28", "#eeeeee"), ("#eef3ff", "#1a3c8a")])
    img = Image.new("RGB", (14 * size, 5 * size), paper)
    d, plain = ImageDraw.Draw(img), ImageFont.truetype(BytesIO(face), size)
    x0, y0, x1, y1 = d.textbbox((7 * size, 2.5 * size), middle, font, anchor="mm")
    pad, end, start = 0.15 * (y1 - y0), x1, x0
    if framed:
        half = max(x1 - x0, y1 - y0) * r.uniform(0.75, 0.95) + 2
        colour, filled = r.choice([ink, "#c62828", "#1565c0", "#2e7d32"]), r.random() < 0.5
        d.rounded_rectangle((7 * size - half, 2.5 * size - half, 7 * size + half, 2.5 * size + half), r.choice([half, half, 0.25 * half]),
                            fill=colour if filled else None, outline=colour, width=max(1, size // 12))
        end, start = 7 * size + half, 7 * size - half
    d.text((7 * size, 2.5 * size), middle, paper if framed and filled else ink, font, anchor="mm")
    if r.random() < 0.7:
        d.text((end + r.uniform(0.4, 1) * size, 2.5 * size), r.choice(["Rooms", "Total", "Settings", "12 May", "Guests"]), ink, plain, anchor="lm")
    if r.random() < 0.4:
        d.text((start - r.uniform(0.4, 1) * size, 2.5 * size), r.choice(["Page", "Size", "Table", "No."]), ink, plain, anchor="rm")
    seen = np.asarray(img)
    if blur:
        seen = np.ascontiguousarray(cv2.GaussianBlur(seen, (0, 0), blur * size))
    return seen, (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=20270120)
    p.add_argument("--count", type=int, default=2000)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    faces = [(a.folder / "test" / family / f"{weight}.woff2").read_bytes() for family in GROUPS["test"].split() for weight in fetch(family, "test", a.folder)["weights"][::3]]
    font, icons = tabler()
    r, check, failed = random.Random(a.seed), IconCheck(), []
    print(f"{len(icons)} icons, {len(faces)} faces, limit {LIMITS.out}\n")
    for look, blur in LOOKS.items():
        true, p_icon, what = [], [], []
        for i in range(2 * a.count):
            icon, size, face = i % 2, r.choice([14, 16, 18, 20, 24, 28]), r.choice(faces)
            text = r.choice(icons) if icon else r.choice(SIGNS) if r.random() < 0.7 else str(r.randint(10, 99))
            drawn = ImageFont.truetype(BytesIO(font), round(size * r.uniform(1, 1.5)), layout_engine=ImageFont.Layout.BASIC) if icon else ImageFont.truetype(BytesIO(face), size)
            true.append(icon)
            what.append(text)
            seen, box = picture(r, text, drawn, face, size, blur, look == "in a frame")
            p_icon.append(float(check.chances(seen, [box])[0]))
        true, out, marked = np.array(true, bool), np.array(p_icon) > LIMITS.out, np.array(p_icon) > LIMITS.doubt
        seen, lost = out[true].mean(), out[~true].mean()
        mixed = out[r.sample(range(len(out)), len(out))][~true].mean()
        print(f"{look:14} icons seen as icons {seen:.1%}, letters and digits taken for icons {out[~true].sum()} of {a.count}: "
              f"{[w for w, o, t in zip(what, out, true) if o and not t][:12]}, "
              f"above the limit for unsure {marked[~true].sum()}. In another order {mixed:.1%}")
        failed += [f"{look}: {why}" for why, bad in [("too few icons", seen < LEAST[look]), ("too many letters", lost > MOST[look]), ("too many letters marked", marked[~true].mean() > MARKED.get(look, 1)),
                                                     ("the test passes answers in another order", mixed <= MOST[look])] if bad]
    print("\nFailed:", "; ".join(failed) or "nothing")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
