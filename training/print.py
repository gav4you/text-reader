"""Draws lines as thermal and dot-matrix printers leave them, photographed: faint, streaked, dotted and creased.

    python -m training.print --lines 40000 --prices 0.15 --out work/print/lines.pkl

Rows have the form of `training.lines`: (picture, box of the text, true text).
"""
import argparse
import io
import pickle
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import LATIN
from .fonts import load
from .words import MONTHS, Text, alike, dictionary

PRINTERS = ("mono", "code", "courier", "cousine", "condensed", "narrow", "arimo", "lekton", "b612", "trispace")
PLAIN = frozenset(map(chr, range(32, 127))) | {"£", "€"}         # what every one of these fonts holds
HEADS = ("TOTAL|Total|SUBTOTAL|Subtotal|Sub Total|SUB TOTAL|GRAND TOTAL|CASH|Cash|CHANGE|Change|TAX|Tax|VAT|Discount|DISC|Service|SVC CHG|Rounding|"
         "QTY|Qty|Item|ITEMS|Price|Amount|DEBIT|CREDIT|VISA|TIP|Balance|Table|Guest|Order|ORDER|Invoice|Receipt|Cashier|Server|Date|Time|Terminal|"
         "Member|Points|Paid|PAID|Net|Gross|Tel|TEL|Ref|REF NO|AUTH|Take Away|DINE IN|Thank You|THANK YOU").split("|")
SIGNS = ("$", "$", "€", "£", "Rp", "Rp ", "Rp. ", "RM", "USD ", "kr ", "")


class Slip:
    """Random lines as receipts and tickets have them."""

    def __init__(self, text, seed, prices=0.0, codes=0.0):
        self.text, self.rng, self.prices, self.codes = text, random.Random(seed), prices, codes

    def number(self):
        r = self.rng
        n = r.choice([r.randrange(10), r.randrange(100), r.randrange(1000), r.randrange(10 ** 6), r.randrange(1, 900) * 500, r.randrange(1, 200) * 1000])
        point = r.choice(",,.")                               # as on real receipts, where most write 24,000
        whole = f"{n:,}".replace(",", point if r.random() < 0.9 else "")
        cents = r.choice(["", "", "00", f"{r.randrange(100):02}", f"{r.randrange(100):02}"])
        return whole + ((("." if point == "," else ",") if n > 999 else r.choice("...,")) + cents if cents else "")

    def money(self):
        r = self.rng
        return r.choice(["", "", "", "-", "@", "x "]) + (r.choice(SIGNS) if r.random() < 0.35 else "") + self.number() + (r.choice(["-", ",-", "%", " T", "A", " B"]) if r.random() < 0.08 else "")

    def thing(self):
        r = self.rng
        words = " ".join(self.text.word() if r.random() < 0.7 else self.text.invented() for _ in range(r.choice([1, 2, 2, 3])))
        return r.choice([str.upper, str.upper, str.title, str.capitalize, str])(words)

    def line(self):
        """Mostly with every digit as likely as the next. Real prices are full of zeros, and teach the reader to take a faint 9 or 6 for one."""
        r = self.rng
        if r.random() < self.codes:
            return r.choice([lambda: alike(r), lambda: alike(r), lambda: f"{r.choice(HEADS)}{r.choice([':', ' :', ' #', ''])} {alike(r)}", lambda: f"{alike(r)} {self.number()}", lambda: f"{self.thing()} {alike(r)}"])().strip()[:44]
        line = self.usual()
        return line if r.random() < 0.3 else re.sub(r"\d", lambda _: r.choice("0123456789"), line)

    def usual(self):
        r, d = self.rng, lambda n: "".join(self.rng.choice("0123456789") for _ in range(n))
        if r.random() < self.prices:
            return " ".join(self.money() for _ in range(r.choice([1, 1, 1, 2]))).strip()[:44]
        return r.choice([
            lambda: str(r.randrange(10)), lambda: str(r.choice([0, 1, 1, 1, 2])), lambda: str(r.randrange(100)), lambda: r.choice(["1x", "x1", "1 x", f"{r.randrange(1, 20)}x", f"x{r.randrange(1, 20)}", f"{r.randrange(1, 9)} PCS"]),
            self.money, self.money, self.money, self.money, self.number, self.number,
            self.thing, self.thing, self.thing, lambda: f"{r.randrange(1, 12)} {self.thing()}", lambda: f"{r.randrange(1, 12)} {self.thing()}",
            lambda: r.choice(HEADS), lambda: r.choice(HEADS), lambda: r.choice(HEADS) + r.choice([":", " :", ""]) + " " + self.money(), lambda: f"{r.choice(HEADS)} ({r.randrange(1, 30)}%)",
            lambda: f"{r.randrange(1, 32):02}{(s := r.choice('/-.'))}{r.randrange(1, 13):02}{s}{r.choice([r.randrange(2000, 2035), f'{r.randrange(35):02}'])}",
            lambda: f"{r.randrange(24):02}:{r.randrange(60):02}{r.choice(['', '', f':{r.randrange(60):02}', ' PM', ' AM'])}",
            lambda: f"{r.randrange(1, 32)} {r.choice(MONTHS)} {r.randrange(2000, 2035)} {r.randrange(24):02}:{r.randrange(60):02}",
            lambda: "#" + d(r.randrange(2, 8)), lambda: d(r.randrange(5, 14)), lambda: f"{r.choice(HEADS)} #{d(r.randrange(1, 7))}", lambda: "*" * r.choice([4, 8, 12]) + d(4), lambda: f"{d(3)}-{d(3)}-{d(4)}", lambda: f"({d(3)}) {d(3)}-{d(4)}",
            lambda: f"{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{d(r.randrange(1, 6))}", self.text.line, self.text.line,
        ])().strip()[:44]


def inked(line, face, size):
    """The line as ink from 0 to 1, with room around it, and the box of its letters."""
    font = ImageFont.truetype(io.BytesIO(face), size)
    x0, y0, x1, y1 = font.getbbox(line)
    up, down = font.getmetrics()
    m = round(0.6 * size)
    img = Image.new("L", (x1 - min(0, x0) + 2 * m, up + down + 2 * m))
    ImageDraw.Draw(img).text((m - min(0, x0), m), line, 255, font)
    ink = np.asarray(img, np.float32) / 255
    seen = np.argwhere(ink > 0.3)
    if not len(seen):
        return None
    return ink, (int(seen[:, 1].min()), m + round(0.12 * up), int(seen[:, 1].max()) + 1, m + up + round(0.6 * down))


def dotted(ink, box, r):
    """The same line made of a printer's pins: a coarse grid of round dots."""
    pins = r.choice([11, 13, 15, 17, 20])
    pitch = (box[3] - box[1]) / pins
    h, w = ink.shape
    grid = cv2.resize(ink, (max(1, round(w / pitch)), max(1, round(h / pitch))), interpolation=cv2.INTER_AREA)
    grid = (grid > r.uniform(0.32, 0.45)).astype(np.float32)
    n = 7
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    dot = np.clip(r.uniform(0.42, 0.62) * n + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return cv2.resize(np.kron(grid, dot), (w, h), interpolation=cv2.INTER_AREA)


def printed(line, face, r):
    """A photograph of the printed line: (picture, box of the text)."""
    size = r.choice([34, 40, 48])
    made = inked(line, face, size)
    if made is None:
        return None
    ink, box = made
    h, w = ink.shape
    g = np.random.default_rng(r.randrange(2 ** 32))
    if r.random() < 0.45:
        ink = dotted(ink, box, r)
    elif r.random() < 0.4:                                   # bold or worn thin
        kernel = np.ones((2, 2), np.uint8)
        ink = (cv2.dilate if r.random() < 0.6 else cv2.erode)(ink, kernel)
    if r.random() < 0.4:                                     # a neighbour's feet or heads
        shift = r.choice([-1, 1]) * round((box[3] - box[1]) * r.uniform(0.95, 1.25))
        other = np.zeros_like(ink)
        if shift > 0:
            other[shift:] = ink[:-shift]
        else:
            other[:shift] = ink[-shift:]
        ink = np.maximum(ink, np.roll(other, r.randrange(w), 1))
    if r.random() < 0.35:                                    # the heating head skips
        patchy = cv2.resize(g.uniform(0, 1, (max(2, h // 6), max(2, w // 6))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        ink = ink * np.clip(1 - r.uniform(0.2, 0.7) * patchy, 0, 1)
    if r.random() < 0.2:                                     # dead pins leave pale streaks along the line
        for _ in range(r.randint(1, 3)):
            at = r.randrange(box[1], box[3])
            ink[at:at + r.randint(1, 2)] *= r.uniform(0.1, 0.6)
    if r.random() < 0.3:                                     # fading towards one end
        ink = ink * np.linspace(*r.sample([1, r.uniform(0.35, 0.8)], 2), w, dtype=np.float32)
    paper = np.float32([r.uniform(95, 250)] * 3) * [r.uniform(0.86, 1.04) for _ in range(3)]
    strength = r.uniform(0.18, 0.5) if r.random() < 0.45 else r.uniform(0.5, 0.95)
    hue = np.float32(r.choice([(1, 1, 1), (1, 1, 1), (0.55, 0.9, 1), (0.7, 1, 0.9)]))        # black, blue or purple ink
    light = cv2.resize(g.uniform(0.78, 1.06, (2, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = paper * light[..., None] * (1 - ink[..., None] * strength * hue)
    if r.random() < 0.3:                                     # a crease: shade on one side, light on the other, letters moved
        slope, at, wide = r.uniform(-1.2, 1.2), r.uniform(0.1, 0.9) * w, r.uniform(1.5, 0.3 * size)
        y, x = np.mgrid[:h, :w].astype(np.float32)
        across = (x + slope * (y - h / 2) - at) / wide
        img = img * (1 - r.uniform(0.1, 0.4) * across * np.exp(-across ** 2))[..., None]
        move = r.uniform(0.02, 0.06) * size * np.tanh(across)
        img = cv2.remap(img.astype(np.float32), x, (y + move).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if r.random() < 0.5:                                     # not quite level, on paper that isn't flat
        y, x = np.mgrid[:h, :w].astype(np.float32)
        bend = (x / w - 0.5) * r.uniform(-0.12, 0.12) * size + r.uniform(0, 0.05) * size * np.sin(x / w * r.uniform(2, 7) + r.uniform(0, 6))
        img = cv2.remap(img.astype(np.float32), x, y + bend.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    s = r.uniform(11, 44) / (box[3] - box[1])                # as large as the camera sees it
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), max(0.3, r.uniform(0.25, 0.6) / s))
    wide = r.choice([1, 1, r.uniform(0.7, 1.2)])
    img = cv2.resize(img, (max(4, round(w * s * wide)), max(4, round(h * s))), interpolation=cv2.INTER_AREA)
    img = img + g.normal(0, r.uniform(0.5, 6), img.shape)
    box = (round(box[0] * s * wide), round(box[1] * s), round(box[2] * s * wide), round(box[3] * s))
    return np.clip(img, 0, 255).astype(np.uint8), box


def some(job):
    count, seed, fonts, group, prices, codes = job
    r = random.Random(seed)
    text = Text(dictionary(held=group != "train"), LATIN, seed=seed)
    slip, out = Slip(text, seed + 1, prices, codes), []
    faces = [Path(fonts) / group / f["family"] / f"{w}.woff2" for f in load(fonts, group) if any(k in f["family"] for k in PRINTERS) for w in f["weights"]]
    data = {f: f.read_bytes() for f in faces if f.exists()}
    while len(out) < count:
        line = slip.line()
        made = PLAIN.issuperset(line) and line and printed(line, r.choice(list(data.values())), r)
        if made:
            out.append((cv2.imencode(".jpg", made[0], [cv2.IMWRITE_JPEG_QUALITY, r.randint(60, 97)])[1].tobytes(), made[1], line))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines", type=int, default=20000)
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--group", default="train")
    p.add_argument("--prices", type=float, default=0.0, help="the share of lines that are only prices, where a comma and a full stop must be told apart")
    p.add_argument("--codes", type=float, default=0.0, help="the share of lines with a code, where S and 5, 1 and l, 0 and O must be told apart")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(min(500, a.lines - n), a.seed * 100_003 + n, a.fonts, a.group, a.prices, a.codes) for n in range(0, a.lines, 500)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(some, jobs) for r in part]
    a.out.write_bytes(pickle.dumps(rows))
    print(len(rows), "lines")


if __name__ == "__main__":
    main()
