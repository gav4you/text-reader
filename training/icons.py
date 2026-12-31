"""Teaches the small network that tells icons from letters and digits (textreader/icons.py).

    python -m training.icons draw --out work/icons --photos work/photographs/receipts/lines.pkl work/photographs/signs/lines.pkl
    python -m training.icons train --data work/icons --passes 13
    python -m training.icons export --out textreader/models/icons.onnx

Every place it learns from has an icon or one or two letters or digits in the middle, drawn beside the same kinds of
neighbours, so that only the middle tells them apart. About a fifth are cut from real lines of receipts and signs. The icons are those of
training/lines.py, without those that our recogniser reads as letters; the benchmark draws its pages with another set. Draw about 280,000 places: that takes 20
minutes on four cores, and a pass over half of them five.
"""
import argparse
import io
import os
import pickle
import random
import string
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from textreader.icons import HIGH, WIDE, look, signs
from textreader.recognizer import Recognizer

from .lines import icon_sets
from .words import dictionary

SIDE = 72
SIZES = (10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 34)
UNITS = "mg g kg ml l cl cm mm m km A V W kW Hz h oz lb ft GB MB IU x of to if in no Do Dr AI TV PC UK US XL".split()
FORMS = ("({n})", "({n})", "{n}%", "{n}%", "+{n}%", "-{n}%", "{n}.", "{n},", "({a})", "({a}.", "{a})", "{a}.", "{n}+", "{n}h", "{n}°", "[{n}]", "{n}x", "x{n}", "{n}/", "'{n}",
         "{n}:", "*{n}", "No", "mm", "mg", "RM", "SR", "BO", "CA")


def draw_masks(icons):
    """Each icon as how much ink every pixel has, drawn by Chromium."""
    from playwright.sync_api import sync_playwright
    out, cell, row, many = [], SIDE + 8, 30, 750
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        view = browser.new_page(viewport=dict(width=row * cell, height=many // row * cell))
        for i in range(0, len(icons), many):
            view.set_content(f"<style>*{{margin:0}}body{{line-height:0;color:#000}}i{{display:inline-block;width:{cell}px;height:{cell}px;padding:4px;box-sizing:border-box;"
                             f"overflow:hidden}}svg{{width:{SIDE}px;height:{SIDE}px}}</style>" + "".join(f"<i>{s}</i>" for s in icons[i:i + many]))
            page = 255 - np.asarray(Image.open(io.BytesIO(view.screenshot())).convert("L"))
            for k in range(len(icons[i:i + many])):
                y, x = (v * cell + 4 for v in divmod(k, row))
                m = page[y:y + SIDE, x:x + SIDE]
                if 60 < (m > 128).sum() < 4500:
                    out.append(m)
        browser.close()
    return np.stack(out)


def lettered(masks, tries=4):
    """Which icons our own recogniser reads as one or two letters or digits more than once: some are letters after
    all ("G" of a brand), and a plain ring can't be told from an O. Learning them as icons would cost real letters."""
    read, r, hits = Recognizer(), np.random.default_rng(3), np.zeros(len(masks), int)
    for turn in range(tries):
        for i in range(0, len(masks), 200):
            crops = []
            for m in masks[i:i + 200]:
                size = int(r.choice([14, 16, 18, 20, 24]))
                ink = np.asarray(Image.fromarray(m).resize((size, size), Image.BOX)).astype(np.float32) / 255
                if turn % 2:
                    ink = cv2.GaussianBlur(ink, (0, 0), 0.05 * size)
                pad = int(0.15 * size)
                crops.append(np.repeat((255 * (1 - np.pad(ink, ((pad, pad), (2 * pad, 2 * pad))))).astype(np.uint8)[:, :, None], 3, 2))
            for k, (chars, _) in enumerate(read(crops)):
                text = signs("".join(c[0] for c in chars))
                hits[i + k] += text.isascii() and 0 < len(text) < 3 and min(c[1] for c in chars) > 0.3
    return hits > 1


def complete(path):
    """Whether a font file has the digits. Those that end in "-ext" draw boxes instead."""
    font = ImageFont.truetype(io.BytesIO(path.read_bytes()), 20)
    return len({bytes(font.getmask(c)) for c in "0123456789ABCgkx"}) > 14


def short(r):
    """One or two letters or digits as they stand in tables, lists and beside numbers."""
    n = str(r.randint(0, 9)) if r.random() < 0.6 else str(r.randint(10, 99))
    q = r.random()
    if q < 0.15:
        return r.choice(FORMS).format(n=n, a=r.choice(string.ascii_letters))
    if q < 0.58:
        return n
    if q < 0.79:
        return r.choice(string.ascii_letters) if r.random() < 0.6 else r.choice("0OOooQQqGCeeaacsnmuwzIl1i8B")
    return r.choice(UNITS) if q < 0.96 else r.choice(["$", "€", "#", "-", "+"]) + str(r.randint(0, 9))


def cut(r, lines):
    """A letter or digit, or a whole short word, of a real line: the grey picture and its box."""
    picture, (x0, y0, x1, y1), text = r.choice(lines)
    if y1 - y0 < 5 or x1 - x0 < 2 or (y1 - y0 > 2.5 * (x1 - x0) and len(text) > 1):
        return None
    if sum(c.isalnum() for c in text) > 2:
        wide, i = (x1 - x0) / len(text), r.randrange(len(text))
        if not text[i].isalnum():
            return None
        x0, x1 = x0 + i * wide, x0 + (i + 1) * wide
    return np.asarray(Image.open(io.BytesIO(picture)).convert("L")), [x0, y0, x1, y1]


def frame(r, size, wide, high, half, icon):
    """A ring, badge, key or pill around the middle, as steps, counts and buttons have: its ink, whether it's filled, and half its width."""
    up = size * r.uniform(0.95, 1.5) if icon else size * r.uniform(0.52, 1.25)
    across, line = max(up, half + r.uniform(0.08, 0.3) * size), max(1, round(size * r.uniform(0.04, 0.16)))
    if r.random() < 0.3:
        across *= r.uniform(1.1, 1.7)
    filled, around = r.random() < 0.6, r.choice([1, 1, 1, 0.1, 0.25, 0.4]) * up
    big = Image.new("L", (4 * wide, 4 * high), 0)
    place = [4 * (wide / 2 - across), 4 * (high / 2 - up), 4 * (wide / 2 + across), 4 * (high / 2 + up)]
    ImageDraw.Draw(big).rounded_rectangle(place, 4 * around, fill=255 if filled else None, outline=255, width=4 * line)
    return np.asarray(big.resize((wide, high), Image.BOX)).astype(np.float32) / 255, filled, across


def scene(r, size, font, words, masks, icon):
    """A line with an icon or a short word in the middle: the grey picture and the box of the middle."""
    wide, high = 12 * size, 5 * size
    ink = Image.new("L", (wide, high), 0)
    d = ImageDraw.Draw(ink)
    cx, cy = wide / 2, high / 2

    def put(x, s):
        s = max(6, int(s))
        ink.paste(Image.fromarray(masks[r.randrange(len(masks))]).resize((s, s), Image.BOX if s < SIDE else Image.BILINEAR), (int(x - s / 2), int(cy - s / 2)))
        return s

    framed = r.random() < 0.3
    if icon:
        half = put(cx, size * r.uniform(0.7, 1.9)) / 2
        ys, xs = np.nonzero(np.asarray(ink) > 60)
        if len(xs) < 8:
            return None
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        for i in (0, 1):                                           # the line finder often marks a part of it
            if r.random() < (0.4, 0.2)[i]:
                part = r.uniform(0.3 + 0.2 * i, 0.9) * (box[i + 2] - box[i])
                box[i] = r.uniform(box[i], box[i + 2] - part)
                box[i + 2] = box[i] + part
        pad = 0.13 * (box[3] - box[1])
        box = [box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad]
    else:
        text = r.choice(string.ascii_letters) if framed and r.random() < 0.4 else short(r)
        x0, _, x1, _ = d.textbbox((0, 0), text, font)
        y, half = cy - 0.62 * size, (x1 - x0) / 2
        d.text((cx - (x0 + x1) / 2, y), text, 255, font)
        box = [cx - half - 1, y + 0.05 * size, cx + half + 1, y + 1.25 * size]
        rows = np.nonzero(np.asarray(ink).max(1) > 60)[0]
        if len(rows) and r.random() < 0.5:
            box[1], box[3] = rows[0] - 0.15 * size, rows[-1] + 0.15 * size
    around, filled, across = frame(r, size, wide, high, half, icon) if framed else (None, False, half)
    half, middle = max(half, across), np.asarray(ink).astype(np.float32) / 255
    for side in (-1, 1):
        q, gap = r.random(), r.choice([0.25, 0.3, 0.4, 0.6, 0.9, 1.4]) * size
        if q >= 0.88:
            s = size * r.uniform(0.8, 1.5)
            put(cx + side * (half + gap + s / 2), s)
        elif q >= 0.4:
            word = r.choice(words) if r.random() < 0.75 else str(r.randint(0, 9999))
            d.text((cx + half + gap if side > 0 else cx - half - gap - d.textlength(word, font), cy - 0.62 * size), word, 255, font)
    if r.random() < 0.3:                                           # a line above or below
        d.text((r.uniform(0, wide / 2), cy + r.choice([-2.1, 0.9]) * size), " ".join(r.choice(words) for _ in range(3)), 255, font)
    ink = np.asarray(ink).astype(np.float32) / 255
    front, back = r.choice([0, 0, 17, 40, 85, 120, 160, 255, 255, 235]), r.choice([255, 255, 255, 245, 230, 200, 20, 0, 40, 120])
    if abs(front - back) < 60:
        return None
    grey = back + (front - back) * ink
    if around is not None:
        shade = r.choice([front, r.randint(0, 255)])
        if abs(shade - back) < (8 if filled else 40):
            return None
        grey += (shade - back) * around * (1 - ink)
        if filled:                                                 # the sign in it is light on dark, or dark on light
            sign = r.choice([front, 255, 255, 0]) if r.random() < 0.8 else r.randint(0, 255)
            if abs(sign - shade) < 60:
                return None
            grey += (sign - front) * middle * (middle > 0)
        if r.random() < 0.25:                                      # the line finder can take it for a part of the word
            box = [cx - across, cy - box[3] / 2 + box[1] / 2 - 0.1 * size, cx + across, cy + box[3] / 2 - box[1] / 2 + 0.1 * size]
    elif r.random() < 0.15 and abs(255 - back - front) > 60:       # on a badge
        y, x = np.mgrid[:high, :wide]
        grey = np.where(np.hypot(y - cy, x - cx) < size * r.uniform(1.1, 1.6), grey, 255 - back + (front - 255 + back) * ink)
    return grey.astype(np.uint8), box


def worsen(r, dice, grey, box):
    """Blurred, shrunk, noisy or squeezed."""
    if r.random() < 0.7:
        grey = cv2.GaussianBlur(grey, (0, 0), r.uniform(0.4, 0.13 * max(6, box[3] - box[1])))
    if r.random() < 0.35:
        by = r.uniform(0.45, 0.9)
        grey, box = cv2.resize(grey, None, fx=by, fy=by, interpolation=cv2.INTER_AREA), [v * by for v in box]
    if r.random() < 0.4:
        grey = np.clip(grey + dice.normal(0, r.uniform(1, 12), grey.shape), 0, 255).astype(np.uint8)
    if r.random() < 0.5:
        grey = cv2.imdecode(cv2.imencode(".jpg", grey, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 90)])[1], cv2.IMREAD_GRAYSCALE)
    return grey, box


def places(job):
    """`count` places to look at, and 1 for each that is an icon."""
    seed, count, fonts, photos, masks = job
    cv2.setNumThreads(1)
    r, dice, masks = random.Random(seed), np.random.default_rng(seed), np.load(masks)
    faces = [f.read_bytes() for f in r.sample(fonts, min(300, len(fonts)))]
    words = [w for w in dictionary() if len(w) > 2]
    real = [x for f in photos for x in pickle.loads(Path(f).read_bytes()) if any(c.isalnum() for c in x[2])]
    lone = [x for x in real if sum(c.isalnum() for c in x[2]) < 3]
    out, kinds = np.empty((count, HIGH, WIDE), np.uint8), np.empty(count, np.uint8)
    n = 0
    while n < count:
        icon = 0
        if real and r.random() < 0.22:
            made = cut(r, lone if lone and r.random() < 0.6 else real)
        else:
            icon, size = int(r.random() < 0.5), r.choice(SIZES)
            made = scene(r, size, ImageFont.truetype(io.BytesIO(r.choice(faces)), size), words, masks, icon)
        if made is None:
            continue
        grey, box = worsen(r, dice, *made) if r.random() < 0.5 else made
        high = box[3] - box[1]
        x, y = (box[0] + box[2]) / 2 + r.gauss(0, 0.08) * high, (box[1] + box[3]) / 2 + r.gauss(0, 0.06) * high
        high *= r.uniform(0.85, 1.2)
        seen = look(np.ascontiguousarray(grey), (x, y - high / 2, x, y + high / 2))
        if np.ptp(cv2.blur(seen[8:32, 24:56], (3, 3)).astype(int)) >= 14:      # or there is nothing to see
            out[n], kinds[n], n = seen, icon, n + 1
    return out, kinds


def draw(a):
    a.out.mkdir(parents=True, exist_ok=True)
    icons = icon_sets()
    random.Random(a.seed).shuffle(icons)
    masks = draw_masks(icons[:9000])
    np.save(a.out / "masks.npy", masks[~lettered(masks)])
    fonts = [f for f in sorted((a.fonts / "train").rglob("*.woff2")) if complete(f)]
    share = [a.count // a.workers] * a.workers + [max(1000, a.count // 40)]
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(places, [(a.seed * 1000 + i, n, fonts, a.photos, a.out / "masks.npy") for i, n in enumerate(share)]))
    np.savez(a.out / "train.npz", x=np.concatenate([p[0] for p in parts[:-1]]), y=np.concatenate([p[1] for p in parts[:-1]]))
    np.savez(a.out / "dev.npz", x=parts[-1][0], y=parts[-1][1])


def network(wide=24):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, before = [], 1
            for after, step in ((1, 2), (2, 1), (2, 1), (4, 2), (4, 1), (6, 2), (6, 1)):
                layers += [nn.Conv2d(before, after * wide, 3, step, 1, bias=False), nn.BatchNorm2d(after * wide), nn.ReLU()]
                before = after * wide
            self.f, self.d, self.o = nn.Sequential(*layers), nn.Dropout(0.3), nn.Linear(before * 15, 1)
            down = torch.tensor([[3, 3, 0, 0, 0], [0, 2, 2, 2, 0], [0, 0, 0, 3, 3]]) / 6
            self.register_buffer("down", down, persistent=False)

        def forward(self, x):
            x = self.f(x)                                          # 5 rows of 10, brought to 3 of 5: where something stands matters
            x = self.down @ (x[..., 0::2] + x[..., 1::2]) / 2
            return self.o(self.d(x.flatten(1)))[:, 0]
    return Net()


def train(a):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as loss

    from textreader.icons import level
    torch.manual_seed(5)
    (x, y), (tx, ty) = ((d["x"], d["y"]) for d in (np.load(a.data / "train.npz"), np.load(a.data / "dev.npz")))
    net, batch = network(), 256
    if a.start:
        net.load_state_dict(torch.load(a.start))
    steps = a.passes * (len(x) // batch)
    tune = torch.optim.AdamW(net.parameters(), a.rate / 10, weight_decay=0.02)
    pace = torch.optim.lr_scheduler.OneCycleLR(tune, a.rate, total_steps=steps)
    dice, began = np.random.default_rng(5), time.time()
    for turn in range(a.passes):
        net.train()
        for at in np.array_split(dice.permutation(len(x))[:len(x) // batch * batch], len(x) // batch):
            seen = torch.from_numpy(level(x[at]) * dice.choice([-1, 1], (len(at), 1, 1, 1)).astype(np.float32))
            true = torch.from_numpy(y[at].astype(np.float32))
            wrong = (loss(net(seen), true * 0.98 + 0.01, reduction="none") * (1.5 - 0.5 * true)).mean()      # a lost digit is worse than a kept icon
            tune.zero_grad()
            wrong.backward()
            tune.step()
            pace.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(torch.from_numpy(level(tx)))).numpy()
        print(turn, f"icons seen {(p[ty == 1] > 0.8).mean():.4f}, text taken for icons {(p[ty == 0] > 0.8).mean():.4f}, {time.time() - began:.0f} s", flush=True)
        torch.save(net.state_dict(), a.weights)


def export(a):
    import torch
    net = network()
    net.load_state_dict(torch.load(a.weights))
    n = {0: "n"}
    torch.onnx.export(net.eval(), (torch.zeros(2, 1, HIGH, WIDE),), a.out, input_names=["x"], output_names=["icon"], dynamic_axes=dict(x=n, icon=n), opset_version=17, dynamo=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("draw")
    d.add_argument("--count", type=int, default=280_000)
    d.add_argument("--fonts", type=Path, default=Path("work/fonts"))
    d.add_argument("--photos", nargs="*", default=[], help="files of real lines as training/photographs.py writes them")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--out", type=Path, default=Path("work/icons"))
    d.set_defaults(run=draw)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=Path("work/icons"))
    t.add_argument("--passes", type=int, default=13)
    t.add_argument("--rate", type=float, default=2e-3)
    t.add_argument("--start", type=Path)
    t.add_argument("--weights", type=Path, default=Path("work/icons.pt"))
    t.set_defaults(run=train)
    e = sub.add_parser("export")
    e.add_argument("--weights", type=Path, default=Path("work/icons.pt"))
    e.add_argument("--out", type=Path, default=Path("textreader/models/icons.onnx"))
    e.set_defaults(run=export)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
