"""Trains the network that names an emoji once the reader has found one.

    python -m emojireader.training.train draw                                   # pictures of emojis, icons and words, about 5 minutes
    python -m emojireader.training.train head                                   # fits only the last layer to the donor, about 5 minutes
    cp work/namer.pt work/head.pt
    python -m emojireader.training.train train --start work/head.pt --minutes 100
    python -m emojireader.training.train blend --start work/head.pt             # back towards the donor by three tenths
    cp work/namer.pt work/first.pt
    python -m emojireader.training.train train --start work/first.pt --minutes 110 --rate 1.5e-4 --side 96 --seed 1
    python -m emojireader.training.train blend --start work/first.pt
    # and again for the larger network: --donor convnext_large_mlp.clip_laion2b_augreg --side 96 --batch 64
    # --model work/large.pt all along. Three rounds at --rate 1e-4, then the average of the last two (blend with --share 0.5)
    python -m emojireader.training.train export --side 96 --beside work/large.pt

The model here was made this way, except that the first round went on from a 20-minute training at `--rate 1e-4`,
that the first blend took half of the donor's share from that one, and that the second round had more drawings
and icons than the first. The larger network is the average of its second and third round, each moved back
three tenths first; the third brought next to nothing.

Both then had two more rounds, of 95 to 105 minutes, when Twemoji, Sensa Emoji and
drawings in black and white were added and more of the pictures were small and blurred.
After the first each was blended with what it was before (--share 0.7). After the
second the smaller one was blended at 0.9 and the larger one at 0.5, which did best on
practice pictures of Apple's, Samsung's and Toss Face's emojis.

One last round, of 80 and 90 minutes at `--rate 1e-4`, taught them signs, letters, digits and
labels on buttons as "not an emoji". The smaller one was kept as it came out. The larger
one got worse at blurred emojis of Apple's, so it was moved back (--share 0.4).

The recogniser reads whole lines and has few numbers to spare for 1,306 coloured
pictures. This network sees one emoji at a time, in colour, and may also answer
"not an emoji", which is what keeps icons quiet.

It starts from OpenCLIP's ConvNeXt, which learned from two billion web pictures
with their captions. Everyone draws a "tiger" emoji differently, and a network
that already knows tigers copes far better with a style it was never taught.
We never show it OpenMoji, Toss Face or the drawings of Apple, Samsung and
Meta, so they can test it; but nobody can say which emojis were among those
web pictures.
"""
import argparse
import base64
import html
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.charset import LATIN
from training.fonts import face_css, package
from training.fonts import load as load_fonts
from training.lines import LETTERED, icon_sets, snapshot
from training.words import Text, dictionary

from ..reader import EMOJIS, MODEL
from . import styles

EMOJI = list(EMOJIS)
DONOR = "convnext_base.clip_laion2b_augreg"
LARGE = "convnext_large_mlp.clip_laion2b_augreg"      # knows more, and with the first one more than either alone

ICONS = ("ri", "solar", "carbon", "heroicons", "iconoir", "mingcute", "ion", "fluent", "hugeicons", "game-icons", "streamline", "fa7-solid", "tdesign")
ART = 96           # drawings are kept at this size, and views are put together at it
VIEW = 64          # and handed over at this one: what a page holds is smaller still
WORD = 288         # words at this width

# An emoji may be mirrored unless its name says that a side, a letter or a number matters.
SIDED = """left right clock thirty moon arrow button sign pointing speech quarter crescent musical note symbol mark input aries taurus
gemini cancer leo virgo libra scorpi sagittarius capricorn aquarius pisces ophiuchus keycap number calendar hundred abc om wheel yin
play rewind forward reverse squared japanese link letter currency dollar euro pound yen atm wc chart question new free soon top end
back on- bubble trade copyright register fleur peace fist menorah star-and cross hammer-and-sickle pencil magnifying""".split()


def outlined(tile, r):
    """A coloured drawing (RGBA, 0 to 1) as a pen would draw it: a line where the colour changes, and the darkest parts filled. How
    much ink is where, 0 to 1. `r`: NumPy's random numbers."""
    colour, a = tile[..., :3], tile[..., 3:]
    n = int(r.choice([2, 3, 3, 4, 5]))
    x = cv2.GaussianBlur(np.concatenate([colour * a, a], 2), (0, 0), 0.7)
    edge = (cv2.dilate(x, np.ones((n, n), np.uint8)) - cv2.erode(x, np.ones((n, n), np.uint8))).max(2)
    ink = np.clip((edge - r.uniform(0.08, 0.25)) / 0.12, 0, 1)
    if r.random() < 0.75:
        ink = np.maximum(ink, (colour @ np.float32([0.3, 0.59, 0.11]) < r.uniform(0.15, 0.4)) * a[..., 0])
    return ink.astype(np.float32)


TYPED = ("- - – – — + + × ÷ = ? ! ?! !! * / | ~ # @ & % ° © ® ™ ✓ ✗ ★ ☆ → ← ↑ ↓ ▶ ◀ ▲ ▼ ◆ ◇ ♪ … ( ) [ ] ^ _ < > : ; , ' \" { } $ € £ ¥ § ¶ † ∞ ≈ ≠ ≤ ≥ √ "
         "0 1 2 3 4 5 6 7 8 9 A B C D E F G H I J K L M N O P Q R S T U V W X Y Z a b d e g i k l o p q r t v x z").split()
# Dots, circles and squares are left out: cut out alone and in colour, they are 🔴 and its like.
LABELS = ("OK NEW FREE COOL UP NG ID SOS VS ABC abc abcd ABCD 123 1234 WC ATM TOP END BACK ON SOON P A B AB O CL M i 10 18 100 AI PRO HOT SALE HD 4K 5G 24 7 "
          "1 2 3 4 5 6 8 9 0 12 17 31 99 99+ 24/7 GO NO YES OFF IN OUT EN FR DE ES IT X XL S L JS TS C R T K N V W F G ? ! + - × % $ € # & @").split()


def signs(page, faces, folder, rng, many=1400):
    """Typed signs, letters and digits, each as large as its square: how much ink is where. The namer sees them so when they are taken for an emoji."""
    out = []
    while len(out) < many:
        some = rng.sample(faces, 3)
        cells = [f'<span style="font:{rng.choice(f["weights"])} 60px \'{f["family"]}\',sans-serif">{html.escape(rng.choice(TYPED))}</span>' for f in some for _ in range(48)]
        for tile in sheet(page, cells, ART, ART, face_css(folder, some))[..., 3]:
            ys, xs = np.nonzero(tile > 40)
            if len(ys):
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                n, x, y = max(x1 - x0, y1 - y0, 6), (x0 + x1) // 2, (y0 + y1) // 2
                part = cv2.copyMakeBorder(tile, n, n, n, n, cv2.BORDER_CONSTANT, value=0)[y + n - n // 2:y + 2 * n - n // 2, x + n - n // 2:x + 2 * n - n // 2]
                out.append(cv2.resize(part, (ART, ART), interpolation=cv2.INTER_CUBIC))
    return np.stack(out[:many])


def button(rng, size, face):
    """A letter, a number or a short word on a coloured button or circle, as HTML: text, though some emojis look so."""
    text = rng.choice(LABELS) if rng.random() < 0.7 else str(rng.randint(0, 120))
    fill = f"hsl({rng.randint(0, 359)},{rng.randint(35, 95)}%,{rng.randint(25, 60)}%)"
    paint = f"background:{fill};color:{rng.choice(['#fff', '#fff', '#fff', '#111'])}" if rng.random() < 0.75 else f"border:{max(1, size // 14)}px solid {fill};color:{fill}"
    round_ = len(text) < 3 and rng.random() < 0.6
    shape = (f"width:{size}px;height:{size}px;line-height:{size}px;border-radius:50%;font-size:{size * rng.uniform(0.45, 0.65):.1f}px" if round_ else
             f"height:{size}px;line-height:{size}px;padding:0 {size * rng.uniform(0.15, 0.5):.1f}px;border-radius:{size * rng.choice([0, 0.15, 0.25, 0.5]):.1f}px;"
             f"font-size:{size * rng.uniform(0.45, 0.8):.1f}px")
    return (f'<span style="display:inline-block;box-sizing:content-box;text-align:center;font-family:\'{face["family"]}\',sans-serif;font-weight:{rng.choice([400, 700, 700])};'
            f'white-space:nowrap;{shape};{paint}">{html.escape(text)}</span>')


def sheet(page, items, w, h, css=""):
    """Each HTML snippet drawn in its own (h, w) RGBA tile, on nothing."""
    out, across = [], 1536 // w
    for i in range(0, len(items), across * 12):
        part = items[i:i + across * 12]
        cells = "".join(f'<div style="width:{w}px;height:{h}px;overflow:hidden;display:flex;align-items:center;justify-content:center">{x}</div>' for x in part)
        page.set_content(f'<style>{css}body{{margin:0;background:none}}</style><div style="display:grid;grid-template-columns:repeat({across},{w}px)">{cells}</div>')
        page.evaluate("Promise.all([document.fonts.ready, ...[...document.images].map(i => i.decode().catch(() => 0))]).then(() => true)")
        img = cv2.imdecode(np.frombuffer(page.screenshot(omit_background=True, clip=dict(x=0, y=0, width=1536, height=12 * h)), np.uint8), -1)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        out += [img[k // across * h:(k // across + 1) * h, k % across * w:(k % across + 1) * w].copy() for k in range(len(part))]
    return np.stack(out)


def more_icons(rng, most=1000):
    """The namer needs more icons to know them by than the recogniser: up to 1,000 from each of these sets."""
    out = []
    for name in ICONS:
        d = json.loads(package(f"@iconify-json/{name}")[0]["icons.json"])
        keep = [k for k, v in sorted(d["icons"].items()) if not LETTERED.search(k.replace("-24-", "-")) and not v.get("hidden")
                and (name != "fluent" or "-24-" in k)]                        # Fluent has each icon in many sizes
        for v in (d["icons"][k] for k in rng.sample(keep, min(most, len(keep)))):
            w, h = v.get("width", d.get("width", 16)), v.get("height", d.get("height", 16))
            out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{v["body"]}</svg>')
    return out


def draw(a):
    from playwright.sync_api import sync_playwright
    rng = random.Random(7)
    faces, words = load_fonts(a.fonts, "train"), Text(dictionary(), LATIN, 7, share=0)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page(viewport={"width": 1536, "height": 12 * ART})
        art, label = [], []
        for style, pictures in styles.load(styles.STYLES + styles.MORE).items():
            keep = [e for e in EMOJI if e in pictures]
            tiles = sheet(page, [f'<img src="{pictures[e]}" style="width:{ART}px;height:{ART}px;object-fit:contain">' for e in keep], ART, ART)
            seen = tiles[..., 3].reshape(len(tiles), -1).max(1) > 60
            print(style, int(seen.sum()), "of", len(EMOJI), flush=True)
            art.append(tiles[seen])
            label += [EMOJI.index(e) + 1 for e, ok in zip(keep, seen) if ok]
        mono, ink_of = [], []
        for pictures in styles.load(styles.MONO).values():
            keep = [e for e in EMOJI if e in pictures]
            mono.append(sheet(page, [f'<img src="{pictures[e]}" style="width:{ART}px;height:{ART}px;object-fit:contain">' for e in keep], ART, ART)[..., 3])
            ink_of += [EMOJI.index(e) + 1 for e in keep]
        size = f"svg{{width:{ART - 12}px;height:{ART - 12}px}}"
        icons = sheet(page, icon_sets() + more_icons(rng), ART, ART, size)[..., 3]
        text = []
        for _ in range(60):
            some = rng.sample(faces, 3)
            rows = [f'<span style="font:{rng.choice(f["weights"])} {rng.randint(57, 75)}px \'{f["family"]}\';white-space:nowrap">'
                    f'{words.line().replace("&", "+").replace("<", "")[:12]}</span>' for f in some for _ in range(12)]
            text.append(sheet(page, rows, WORD, ART, face_css(a.fonts, some))[..., 3])
        plain = signs(page, faces, a.fonts, rng)
        labels = []
        for _ in range(12):
            some = rng.sample(faces, 3)
            labels.append(sheet(page, [button(rng, rng.randint(34, 88), rng.choice(some)) for _ in range(96)], ART, ART, face_css(a.fonts, some)))
        browser.close()
    photos = [cv2.imdecode(np.frombuffer(base64.b64decode(snapshot(rng).split(",")[1]), np.uint8), 1)[:, :, ::-1] for _ in range(60)]
    a.data.parent.mkdir(parents=True, exist_ok=True)
    a.data.write_bytes(pickle.dumps(dict(art=np.concatenate(art), label=np.array(label), icons=icons,
                                         mono=np.concatenate(mono), mono_label=np.array(ink_of),
                                         text=np.concatenate(text), signs=plain, labels=np.concatenate(labels), photos=np.stack(photos))))


def mirrors():
    names = json.loads(package("@iconify-json/noto")[0]["chars.json"])
    names = [names.get(f"{ord(e):x}", "") for e in EMOJI]
    return [False] + [bool(n) and not any(part in n for part in SIDED) for n in names]


class Views(torch.utils.data.IterableDataset):
    """Batches of (picture, label): one emoji, icon, word or nothing in the middle, often with neighbours.

    Each picture is worn at the size it would have on a page, which is what the reader cuts out."""

    def __init__(self, data, batch, seed=0):
        self.path, self.batch, self.seed = data, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        r = np.random.default_rng([self.seed, info.id if info else 0])
        self.d, self.mirror = pickle.loads(Path(self.path).read_bytes()), mirrors()
        self.of = {}
        for i, k in enumerate(self.d["label"]):
            self.of.setdefault(int(k), []).append(i)
        self.have = sorted(self.of)
        self.inked = {}
        for i, k in enumerate(self.d["mono_label"]):
            self.inked.setdefault(int(k), []).append(i)
        while True:
            views = [self.one(r) for _ in range(self.batch)]
            yield torch.from_numpy(np.stack([v for v, _ in views]).transpose(0, 3, 1, 2).copy()), torch.tensor([k for _, k in views])

    def back(self, r):
        """A background: a piece of a photo, light, dark or any colour, sometimes shaded."""
        kind = r.random()
        if kind < 0.25:
            p = self.d["photos"][r.integers(len(self.d["photos"]))]
            y, x = r.integers(p.shape[0] - ART), r.integers(p.shape[1] - ART)
            view = p[y:y + ART, x:x + ART].astype(np.float32) / 255
            if r.random() < 0.5:
                k = r.uniform(0.05, 0.55)
                view = view * (1 - k) + (r.random() < 0.3) * k
            return view
        if kind < 0.5:
            colour = np.full(3, r.uniform(0.92, 1))
        elif kind < 0.7:
            colour = r.uniform(0.04, 0.2) + r.uniform(0, 0.06, 3)
        else:
            colour = r.random(3)
        view = np.empty((ART, ART, 3), np.float32)
        view[:] = colour
        if r.random() < 0.15:
            view = np.clip(view + np.linspace(-0.12, 0.12, ART, dtype=np.float32)[:, None, None] * r.choice([-1, 1]), 0, 1)
        return view

    def tile(self, r, what, ink):
        """An emoji's number, -1 for an icon, -2 for a word, -3 for a sign or -4 for a label, as a square of RGBA with the colours already multiplied by A."""
        if what > 0 and r.random() < 0.18:              # in black and white, or whatever colour the text has
            if what in self.inked and r.random() < 0.5:
                mask = self.d["mono"][r.choice(self.inked[what])].astype(np.float32) / 255
            else:
                mask = outlined(self.d["art"][r.choice(self.of[what])].astype(np.float32) / 255, r)
            if self.mirror[what] and r.random() < 0.35:
                mask = mask[:, ::-1]
            return np.concatenate([mask[..., None] * ink, mask[..., None]], 2).astype(np.float32)
        if what > 0:
            t = self.d["art"][r.choice(self.of[what])].astype(np.float32) / 255
            colour, a = t[..., :3], t[..., 3:]
            if self.mirror[what] and r.random() < 0.35:
                colour, a = colour[:, ::-1], a[:, ::-1]
            if r.random() < 0.6:
                grey, much = colour @ np.float32([0.3, 0.59, 0.11]), r.uniform(0.6, 1.4)
                colour = grey[..., None] * (1 - much) + colour * much
                colour = (colour - 0.5) * r.uniform(0.8, 1.25) + 0.5 + r.normal(0, 0.05) + r.normal(0, 0.035, 3)
                colour = np.clip(colour, 0, 1)
                if r.random() < 0.5:
                    colour = colour ** r.uniform(0.75, 1.3)
            if r.random() < 0.12:                       # a line around it
                n = 2 * int(r.integers(2, 5)) + 1
                wider = cv2.dilate(a, np.ones((n, n), np.uint8))[..., None]
                line = float(r.random() < 1 / 3)
                colour, a = (colour * a + line * (wider - a).clip(0)) / np.maximum(wider, 1e-4), wider
            if r.random() < 0.1:
                a = a * r.uniform(0.55, 1)
            return np.concatenate([colour * a, a], 2).astype(np.float32)
        if what == -4:
            t = self.d["labels"][r.integers(len(self.d["labels"]))].astype(np.float32) / 255
            return np.concatenate([t[..., :3] * t[..., 3:], t[..., 3:]], 2)
        if what == -3:
            mask = self.d["signs"][r.integers(len(self.d["signs"]))]
            if r.random() < 0.85:                       # a coloured ! is more often an emoji
                ink = np.full(3, ink.mean())
        elif what == -1:
            mask = self.d["icons"][r.integers(len(self.d["icons"]))]
        else:
            x = r.integers(WORD - ART)
            mask = self.d["text"][r.integers(len(self.d["text"]))][:, x:x + ART]
        mask = mask.astype(np.float32)[..., None] / 255
        return np.concatenate([mask * ink, mask], 2).astype(np.float32)

    def lay(self, view, tile, x, y, w, h, turn=0.0, corners=0.0):
        """`tile` on `view`, its middle at (x, y)."""
        shrink = tile.shape[0] / max(w, 1)
        if shrink > 1.5:
            tile = cv2.resize(tile, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
        n, c, s = tile.shape[0], np.cos(turn), np.sin(turn)
        to = (np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 + corners) @ np.float32([[c, s], [-s, c]]) + [x, y]
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), to.astype(np.float32))
        p = cv2.warpPerspective(tile, m, (ART, ART), flags=cv2.INTER_LINEAR)
        return view * (1 - p[..., 3:]) + p[..., :3]

    def one(self, r):
        view, kind = self.back(r), r.random()
        light = view.mean()
        what = int(r.choice(self.have)) if kind < 0.68 else -1 if kind < 0.79 else -2 if kind < 0.86 else -3 if kind < 0.915 else -4 if kind < 0.97 else -5
        ink = np.full(3, r.random()) if r.random() < 0.5 else r.random(3)
        if abs(ink.mean() - light) < 0.3:
            ink = np.full(3, (light + 0.5) % 1)
        size, x, y = r.uniform(0.55, 1.05) * ART, (0.5 + r.uniform(-0.1, 0.1)) * ART, (0.5 + r.uniform(-0.09, 0.09)) * ART
        for side in (-1, 1):
            if r.random() < 0.45:
                other = int(r.choice(self.have)) if r.random() < 0.5 else -2
                view = self.lay(view, self.tile(r, other, ink), x + side * size * r.uniform(1, 1.35), y, size, size)
        if what > -5:
            wide = size * r.uniform(0.88, 1.12)
            corners = r.normal(0, 0.03 * wide, (4, 2)) if r.random() < 0.5 else 0
            view = self.lay(view, self.tile(r, what, ink), x, y, wide, size, r.normal(0, 0.09), corners)
        n = int(round(np.exp(r.uniform(np.log(14), np.log(48)))))          # its height on the page
        view = cv2.resize(np.clip(view, 0, 1), (n, n), interpolation=cv2.INTER_AREA)
        if r.random() < 0.55:
            less = max(8, int(n * r.uniform(0.5, 0.85)))
            view = cv2.resize(cv2.resize(view, (less, less), interpolation=cv2.INTER_AREA), (n, n),
                              interpolation=cv2.INTER_LINEAR if r.random() < 0.5 else cv2.INTER_CUBIC)
        if r.random() < 0.2:
            view = view + r.normal(0, r.uniform(0, 0.03), view.shape)
        view = (np.clip(view, 0, 1) * 255).astype(np.uint8)
        if r.random() < 0.5:
            view = cv2.imdecode(cv2.imencode(".jpg", view[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(35, 95))])[1], 1)[..., ::-1]
        if n < 40 and r.random() < 0.5:                                    # the reader also looks at twice the size
            view = cv2.resize(view, (2 * n, 2 * n), interpolation=cv2.INTER_CUBIC)
        return cv2.resize(view, (VIEW, VIEW), interpolation=cv2.INTER_AREA if len(view) > VIEW else cv2.INTER_CUBIC), max(what, 0)


class Namer(nn.Module):
    """RGB in [0, 1] in, a score for "not an emoji" and each emoji out."""

    def __init__(self, side=VIEW, donor=False, name=DONOR):
        super().__init__()
        import timm
        self.side = side
        self.net = timm.create_model(name, pretrained=donor, num_classes=len(EMOJI) + 1, drop_path_rate=0.1)
        self.register_buffer("mean", torch.tensor(self.net.pretrained_cfg["mean"]).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor(self.net.pretrained_cfg["std"]).view(1, 3, 1, 1), False)

    def forward(self, x):
        if x.shape[-1] != self.side:
            x = F.interpolate(x, size=(self.side, self.side), mode="bilinear", align_corners=False, antialias=x.shape[-1] > self.side)
        return self.net((x - self.mean) / self.std)


def loader(a):
    return torch.utils.data.DataLoader(Views(a.data, a.batch, a.seed), batch_size=None, num_workers=1, prefetch_factor=8)


def head(a, views=20000):
    """The donor's weights as they are, with a last layer for our emojis. Without it, training from its small numbers stalls."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    model = Namer(a.side, True, a.donor).eval()
    last, seen, label = model.net.get_classifier(), [], []
    hook = last.register_forward_pre_hook(lambda _, x: seen.append(x[0].float().detach()))
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        for x, y in loader(a):
            model(x.float() / 255)
            label.append(y)
            if len(label) * a.batch >= views:
                break
    hook.remove()
    x, y = torch.cat(seen), torch.cat(label)
    mean, std = x.mean(0), x.std(0) + 1e-5
    x, layer = (x - mean) / std, nn.Linear(x.shape[1], len(EMOJI) + 1)
    opt = torch.optim.AdamW(layer.parameters(), lr=2e-3, weight_decay=0.1)
    steps = 60 * len(x) // 512
    for step in range(steps):
        opt.param_groups[0]["lr"] = 2e-3 * (1 - step / steps)
        part = torch.randint(len(x), (512,))
        loss = F.cross_entropy(layer(F.dropout(x[part], 0.3)), y[part], label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        last.weight.copy_(layer.weight / std)
        last.bias.copy_(layer.bias - (layer.weight / std) @ mean)
    print(f"last layer fitted on {len(x)} views, loss {loss.item():.2f}", flush=True)
    torch.save(model.state_dict(), a.model)


def check(model, dev):
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        right = {}
        for name, (x, y) in dev.items():
            p = torch.cat([model(part.float() / 255) for part in x.split(256)]).argmax(1)
            right[name] = round(float((p == y).float().mean()), 3)
    model.train()
    return right


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dev = {}
    if a.dev:
        dev |= {k: (torch.from_numpy(x), torch.from_numpy(y)) for k, (x, y) in pickle.loads(a.dev.read_bytes()).items()}
    model = Namer(a.side, name=a.donor)
    if a.start:
        model.load_state_dict(torch.load(a.start, weights_only=True))
    model = model.to(memory_format=torch.channels_last)
    print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f}M numbers to learn", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.rate, weight_decay=0.05)
    slow = {k: v.clone().float() for k, v in model.state_dict().items()}         # a running average is steadier
    start, told, total, seen = time.time(), 0.0, 0.0, 0
    steady = Namer(a.side, name=a.donor)
    for step, (x, y) in enumerate(loader(a)):
        done = (time.time() - start) / (a.minutes * 60)
        if done >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 100) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        with torch.autocast("cpu", torch.bfloat16):
            out = model((x.float() / 255).to(memory_format=torch.channels_last))
        loss = F.cross_entropy(out.float(), y, label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        keep = min(0.998, step / (step + 10))
        for k, v in model.state_dict().items():
            slow[k].lerp_(v.float(), 1 - keep)
        total, seen = total + loss.item(), seen + 1
        if done >= told:
            told += 0.1
            steady.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in slow.items()})
            print(f"{done:4.0%} step {step} loss {total / seen:.3f}", check(steady, dev), flush=True)
            torch.save(steady.state_dict(), a.model)
            total = seen = 0
    steady.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in slow.items()})
    print("after", check(steady, dev), flush=True)
    torch.save(steady.state_dict(), a.model)


def blend(a):
    """Moves the trained model part of the way back to the one it started from. It then forgets less of what the donor
    knew, and does better on styles it was never shown (as in arxiv.org/abs/2109.01903)."""
    new, old = (torch.load(f, weights_only=True) for f in (a.model, a.start))
    torch.save({k: (a.share * new[k].float() + (1 - a.share) * old[k].float()).to(new[k].dtype) for k in new}, a.model)


def smaller(graph):
    """Keeps each big set of numbers as whole bytes with one scale per row or column, a quarter of the size.
    The last layer has a few far-off numbers and suffers from that, so it gets 16 bits.

    They are turned back into 32-bit fractions when the model is loaded, so it runs as before."""
    from onnx import TensorProto, helper, numpy_helper
    nodes = []
    for old in list(graph.initializer):
        x = numpy_helper.to_array(old)
        if x.dtype != np.float32 or x.ndim < 2 or x.size < 4096 or old.name.endswith("scales"):
            continue
        graph.initializer.remove(old)
        if len(EMOJI) + 1 in x.shape:
            graph.initializer.append(numpy_helper.from_array(x.astype(np.float16), old.name + "_half"))
            nodes.append(helper.make_node("Cast", [old.name + "_half"], [old.name], to=TensorProto.FLOAT))
            continue
        tries = []
        for axis in range(2 if x.ndim == 2 else 1):
            flat = np.moveaxis(x, axis, 0).reshape(x.shape[axis], -1)
            # Of a few limits for each row, the one that loses least: a single far-off number may be cut.
            best, scale = np.full(len(flat), np.inf), np.ones(len(flat), np.float32)
            for cut in np.linspace(0.5, 1, 11):
                s = np.maximum(np.abs(flat).max(1) * cut, 1e-8) / 127
                lost = ((np.clip(np.round(flat / s[:, None]), -127, 127) * s[:, None] - flat) ** 2).sum(1)
                scale[lost < best] = s[lost < best]
                best = np.minimum(best, lost)
            tries.append((best.sum(), axis, scale))
        _, axis, scale = min(tries, key=lambda t: t[0])
        whole = np.clip(np.round(x / scale.reshape([-1 if k == axis else 1 for k in range(x.ndim)])), -127, 127).astype(np.int8)
        graph.initializer.extend([numpy_helper.from_array(whole, old.name + "_bytes"), numpy_helper.from_array(scale, old.name + "_scale"),
                                  numpy_helper.from_array(np.zeros(len(scale), np.int8), old.name + "_zero")])
        nodes.append(helper.make_node("DequantizeLinear", [old.name + end for end in ("_bytes", "_scale", "_zero")], [old.name], axis=axis))
    rest = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + rest)


class Together(nn.Module):
    """The mean of what several namers say."""

    def __init__(self, namers):
        super().__init__()
        self.namers = nn.ModuleList(namers)

    def forward(self, x):
        return sum(n(x).softmax(-1) for n in self.namers) / len(self.namers)


def split(made, out, most=95e6):
    """Saves the model with its numbers in files beside it, since GitHub takes none over 100 MB."""
    import onnx
    from onnx.external_data_helper import set_external_data
    for old in out.parent.glob(f"{out.stem}-*.data"):
        old.unlink()
    part, size = 1, 0
    for t in made.graph.initializer:
        n = len(t.raw_data)
        if n < 1024:
            continue
        if size + n > most:
            part, size = part + 1, 0
        set_external_data(t, f"{out.stem}-{part}.data")
        size += n
    onnx.save(made, out)


def export(a):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    namers = []
    for file, donor in zip([a.model, *a.beside], [a.donor] + [LARGE] * len(a.beside)):
        namers.append(Namer(a.side, name=donor))
        namers[-1].load_state_dict(torch.load(file, weights_only=True))
    full = Together(namers).eval()
    torch.onnx.export(full, (torch.rand(2, 3, VIEW, VIEW),), str(a.out), input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    # The big layers keep 4 bits for each number, with a scale for every 64. That loses nothing we could measure.
    less = MatMulNBitsQuantizer(onnx.load(a.out), bits=4, block_size=64, is_symmetric=True, accuracy_level=4)
    less.process()
    made = less.model.model
    smaller(made.graph)
    drawn = set(pickle.loads(a.data.read_bytes())["label"].tolist())
    for key, value in (("emojis", EMOJI), ("known", [e for k, e in enumerate(EMOJI, 1) if k in drawn])):
        entry = made.metadata_props.add()
        entry.key, entry.value = key, json.dumps(value, ensure_ascii=False)
    split(made, a.out)
    x, y = next(iter(Views(a.data, 1024, 999)))
    x = x.float() / 255
    with torch.no_grad():
        ours = full(x).numpy()
    saved = ort.InferenceSession(str(a.out)).run(None, {"image": x.numpy()})[0]
    same = float((ours.argmax(1) == saved.argmax(1)).mean())
    size = sum(f.stat().st_size for f in [a.out, *a.out.parent.glob(f"{a.out.stem}-*.data")])
    print(f"saved {a.out}, {size / 1e6:.0f} MB; right {(ours.argmax(1) == y.numpy()).mean():.1%} before, "
          f"{(saved.argmax(1) == y.numpy()).mean():.1%} after; same answer {same:.1%}")
    if same < 0.98:
        raise SystemExit("the saved model does not match the trained one")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("do", choices=["draw", "head", "train", "blend", "export"])
    p.add_argument("--data", type=Path, default=Path("work/namer.pkl"))
    p.add_argument("--dev", type=Path, help="extra pictures to report on: {name: (bytes, labels)}")
    p.add_argument("--donor", default=DONOR, help="the network to start from, by its name in timm")
    p.add_argument("--beside", nargs="*", default=[], help=f"export: trained models that started from {LARGE}, to answer together with --model")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--model", default="work/namer.pt")
    p.add_argument("--start", help="a saved model to go on from")
    p.add_argument("--share", type=float, default=0.7, help="blend: how much of the trained model to keep, the rest from --start")
    p.add_argument("--out", type=Path, default=MODEL)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--side", type=int, default=VIEW, help="the network sees views at this size")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dict(draw=draw, head=head, train=train, blend=blend, export=export)[a.do](a)


if __name__ == "__main__":
    main()
