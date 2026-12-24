"""Trains the small network that names an emoji once the reader has found one.

    python -m training.namer draw                      # pictures of emojis, icons and words, about 3 minutes
    python -m training.namer train --minutes 60
    python -m training.namer export

The recogniser reads whole lines and has few numbers to spare for 1,306 coloured
pictures. This network sees one emoji at a time, in colour, and may also answer
"not an emoji", which is what keeps icons quiet. It starts from nothing: no
donor weights. Twemoji is never shown to it, so the benchmark can use it.
"""
import argparse
import base64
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

from textreader.namer import NAMER, SIDE

from . import emoji as emoji_art
from .charset import EMOJI as ALL
from .charset import LATIN
from .fonts import face_css
from .fonts import load as load_fonts
from .lines import icon_sets, snapshot
from .words import Text, dictionary

EMOJI = list(ALL)

ART = 64           # emojis and icons are kept at this size
WORD = 192         # words at this width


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


def draw(a):
    from playwright.sync_api import sync_playwright
    rng = random.Random(7)
    faces, words = load_fonts(a.fonts, "train"), Text(dictionary(), LATIN, 7, share=0)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page(viewport={"width": 1536, "height": 12 * ART})
        art, label = [], []
        for style, pictures in emoji_art.load(emoji_art.STYLES + ("noto",)).items():
            keep = [e for e in EMOJI if e in pictures]
            tiles = sheet(page, [f'<img src="{pictures[e]}" style="width:{ART}px;height:{ART}px;object-fit:contain">' for e in keep], ART, ART)
            seen = tiles[..., 3].reshape(len(tiles), -1).max(1) > 60
            print(style, int(seen.sum()), "of", len(EMOJI), flush=True)
            art.append(tiles[seen])
            label += [EMOJI.index(e) + 1 for e, ok in zip(keep, seen) if ok]
        size = f"svg{{width:{ART - 8}px;height:{ART - 8}px}}"
        icons = sheet(page, icon_sets(), ART, ART, size)[..., 3]
        text = []
        for _ in range(60):
            some = rng.sample(faces, 3)
            rows = [f'<span style="font:{rng.choice(f["weights"])} {rng.randint(38, 50)}px \'{f["family"]}\';white-space:nowrap">'
                    f'{words.line().replace("&", "+").replace("<", "")[:12]}</span>' for f in some for _ in range(12)]
            text.append(sheet(page, rows, WORD, ART, face_css(a.fonts, some))[..., 3])
        browser.close()
    photos = [cv2.imdecode(np.frombuffer(base64.b64decode(snapshot(rng).split(",")[1]), np.uint8), 1)[:, :, ::-1] for _ in range(60)]
    a.data.parent.mkdir(parents=True, exist_ok=True)
    a.data.write_bytes(pickle.dumps(dict(art=np.concatenate(art), label=np.array(label), icons=icons,
                                         text=np.concatenate(text), photos=np.stack(photos))))


class Views(torch.utils.data.IterableDataset):
    """Batches of (picture, label): one emoji, icon, word or nothing in the middle, often with neighbours."""

    def __init__(self, data, batch, seed=0):
        self.d, self.n, self.seed = data, batch, seed

    def ink(self, r, n, back):
        """Plain colours that stand out from the background."""
        c = r.random((n, 3)).astype(np.float32)
        grey = r.random(n) < 0.5
        c[grey] = c[grey][:, :1]
        far = np.abs(c.mean(1) - back) < 0.25
        c[far] = ((back[far] + 0.5) % 1)[:, None]
        return c

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        torch.manual_seed(int(r.integers(2 ** 31)))
        d, n = self.d, self.n
        of = [np.flatnonzero(d["label"] == k) for k in range(len(EMOJI) + 1)]
        have = np.array([k for k in range(1, len(of)) if len(of[k])])
        while True:
            # The backgrounds: plain, shaded or a piece of a photo.
            back = r.random((n, 3)).astype(np.float32)
            plain = r.random(n)
            back[plain < 0.35] = r.uniform(0.92, 1, (int((plain < 0.35).sum()), 1))
            back[plain > 0.75] = r.uniform(0.03, 0.2, (int((plain > 0.75).sum()), 1)) + r.uniform(0, 0.05, (int((plain > 0.75).sum()), 3))
            view = np.repeat(back[:, :, None, None], ART, 2).repeat(ART, 3)
            for i in np.flatnonzero(r.random(n) < 0.25):
                p = d["photos"][r.integers(len(d["photos"]))]
                y, x = r.integers(p.shape[0] - ART), r.integers(p.shape[1] - ART)
                view[i] = p[y:y + ART, x:x + ART].transpose(2, 0, 1) / 255
            light = view.mean((1, 2, 3))
            view = torch.from_numpy(view.copy())

            kind = r.random(n)                           # emoji, icon, word, nothing
            label = np.where(kind < 0.72, r.choice(have, n), 0)
            scale = r.uniform(0.62, 1.05, n)
            at = np.stack([r.uniform(-0.2, 0.2, n), r.uniform(-0.12, 0.12, n)], 1)

            def tiles(what, light=light):
                """RGBA pictures in [0, 1] for each entry of `what`: an emoji number, -1 icon, -2 word, -3 nothing."""
                out = np.zeros((n, 4, ART, ART), np.float32)
                colour = self.ink(r, n, light)
                for i, k in enumerate(what):
                    if k > 0:
                        out[i] = d["art"][r.choice(of[k])].transpose(2, 0, 1) / 255
                    elif k > -3:
                        if k == -1:
                            mask = d["icons"][r.integers(len(d["icons"]))]
                        else:
                            t = d["text"][r.integers(len(d["text"]))]
                            x = r.integers(WORD - ART)
                            mask = t[:, x:x + ART]
                        out[i, :3], out[i, 3] = colour[i][:, None, None], mask / 255
                return torch.from_numpy(out)

            def lay(view, rgba, scale, at, turn, stretch):
                c, s = np.cos(turn), np.sin(turn)
                m = np.stack([np.stack([c / scale, s / scale, -(at[:, 0] * c + at[:, 1] * s) * 2 / scale], 1),
                              np.stack([-s / scale / stretch, c / scale / stretch, (at[:, 0] * s - at[:, 1] * c) * 2 / scale / stretch], 1)], 1)
                rgba = torch.cat([rgba[:, :3] * rgba[:, 3:], rgba[:, 3:]], 1)
                g = F.affine_grid(torch.from_numpy(m.astype(np.float32)), (n, 4, ART, ART), align_corners=False)
                p = F.grid_sample(rgba, g, align_corners=False)
                return view * (1 - p[:, 3:]) + p[:, :3]

            zero, one = np.zeros(n), np.ones(n)
            for side in (-1, 1):
                what = np.where(r.random(n) < 0.45, np.where(r.random(n) < 0.5, r.choice(have, n), -2), -3)
                far = np.stack([at[:, 0] + side * scale * r.uniform(1.0, 1.35, n), at[:, 1]], 1)
                view = lay(view, tiles(what), scale, far, zero, one)
            what = np.where(kind < 0.72, label, np.where(kind < 0.90, -1, np.where(kind < 0.97, -2, -3)))
            pic = tiles(what)
            shift = torch.from_numpy(r.normal(0, 0.05, (n, 3, 1, 1)).astype(np.float32))
            gain = torch.from_numpy(r.uniform(0.75, 1.2, (n, 1, 1, 1)).astype(np.float32))
            pic[:, :3] = (pic[:, :3] * gain + shift).clamp(0, 1)
            pic[:, 3] *= torch.from_numpy(np.where(r.random(n) < 0.15, r.uniform(0.55, 1, n), 1).astype(np.float32))[:, None, None]
            view = lay(view, pic, scale, at, r.normal(0, 0.08, n), r.uniform(0.9, 1.1, n))

            # Wear: smaller sizes, blur, noise and JPEG.
            small = torch.empty(n, 3, SIDE, SIDE)
            for part in np.array_split(r.permutation(n), 8):
                size = int(r.integers(13, 49))
                v = F.interpolate(view[part], size=(size, size), mode="area")
                if r.random() < 0.35:
                    v = F.avg_pool2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), 3, 1)
                small[part] = F.interpolate(v, size=(SIDE, SIDE), mode="bicubic" if r.random() < 0.6 else "bilinear", align_corners=False)
            small = small + torch.randn(n, 3, 1, 1) * 0.02 + torch.randn_like(small) * torch.rand(n, 1, 1, 1) * 0.03
            small = (small.clamp(0, 1) * 255).byte().numpy()
            for i in np.flatnonzero(r.random(n) < 0.25):
                ok, jpg = cv2.imencode(".jpg", small[i].transpose(1, 2, 0), [1, int(r.integers(35, 95))])
                small[i] = cv2.imdecode(jpg, 1).transpose(2, 0, 1)
            yield torch.from_numpy(small), torch.from_numpy(label.astype(np.int64))


class Block(nn.Module):
    def __init__(self, a, b, step):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                                  nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and step == 1 else nn.Sequential(
            nn.AvgPool2d(step) if step > 1 else nn.Identity(), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Namer(nn.Module):
    """RGB bytes scaled to [0, 1] in, a score for "not an emoji" and each emoji out."""

    def __init__(self, classes=len(EMOJI) + 1, w=32):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(True),
                                  Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1),
                                  Block(4 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(8 * w * 25, 256, bias=False), nn.BatchNorm1d(256),
                                  nn.ReLU(True), nn.Linear(256, classes))

    def forward(self, x):
        return self.head(self.body(x * 2 - 1))


def check(model, dev):
    model.eval()
    with torch.no_grad():
        right = {}
        for name, (x, y) in dev.items():
            p = torch.cat([model(part.float() / 255) for part in x.split(256)]).argmax(1)
            right[name] = round(float((p == y).float().mean()), 3)
    model.train()
    return right


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    data = pickle.loads(a.data.read_bytes())
    dev = {"drawn": next(iter(Views(data, 1024, 999)))}
    if a.dev:
        dev |= {k: (torch.from_numpy(x), torch.from_numpy(y)) for k, (x, y) in pickle.loads(a.dev.read_bytes()).items()}
    model = Namer()
    if a.start:
        model.load_state_dict(torch.load(a.start, weights_only=True))
    model = model.to(memory_format=torch.channels_last)
    print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f}M numbers to learn, {len(data['label'])} emoji drawings", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.rate, weight_decay=0.05)
    slow = {k: v.clone().float() for k, v in model.state_dict().items()}         # a running average is steadier
    loader = torch.utils.data.DataLoader(Views(data, a.batch, a.seed), batch_size=None, num_workers=2, prefetch_factor=4)
    start, told, total, seen = time.time(), 0.0, 0.0, 0
    steady = Namer()
    for step, (x, y) in enumerate(loader):
        done = (time.time() - start) / (a.minutes * 60)
        if done >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        with torch.autocast("cpu", torch.bfloat16):
            out = model((x.float() / 255).to(memory_format=torch.channels_last))
        loss = F.cross_entropy(out.float(), y, label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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


def export(a):
    import onnx
    import onnxruntime as ort
    model = Namer()
    model.load_state_dict(torch.load(a.model, weights_only=True))
    full = nn.Sequential(model, nn.Softmax(-1)).eval()
    torch.onnx.export(full, (torch.rand(2, 3, SIDE, SIDE),), str(a.out), input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    graph = onnx.load(a.out)
    drawn = set(pickle.loads(a.data.read_bytes())["label"].tolist())
    for key, value in (("emojis", EMOJI), ("known", [e for k, e in enumerate(EMOJI, 1) if k in drawn])):
        entry = graph.metadata_props.add()
        entry.key, entry.value = key, json.dumps(value, ensure_ascii=False)
    onnx.save(graph, a.out)
    x = torch.rand(5, 3, SIDE, SIDE)
    with torch.no_grad():
        gap = float(np.abs(full(x).numpy() - ort.InferenceSession(str(a.out)).run(None, {"image": x.numpy()})[0]).max())
    print(f"saved {a.out}; largest difference from the trained model {gap:.1e}")
    if gap > 1e-3:
        raise SystemExit("the saved model does not match the trained one")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("do", choices=["draw", "train", "export"])
    p.add_argument("--data", type=Path, default=Path("work/namer.pkl"))
    p.add_argument("--dev", type=Path, help="extra pictures to report on: {name: (bytes, labels)}")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--model", default="work/namer.pt")
    p.add_argument("--start", help="a saved model to go on from")
    p.add_argument("--out", type=Path, default=NAMER)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dict(draw=draw, train=train, export=export)[a.do](a)


if __name__ == "__main__":
    main()
