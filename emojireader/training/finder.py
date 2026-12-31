"""Teaches a small network to mark every emoji on a page.

    python -m emojireader.training.finder draw --pages 320 --calm 0 --seed 1       # crowded pages, with the place of each emoji
    python -m emojireader.training.finder draw --pages 540 --calm 1 --seed 2       # pages with much room on them
    python -m emojireader.training.finder draw --group dev --pages 12 --seed 900 --out work/emoji-pages-dev
    python -m emojireader.training.finder train --minutes 60                       # three times; from the second on with --start
    python -m emojireader.training.empty                                           # photos and receipts without emojis
    cp work/emoji-finder.pt work/before.pt
    python -m emojireader.training.finder train --start work/before.pt --empty work/no-emojis --minutes 70 --rate 4e-4
    python -m emojireader.training.finder draw --pages 300 --calm 0.7 --seed 3 --ink      # the same with emojis in black and white, for one more round of train
    python -m emojireader.training.finder draw --pages 300 --calm 1 --seed 4 --alike 0.6      # the same with signs, letters and labels, for the last one, also train
    python -m emojireader.training.finder draw --pages 400 --apps 1 --seed 5       # app windows and large emojis
    python -m emojireader.training.finder export

For each point of a grid of 4 by 4 pixels it says whether the middle of an
emoji is there, how large the emoji is, and where in the grid cell its middle
lies (as in arxiv.org/abs/1904.07850). It starts from a ResNet-18 that knows
everyday pictures, without its last and coarsest part.
"""
import argparse
import html
import math
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.charset import LATIN
from training.fonts import face_css, load
from training.lines import colours, css, icon_sets, page, samples, snapshot
from training.words import Text, dictionary

from ..reader import EMOJIS, FINDER, STEP
from . import others, styles, windows

DONOR = "resnet18.a1_in1k"
SIZE = 384
PLACES = """known => {
  const out = [], cut = (b, e) => {
    for (let q = e.closest('div'); q; q = q.parentElement.closest('div')) {          // whole, also in the window around it
      const p = q.getBoundingClientRect();
      if (b.left < p.left - 1 || b.right > p.right + 1 || b.top < p.top - 1 || b.bottom > p.bottom + 1) return;
    }
    if (b.width > 3) out.push([b.left, b.top, b.right, b.bottom]);
  };
  for (const i of document.images) if (!i.dataset.no) cut(i.getBoundingClientRect(), i);
  const all = new Set(known), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) {
    if (n.parentElement.tagName == 'STYLE') continue;
    let at = 0;
    for (const c of n.textContent) {
      if (all.has(c)) { const r = document.createRange(); r.setStart(n, at); r.setEnd(n, at + c.length); cut(r.getBoundingClientRect(), n.parentElement); }
      at += c.length;
    }
  }
  return out;
}"""


INK = """() => {                                          // drawings in black and white take the colour of the text
  for (const i of document.images) if (i.src.endsWith('#ink')) {
    const h = i.offsetHeight, w = i.offsetWidth;
    i.style.width = w + 'px'; i.style.height = h + 'px';
    i.style.webkitMask = `url("${i.src}") center/contain no-repeat`;
    i.style.background = 'currentColor';
    i.src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>';
  }
  return Promise.all([...document.images].map(i => i.decode())).then(() => new Promise(done => setTimeout(done, 100)));
}"""


def in_ink(rng, of=("fluent-emoji-flat", "noto", "fxemoji", "emojitwo")):
    """Emojis in black and white: two makers' own, and others' coloured ones as a pen would draw them."""
    from playwright.sync_api import sync_playwright

    from .train import ART, outlined, sheet
    out, r = {k: {e: url + "#ink" for e, url in v.items()} for k, v in styles.load(styles.MONO).items()}, np.random.default_rng(rng.randrange(1 << 30))
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        view = browser.new_page(viewport={"width": 1536, "height": 12 * ART})
        for k, v in styles.load(of).items():
            tiles = sheet(view, [f'<img src="{u}" style="width:{ART}px;height:{ART}px;object-fit:contain">' for u in v.values()], ART, ART)
            out[k + "-ink"] = {}
            for e, tile in zip(v, tiles):
                mask = np.zeros((ART, ART, 4), np.uint8)
                mask[..., 3] = outlined(tile.astype(np.float32) / 255, r) * 255
                out[k + "-ink"][e] = styles.data_url(cv2.imencode(".png", mask)[1].tobytes(), "png") + "#ink"
        browser.close()
    return out


def calm_page(rng, text, fonts, icons, art, files, plain, w=1920, h=1000, alike=0.0):
    """A page with much room on it: few lines on one background, some of them only an emoji, an icon or both. `alike`: the share of
    lines with signs, single letters and digits, and labels on coloured buttons, which are no emojis either."""
    from .train import TYPED, button
    bg, ink = colours(rng)
    paint = css(bg)
    if rng.random() < 0.2:
        ink, veil = ([245] * 3, "rgba(0,0,0,.4)") if rng.random() < 0.6 else ([20] * 3, "rgba(255,255,255,.45)")
        paint = f"linear-gradient({veil},{veil}),url({snapshot(rng, files, 960, 500)}) center/cover"
    elif rng.random() < 0.5:                              # the plain light and dark of most sites
        light = rng.random() < 0.5
        paint, ink = css([rng.randint(238, 255) for _ in range(3)] if light else [rng.randint(8, 40) for _ in range(3)]), [25] * 3 if light else [235] * 3
    photos = [snapshot(rng, files, 96, 96) for _ in range(4)]
    out, y, col, cols = [], 10, 0, rng.choice([1, 2, 3, 4])
    apart, face = rng.uniform(4, 60), rng.choice(fonts)
    while col < cols:
        size = rng.choice([12, 13, 14, 15, 16, 16, 18, 20, 24, 28, 34, 48])
        style = art[rng.choice(list(art))]
        some = rng.choices(list(style), k=rng.choice([1, 1, 1, 2, 3]))
        look = (f"filter:saturate({rng.uniform(0.7, 1.5):.2f}) brightness({rng.uniform(0.8, 1.2):.2f}) contrast({rng.uniform(0.8, 1.3):.2f});"
                if rng.random() < 0.5 else "")
        between = rng.choice(["", " "])
        emoji = between.join(f'<img src="{style[e]}" style="height:{rng.uniform(1, 1.3):.2f}em;vertical-align:-0.2em;margin:0 .04em;{look}">' for e in some)
        line = html.escape("".join(c for c in text.line()[:40] if c not in EMOJIS))
        icon = f'<span style="display:inline-block;width:1.2em;height:1.2em;vertical-align:-0.2em">{rng.choice(icons)}</span>'
        other = rng.choice([f'<img data-no="1" src="{rng.choice(plain)}" style="height:1.2em;vertical-align:-0.2em">',
                            others.widget(rng, size * rng.uniform(0.8, 1.4)), others.picture(rng.choice(photos), size * rng.uniform(1.2, 2.2), rng)])
        body = rng.choice([emoji, f"{emoji} {line}", f"{line} {emoji}", line, icon, f"{icon} {line}", f"{icon} {line} {emoji}",
                           other, f"{other} {line}", f"{other} {line}", f"{line} {other}", f"{other} {line} {emoji}"])
        if rng.random() < alike:
            sign, short = html.escape(rng.choice(TYPED)), "".join(line)[:14]
            tag = button(rng, round(size * rng.uniform(1, 2)), face)
            body = rng.choice([sign, sign, f"{sign} {short}", f"{short} {sign}", f"{sign} {emoji}", f"{emoji} {sign}", f"{rng.randint(0, 99)} {sign} {rng.randint(0, 99)}",
                               tag, tag, f"{tag} {short}", f"{tag} {emoji}", f"{emoji} {tag}"])
        x = 20 + col * (w - 20) // cols
        out.append(f'<div style="position:absolute;left:{x}px;top:{y:.0f}px;font:{rng.choice(face["weights"])} {size}px \'{face["family"]}\',sans-serif;'
                   f'white-space:nowrap;line-height:1.5;color:{css(ink)}">{body}</div>')
        y += size * 1.5 + rng.uniform(0.5, 1.5) * apart
        if y > h - 80:
            y, col = 10, col + 1
    return f'<style>body{{background:{paint}!important;height:{h}px}}</style>' + "".join(out), h


def draw_some(job):
    seed, pages, group, folder, icons, art, files, plain, calm, alike, apps = job
    from playwright.sync_api import sync_playwright
    rng, fonts, out = random.Random(seed), load(folder, group), []
    text = Text(dictionary(held=group != "train"), LATIN, seed, EMOJIS, 0.45)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        view = browser.new_page(viewport={"width": 1920, "height": 1000})
        for _ in range(pages):
            some = rng.sample(fonts, min(8, len(fonts)))
            if rng.random() < apps:
                photos = [snapshot(rng, files, 160, 160) for _ in range(6)]
                draw_page = windows.desk if rng.random() < 0.6 else windows.large
                body, height = draw_page(rng, text, some, icons, art, [snapshot(rng, files, 960, 500)], plain, photos, set(EMOJIS))
            elif rng.random() < calm:
                body, height = calm_page(rng, text, some, icons, art, files, plain, alike=alike)
            else:
                body, _, height = page(rng, text, some, icons, art, 0.16, files)
            view.set_viewport_size({"width": 1920, "height": height + 10})
            view.set_content(f"<style>{face_css(folder, some)}body{{margin:0;background:#fff}}svg{{width:100%;height:100%}}</style>{body}")
            view.evaluate("Promise.all([document.fonts.ready, ...[...document.images].map(i => i.decode())]).then(() => true)")
            view.evaluate(INK)
            out.append((view.screenshot(), view.evaluate(PLACES, EMOJIS)))
        browser.close()
    return out


def draw(a):
    icons, art, files = icon_sets(), styles.load((*styles.STYLES, *styles.MORE, "fluent-3d")), samples(a.photos)
    if a.ink:
        art = dict(random.Random(a.seed).sample(sorted(art.items()), 4)) | in_ink(random.Random(a.seed))
    plain = others.coloured(random.Random(3))
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.seed * 1000 + i, 5, a.group, a.fonts, icons, art, files, plain, a.calm, a.alike, a.apps) for i in range(math.ceil(a.pages / 5))]
    count = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, pages in enumerate(pool.map(draw_some, jobs)):
            (a.out / f"{a.seed}-{i}.pkl").write_bytes(pickle.dumps(pages))
            count += sum(len(boxes) for _, boxes in pages)
    print(f"{5 * len(jobs)} pages with {count} emojis")


class Finder(nn.Module):
    """RGB in [0, 1] in. Out, for each grid point: is an emoji's middle here, its width and height, and its middle's place in the cell."""

    def __init__(self, donor=False, wide=64):
        super().__init__()
        import timm
        self.body = timm.create_model(DONOR, pretrained=donor, features_only=True, out_indices=(1, 2, 3))
        self.side = nn.ModuleList(nn.Conv2d(n, wide, 1) for n in self.body.feature_info.channels())
        self.mix = nn.ModuleList(nn.Sequential(nn.Conv2d(wide, wide, 3, padding=1, bias=False), nn.BatchNorm2d(wide), nn.ReLU()) for _ in range(3))
        self.out = nn.Conv2d(wide, 5, 1)
        nn.init.constant_(self.out.bias, 0)
        nn.init.constant_(self.out.bias[:1], -4.6)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), False)

    def forward(self, x):
        levels = [side(f) for side, f in zip(self.side, self.body((x - self.mean) / self.std))]
        y = self.mix[2](levels[2])
        for k in (1, 0):
            y = self.mix[k](levels[k] + F.interpolate(y, scale_factor=2.0, mode="nearest"))
        y = self.out(y)
        return torch.cat([y[:, :1].sigmoid(), y[:, 1:3].clamp(-4, 4).exp() * 24, y[:, 3:].sigmoid()], 1)


def wear(img, rng):
    """As pages look once scaled, sent and saved."""
    if rng.random() < 0.45:
        s, side = rng.uniform(0.5, 0.9), img.shape[0]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
        img = cv2.resize(img, (side, side), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if rng.random() < 0.3:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 92)])[1], 1)
    return img


def scan(img, rng):
    """As from an old scanner: grey, hard, with specks, smudges and creases."""
    r = np.random.default_rng(rng.randrange(1 << 30))
    g, side = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), img.shape[0]
    if g.mean() < 100:
        g = 255 - g
    paper = np.percentile(g, 90)
    g = (g - paper) * rng.uniform(1, 3) + rng.uniform(225, 255)
    if rng.random() < 0.5:                                             # letters break up or run together
        g += cv2.GaussianBlur(r.normal(0, 1, g.shape).astype(np.float32), (0, 0), rng.uniform(0.6, 1.5)) * rng.uniform(20, 110)
    for _ in range(rng.choice([0, 3, 10, 40])):                        # specks and smudges
        x, y, a = rng.randrange(side), rng.randrange(side), rng.uniform(0.5, 6)
        cv2.ellipse(g, (x, y), (max(1, int(a)), max(1, int(a * rng.uniform(0.3, 1)))), rng.uniform(0, 180), 0, 360, rng.uniform(0, 150), -1)
    for _ in range(rng.choice([0, 0, 1, 3])):                          # creases and stray lines
        x, y, t, n = rng.randrange(side), rng.randrange(side), rng.choice([0, 90, rng.uniform(0, 180)]), rng.uniform(5, side)
        cv2.line(g, (x, y), (int(x + n * math.cos(math.radians(t))), int(y + n * math.sin(math.radians(t)))), rng.uniform(0, 170), rng.choice([1, 1, 2, 4]))
    if rng.random() < 0.4:
        g = (g - 128) * 6 + 128
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


class Crops(torch.utils.data.IterableDataset):
    """Pieces of the drawn pages, and with `empty` also of real photos and scans, in which nothing is an emoji."""

    def __init__(self, folder, batch, seed, empty=None):
        self.files, self.batch, self.seed = sorted(Path(folder).glob("*.pkl")), batch, seed
        self.empty = [p for f in sorted(Path(empty).glob("*.pkl")) for p in pickle.loads(f.read_bytes())] if empty else []

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        cv2.setNumThreads(1)
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        some, bare = [], []
        while True:
            if self.empty:
                if len(bare) > 11:
                    bare.pop(rng.randrange(len(bare)))
                photo = cv2.imdecode(np.frombuffer(rng.choice(self.empty), np.uint8), 1)
                most = rng.uniform(900, 1800) / max(photo.shape[:2])
                bare.append((cv2.resize(photo, None, fx=most, fy=most, interpolation=cv2.INTER_AREA) if most < 1 else photo, np.zeros((0, 4), np.float32)))
            if len(some) > 5:
                some.pop(rng.randrange(len(some)))
            png, boxes = rng.choice(pickle.loads(rng.choice(self.files).read_bytes()))
            some.append((cv2.imdecode(np.frombuffer(png, np.uint8), 1), np.array(boxes, np.float32).reshape(-1, 4)))
            for _ in range(3):
                yield tuple(torch.from_numpy(np.stack(v)) for v in zip(*(self.one(*rng.choice(bare if bare and rng.random() < 0.3 else some), rng) for _ in range(self.batch))))

    def one(self, img, boxes, rng):
        H, W = img.shape[:2]
        side = int(SIZE / math.exp(rng.uniform(math.log(0.6), math.log(2.4))))
        x, y = rng.randint(0, max(0, W - side)), rng.randint(0, max(0, H - side))
        if len(boxes) and rng.random() < 0.6:                              # on calm pages most places hold nothing
            b = boxes[rng.randrange(len(boxes))]
            x, y = (int(min(max(0, v - rng.uniform(0.05, 0.95) * side), max(0, most - side))) for v, most in ((b[0], W), (b[1], H)))
        part = img[y:y + side, x:x + side]
        s = SIZE / side
        part = cv2.resize(cv2.copyMakeBorder(part, 0, side - part.shape[0], 0, side - part.shape[1], cv2.BORDER_REPLICATE),
                          (SIZE, SIZE), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        b = (boxes - [x, y, x, y]) * s
        middle = (b[:, :2] + b[:, 2:]) / 2
        b = b[(middle > 0).all(1) & (middle < SIZE).all(1)]
        if self.empty and not len(b) and rng.random() < 0.3:
            part = scan(part, rng)
        return (wear(part, rng)[:, :, ::-1].transpose(2, 0, 1).copy(), *goal(b, SIZE // STEP))


def goal(boxes, n):
    """The answer for these boxes on an n by n grid: a soft peak at each middle, and size and place where one is."""
    peak, rest, at = np.zeros((n, n), np.float32), np.zeros((4, n, n), np.float32), np.zeros((n, n), np.float32)
    ys, xs = np.mgrid[:n, :n]
    for a, b, c, d in boxes / STEP:
        x, y = (a + c) / 2, (b + d) / 2
        i, j = min(n - 1, int(y)), min(n - 1, int(x))
        soft = max(0.5, 0.12 * min(c - a, d - b))
        peak = np.maximum(peak, np.exp(-((xs - j) ** 2 + (ys - i) ** 2) / (2 * soft ** 2)).astype(np.float32))
        rest[:, i, j], at[i, j] = ((c - a) * STEP, (d - b) * STEP, x - j, y - i), 1
    return peak, rest, at


def loss_of(got, peak, rest, at):
    p, one = got[:, 0].clamp(1e-5, 1 - 1e-5), at > 0
    hit = -((1 - p) ** 2 * p.log())[one].sum()
    quiet = -((1 - peak) ** 4 * p ** 2 * (1 - p).log())[~one].sum()
    size = (got[:, 1:3].log() - rest[:, :2].clamp(min=1).log()).abs().sum(1)[one].sum()
    place = (got[:, 3:] - rest[:, 2:]).abs().sum(1)[one].sum()
    return (hit + quiet + 1.5 * size + place) / at.sum().clamp(min=1)


def check(model, pages):
    """On whole pages at three sizes: emojis found, and marks where none is, for each 100 emojis."""
    from ..reader import SURE, boxes_of, overlap
    model.eval()
    out = {}
    for scale in (0.75, 1, 2):
        true = found = wrong = 0
        for img, boxes in pages:
            part = cv2.resize(img[:1200, :1000], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            h, w = (v // 32 * 32 for v in part.shape[:2])
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                got = model(torch.from_numpy(part[:h, :w, ::-1].copy()).permute(2, 0, 1)[None].float() / 255)[0].float().numpy()
            b = boxes * scale
            b = b[(b[:, 2] < w) & (b[:, 3] < h)]
            marks = [m for m, _ in boxes_of(got, SURE)]
            hit = np.array([[overlap(m, t) > 0.4 for t in b] for m in marks]).reshape(len(marks), len(b))
            true, found, wrong = true + len(b), found + hit.any(0).sum(), wrong + (~hit.any(1)).sum()
        out[scale] = f"{found / true:.1%} +{100 * wrong / true:.1f}"
    model.train()
    return out


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dev = [(cv2.imdecode(np.frombuffer(p, np.uint8), 1), np.array(b, np.float32)) for f in sorted(a.dev.glob("*.pkl"))[:2] for p, b in pickle.loads(f.read_bytes())[:3]]
    model = Finder(donor=not a.start)
    if a.start:
        model.load_state_dict(torch.load(a.start, weights_only=True))
    model.to(memory_format=torch.channels_last)
    slow = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=a.rate, weight_decay=0.02)
    steady = Finder()
    start, told, total, seen = time.time(), 0.05, 0.0, 0
    for step, (x, *want) in enumerate(torch.utils.data.DataLoader(Crops(a.data, a.batch, a.seed, a.empty), batch_size=None, num_workers=1, prefetch_factor=4)):
        done = (time.time() - start) / (a.minutes * 60)
        if done >= 1:
            break
        opt.param_groups[0]["lr"] = a.rate * min(1, (step + 1) / 100) * (0.01 + 0.495 * (1 + math.cos(math.pi * done)))
        with torch.autocast("cpu", torch.bfloat16):
            got = model((x.float() / 255).to(memory_format=torch.channels_last))
        loss = loss_of(got.float(), *want)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        keep = min(0.995, step / (step + 10))
        for k, v in model.state_dict().items():
            slow[k] = slow[k].lerp(v, 1 - keep) if v.is_floating_point() else v.clone()
        total, seen = total + loss.item(), seen + 1
        if done >= told:
            told += 0.1
            steady.load_state_dict(slow)
            torch.save(slow, a.model)
            print(f"{done:4.0%} step {step} loss {total / seen:.3f}", check(steady, dev), flush=True)
            total = seen = 0
    steady.load_state_dict(slow)
    torch.save(slow, a.model)
    print("after", check(steady, dev), flush=True)


def export(a):
    import onnxruntime as ort
    model = Finder()
    model.load_state_dict(torch.load(a.model, weights_only=True))
    model.eval()
    torch.onnx.export(model, (torch.rand(1, 3, 640, 640),), str(a.save), input_names=["image"], output_names=["marks"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "marks": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    x = torch.rand(1, 3, 320, 960)
    with torch.no_grad():
        gap = float(np.abs(model(x).numpy() - ort.InferenceSession(str(a.save)).run(None, {"image": x.numpy()})[0]).max())
    print(f"saved {a.save}, {a.save.stat().st_size / 1e6:.0f} MB; largest difference from the trained model {gap:.1e}")
    if gap > 1e-2:
        raise SystemExit("the saved finder does not match the trained one")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("do", choices=["draw", "train", "export"])
    p.add_argument("--pages", type=int, default=400)
    p.add_argument("--calm", type=float, default=0.6, help="the share of pages with much room on them")
    p.add_argument("--ink", action="store_true", help="mostly emojis in black and white, in the colour of the text")
    p.add_argument("--alike", type=float, default=0, help="the share of lines with signs, single letters and labels, on pages with room")
    p.add_argument("--apps", type=float, default=0, help="the share of pages that show app windows or large emojis")
    p.add_argument("--group", default="train")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--photos", default="work/photos")
    p.add_argument("--out", type=Path, default=Path("work/emoji-pages"), help="where drawn pages go")
    p.add_argument("--data", type=Path, default=Path("work/emoji-pages"))
    p.add_argument("--empty", help="a folder of real photos and scans without emojis: as empty.py makes it")
    p.add_argument("--dev", type=Path, default=Path("work/emoji-pages-dev"))
    p.add_argument("--model", default="work/emoji-finder.pt")
    p.add_argument("--save", type=Path, default=FINDER)
    p.add_argument("--start", help="trained weights to go on from")
    p.add_argument("--minutes", type=float, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    {"draw": draw, "train": train, "export": export}[a.do](a)


if __name__ == "__main__":
    main()
