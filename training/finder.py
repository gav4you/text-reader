"""Teaches the line finder to notice emojis.

    python -m training.lines --whole --pages 200 --out work/pages
    python -m training.lines --whole --pages 8 --seed 900 --group dev --out work/pages-dev
    python -m training.finder train --minutes 60        # writes work/finder.pt
    python -m training.finder export                    # writes the finder the reader uses

It starts from PP-OCRv6 small's line finder, which passes over most emojis. A
frozen copy of it stays beside the one being trained and says what to answer
everywhere except on lines with an emoji and on icons, which are to be left
alone, so what it knows about ordinary text is kept. The copy sees the clean picture while the trained one
sees a worn one.

    python -m training.lines --whole --apart 0.35 --codes 0.12 --out work/pages-lead
    python -m training.finder train --lead --camera 0.5 --data work/pages-lead --photos PHOTOS --out work/lead.pt
    python -m training.finder export work/lead.pt --out textreader/models/lead.onnx

trains the one that finds blurred lines at the larger size, beside PP-OCRv6's own: emojis are left to the
other one, and it learns to see lines that a camera has blurred, letters far larger than usual, and prices as
one piece. PHOTOS is a folder of photos in the form that training.lines --whole saves pages in, with no boxes: .pkl files
with lists of (JPEG bytes, []). What to answer on them the donor and PP-OCRv6 medium's finder (--keen) say. Ours
were from TextOCR's training part, which has to be downloaded and packed by hand (DONORS.md).
"""
import argparse
import math
import pickle
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from textreader.reader import FINDER

from .blur import camera, disc
from .charset import EMOJI
from .donor import fetch

DONOR = "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_safetensors/resolve/{rev}/{name}"
REVISION = "eae2ee920a39fb3087637d3dbb58df1896ec1f24"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
SIZE = 640
# The finder marks the core of a line, not all of it. Measured on the donor's own marks, in line heights.
TOP, BOTTOM, SIDE = 0.30, 0.26, 0.20
_EMOJI = set(EMOJI)
PRICE = re.compile(r"\d[.,]\d")         # the donor cuts "25,000" at its comma
HUGE = 2.5                             # enlarged more than this, letters are too large for the donor, which then looks at a smaller picture


def from_donor(folder):
    from transformers import PPOCRV6SmallDetForObjectDetection
    return PPOCRV6SmallDetForObjectDetection.from_pretrained(fetch(folder, DONOR, REVISION, FILES)).eval()


def load(folder):
    return [x for f in sorted(Path(folder).glob("*.pkl")) for x in pickle.loads(f.read_bytes())]


def decode(page):
    return cv2.imdecode(np.frombuffer(page[0], np.uint8), 1), page[1]


def has_emoji(text):
    return any(c in _EMOJI for c in text)


def priced(text):
    """A price that stands alone. In a line with more words the donor says where the words part."""
    return PRICE.search(text) and len(text.split()) == 1


def tensor(image):
    return torch.from_numpy((image.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))


def wear(img, rng, share=0.0, h=0):
    """A worn copy. `share` of them are blurred as by a camera, by the height `h` of their letters."""
    if share and h and rng.random() < share:
        img = camera(img, min(h, 200), rng)
    elif rng.random() < 0.45:
        s = rng.uniform(0.5, 0.95)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
        img = cv2.resize(img, (SIZE, SIZE), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if rng.random() < 0.4:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 92)])[1], 1)
    return img


def paint(area, box, grow, value=1):
    x0, y0, x1, y1 = box
    area[max(0, round(y0 - grow)):max(0, round(y1 + grow)), max(0, round(x0 - grow)):max(0, round(x1 + grow))] = value


def marks(emojis, icons, shape):
    """`core` is where a line with an emoji should be marked; `area` is where `core` is the answer and not the donor."""
    core, area = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for box in icons:
        paint(area, box, 0)
    for x0, y0, x1, y1 in emojis:
        h = y1 - y0
        side = min(SIDE * h, 0.35 * (x1 - x0))
        paint(area, (x0, y0, x1, y1), 0.1 * h)
        paint(core, (x0 + side, y0 + TOP * h, x1 - side, y1 - BOTTOM * h), 0)
    return core, area


class Crops(torch.utils.data.Dataset):
    def __init__(self, pages, batch, steps, seed, share=0.0, lead=False, photos=()):
        self.pages, self.batch, self.steps, self.seed, self.share, self.lead = pages, batch, steps, seed, share, lead
        self.photos = photos

    def __len__(self):
        return self.steps

    def one(self, img, rows, rng, photo=False):
        """`zoom` comes out below zero for a photo, which another teacher answers for."""
        if photo and rng.random() < 0.5:                 # signs and labels often lean
            turn = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), rng.uniform(-20, 20), 1)
            img = cv2.warpAffine(img, turn, img.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        H, W = img.shape[:2]
        zoom = rng.uniform(0.9, 2.4) if photo else rng.uniform(1.5, 6) if self.lead and rng.random() < 0.4 else rng.uniform(0.6, 1.6)
        side = min(int(SIZE / zoom), H, W)
        x, y = rng.randint(0, W - side), rng.randint(0, H - side)
        s = SIZE / side
        clean = cv2.resize(img[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        near = [(((a - x) * s, (b - y) * s, (c - x) * s, (d - y) * s), text) for (a, b, c, d), text in rows
                if a < x + side and c > x and b < y + side and d > y]
        own = priced if self.lead else has_emoji
        core, area = marks([b for b, t in near if t and own(t)], [b for b, t in near if not t and not self.lead], (SIZE, SIZE))
        high = float(np.median([b[3] - b[1] for b, t in near if t] or [0]))
        return tensor(wear(clean, rng, self.share, high)), tensor(clean), torch.from_numpy(core), torch.from_numpy(area), torch.tensor(-s if photo else s)

    def __getitem__(self, step):
        rng = random.Random(self.seed * 1_000_003 + step)
        which = [bool(self.photos) and i % 2 == 1 for i in range(2)]
        some = [decode(rng.choice(self.photos if w else self.pages)) for w in which]            # kept packed: open pages would fill the memory
        return [torch.stack(v) for v in zip(*(self.one(*some[i % 2], rng, which[i % 2]) for i in range(self.batch)))]


def keen(session, clean, zoom):
    """What PP-OCRv6 medium's line finder marks in a crop, seen at the size the photo has: it is at its best there."""
    side = max(224, min(SIZE, round(SIZE / max(1, zoom) / 32) * 32))
    small = F.interpolate(clean[None], size=(side, side), mode="area")
    marks = torch.from_numpy(session.run(None, {session.get_inputs()[0].name: small.numpy()})[0])
    return F.interpolate(marks, size=(SIZE, SIZE), mode="bilinear")[0]


def loss_of(got, teacher, core, area):
    want = torch.where(area > 0, core, teacher)
    # A mark and its surroundings weigh the same, or the marks around ordinary words grow and the crops get too big.
    near = F.max_pool2d((want > 0.3).float()[:, None], 15, 1, 7)[:, 0]
    weight = 0.2 + 2 * near + 3 * area
    return ((F.binary_cross_entropy(got.clamp(1e-6, 1 - 1e-6), want, reduction="none") + 2 * (got - want).abs()) * weight).sum() / weight.sum()


def look(model, img):
    H, W = (v // 32 * 32 for v in img.shape[:2])
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        return model(tensor(img[:H, :W])[None].to(memory_format=torch.channels_last)).last_hidden_state[0, 0].float().numpy() > 0.3


def check(model, pages, donor):
    """Shares of lines and lone icons that get a mark, and `same`: how well the marks on ordinary text match the donor's."""
    seen, both, any_ = {"emoji": [], "text": [], "icon": []}, 0, 0
    for (img, rows), old in zip(pages, donor):
        out = look(model, img)
        H, W = out.shape
        for (x0, y0, x1, y1), text in rows:
            if y1 >= H or x1 >= W or x1 - x0 < 4:
                continue
            at = np.s_[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
            part = out[at]
            wide = min(0.7, 1 - 0.8 * (y1 - y0) / (x1 - x0))
            kind = "icon" if not text else "emoji" if has_emoji(text) else "text"
            seen[kind].append(part.any() if kind == "icon" else part.any(0).mean() >= wide)
            if kind == "text":
                both, any_ = both + (part & old[at]).sum(), any_ + (part | old[at]).sum()
    return {**{k: round(float(np.mean(v)), 3) for k, v in seen.items()}, "same": round(float(both / any_), 3)}


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    teacher, model = from_donor(a.donor), from_donor(a.donor)
    if a.start:
        model.load_state_dict(torch.load(a.start, weights_only=True))
    pages, dev = load(a.data), [decode(x) for x in load(a.dev)][::2]
    marked = [look(teacher, img) for img, _ in dev]
    far = [(cv2.filter2D(img, -1, disc(0.3 * np.median([b[3] - b[1] for b, t in rows if t]))), rows) for img, rows in dev] if a.camera else []
    def report():
        return (check(model, dev, marked), *([{"out of focus": check(model, far, marked)}] if far else []))
    print(f"{len(pages)} pages; before", *report(), flush=True)
    if a.photos:
        import onnxruntime as ort
        some = ort.SessionOptions()
        some.intra_op_num_threads = a.threads
        some.add_session_config_entry("session.intra_op.allow_spinning", "0")
        medium = ort.InferenceSession(a.keen, some)
    for m in (teacher, model):
        m.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.rate, weight_decay=0.01)
    data = torch.utils.data.DataLoader(Crops(pages, a.batch, 10 ** 7, a.seed, a.camera, a.lead, load(a.photos) if a.photos else ()), batch_size=None, num_workers=1, prefetch_factor=4)
    start, told, total, seen = time.time(), 0.0, 0.0, 0
    for step, (worn, clean, core, area, zoom) in enumerate(data):
        done = (time.time() - start) / (a.minutes * 60)
        if done >= 1:
            break
        opt.param_groups[0]["lr"] = a.rate * min(1, (step + 1) / 50) * (0.02 + 0.49 * (1 + math.cos(math.pi * done)))
        with torch.autocast("cpu", torch.bfloat16):
            with torch.no_grad():
                guide = teacher(clean.to(memory_format=torch.channels_last)).last_hidden_state
                for i in torch.nonzero(zoom > HUGE).flatten().tolist():
                    small = F.interpolate(clean[i:i + 1], scale_factor=0.25, mode="area")
                    guide[i:i + 1] = F.interpolate(teacher(small).last_hidden_state.float(), scale_factor=4, mode="bilinear").to(guide.dtype)
                for i in torch.nonzero(zoom < 0).flatten().tolist():
                    guide[i] = torch.maximum(guide[i].float(), keen(medium, clean[i], -float(zoom[i]))).to(guide.dtype)
            got = model(worn.to(memory_format=torch.channels_last)).last_hidden_state   # eval mode keeps the donor's batch statistics
        loss = loss_of(got.float()[:, 0], guide.float()[:, 0], core, area)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total, seen = total + loss.item(), seen + 1
        if done >= told:
            told += 0.1
            torch.save(model.state_dict(), a.out)
            print(f"{done:4.0%} step {step} loss {total / seen:.3f}", *report(), flush=True)
            total = seen = 0
    torch.save(model.state_dict(), a.out)
    print("after", *report(), flush=True)


class Plain(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).last_hidden_state


def export(a):
    import onnxruntime as ort
    model = from_donor(a.donor)
    if a.model:
        model.load_state_dict(torch.load(a.model, weights_only=True))
    model = Plain(model).eval()
    Path(a.out).parent.mkdir(exist_ok=True)
    torch.onnx.export(model, (torch.randn(1, 3, 640, 640),), a.out, input_names=["x"], output_names=["marks"],
                      dynamic_axes={"x": {0: "n", 2: "h", 3: "w"}, "marks": {0: "n", 2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    other = torch.randn(1, 3, 320, 960)
    with torch.no_grad():
        gap = float(np.abs(model(other).numpy() - ort.InferenceSession(a.out).run(None, {"x": other.numpy()})[0]).max())
    print(f"saved {a.out}; largest difference from the trained model {gap:.1e}")
    if gap > 1e-3:
        raise SystemExit("the saved finder does not match the trained one")


def main():
    p = argparse.ArgumentParser()
    jobs = p.add_subparsers(required=True)
    t, e = jobs.add_parser("train"), jobs.add_parser("export")
    for q in (t, e):
        q.add_argument("--donor", default="work/finder-donor")
    t.add_argument("--data", default="work/pages")
    t.add_argument("--dev", default="work/pages-dev")
    t.add_argument("--start", help="a saved finder to go on from; the donor when left out")
    t.add_argument("--out", default="work/finder.pt")
    t.add_argument("--minutes", type=float, default=60)
    t.add_argument("--camera", type=float, default=0.0, help="the share of the crops that get the blur of a camera")
    t.add_argument("--lead", action="store_true", help="train the finder for blurred lines: text only, large letters and whole prices")
    t.add_argument("--photos", help="a folder of photos packed as pages, the other half of the crops")
    t.add_argument("--keen", default="work/finder-medium.onnx", help="PP-OCRv6 medium's line finder, which helps to answer for photos")
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--rate", type=float, default=2e-4)
    t.add_argument("--threads", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(run=train)
    e.add_argument("model", nargs="?", default="work/finder.pt")
    e.add_argument("--out", default=str(FINDER))
    e.set_defaults(run=export)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
