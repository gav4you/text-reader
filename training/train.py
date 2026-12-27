"""Trains the reader on drawn lines.

    python -m training.train --minutes 40 --out work/model.pt
    python -m training.train --start work/model.pt --data work/more --minutes 40
"""
import argparse
import copy
import math
import pickle
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from textreader.image import HEIGHT, STEP, batch, strip
from textreader.recognizer import decode

from .blur import camera
from .charset import EMOJI, LATIN
from .donor import extend, from_donor

EMOJIS = frozenset(EMOJI)


def load(folder):
    return [row for f in sorted(Path(folder).glob("*.pkl")) for row in pickle.loads(f.read_bytes())]


def jpeg(img, rng, low, high):
    return cv2.imdecode(cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(low, high)])[1], 1)[:, :, ::-1]


def soft(img, h, rng):
    """A blurry copy, as when a whole picture was shrunk, enlarged and saved again. `h` is the height of the text."""
    H, W = img.shape[:2]
    s = rng.uniform(max(0.5, min(0.85, 9 / h)), 0.95)
    small = cv2.resize(img, (max(4, round(W * s)), max(4, round(H * s))),
                       interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    img = cv2.resize(small, (W, H), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    return jpeg(img, rng, 30, 90) if rng.random() < 0.8 else img


def cut(row, rng=None, share=0.0):
    """One line cropped the way the line finder crops it; with `rng`, moved and worn at random. `share` of the lines get a camera's blur."""
    data, (x0, y0, x1, y1), label = row
    img = cv2.imdecode(np.frombuffer(data, np.uint8), 1)[:, :, ::-1]
    h = y1 - y0
    if rng is not None:                                    # worn before it is cropped, like a page
        wear = rng.random()
        if share and rng.random() < share:
            img = camera(img, h, rng)
            if rng.random() < 0.6:
                img = jpeg(img, rng, 40, 95)
        elif wear < 0.50:
            img = soft(img, h, rng)
        elif wear < 0.62:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, max(0.6, 0.05 * h)))
        elif wear < 0.74:
            img = jpeg(img, rng, 35, 92)
    grow = [0.05, 0.05, 0.05, 0.05] if rng is None else [
        rng.uniform(-0.08, 0.30), rng.uniform(-0.12, 0.25), rng.uniform(-0.08, 0.30), rng.uniform(-0.12, 0.25)]
    if not label and rng is not None:
        grow = [rng.uniform(0, 0.5) for _ in range(4)]
    if x1 - x0 < h:                                        # never trim away a lone comma
        grow = [max(0, g) for g in grow]
    a, b = max(0, int(x0 - grow[0] * h)), max(0, int(y0 - grow[1] * h))
    c, d = int(math.ceil(x1 + grow[2] * h)), int(math.ceil(y1 + grow[3] * h))
    img = np.ascontiguousarray(img[b:d, a:c])
    if rng is None:
        return img
    if rng.random() < 0.50:                                # read from an enlarged copy
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.10:
        noise = np.random.default_rng(rng.randrange(2 ** 32)).normal(0, rng.uniform(2, 10), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.05:
        img = 255 - img
    return img


def blurred(rows, how=soft):
    """Blurry copies of lines, the same ones every time."""
    out = []
    for i, (data, box, label) in enumerate(rows):
        img = how(cv2.imdecode(np.frombuffer(data, np.uint8), 1)[:, :, ::-1], box[3] - box[1], random.Random(i))
        out.append((cv2.imencode(".png", img[:, :, ::-1])[1].tobytes(), box, label))
    return out


class Lines(torch.utils.data.Dataset):
    """Batches of lines of like width, so little is wasted on padding."""

    def __init__(self, rows, charset, size, steps, seed, share=0.0):
        self.index = {c: i for i, c in enumerate(charset, 1)}
        self.rows, self.size, self.steps, self.seed, self.share = rows, size, steps, seed, share
        ratio = [(r[1][2] - r[1][0]) / max(1, r[1][3] - r[1][1]) for r in rows]
        order = np.argsort(ratio)
        self.order = [i for i in order if ratio[i] < 26]

    def __len__(self):
        return self.steps

    def __getitem__(self, step):
        rng = random.Random(self.seed * 1_000_003 + step)
        at = rng.randrange(max(1, len(self.order) - 400))
        chosen = rng.sample(self.order[at:at + 400], min(self.size, len(self.order)))
        strips, labels = [], []
        for i in chosen:
            img = cut(self.rows[i], rng, self.share)
            label = [self.index[c] for c in self.rows[i][2] if c in self.index]
            s = strip(img)
            if rng.random() < 0.40:                        # wider or narrower letters
                s = cv2.resize(s, (max(HEIGHT, int(s.shape[1] * rng.uniform(0.8, 1.4))), HEIGHT))
            if s.shape[1] // STEP < len(label) + 2:
                s = cv2.resize(s, ((len(label) * 2 + 2) * STEP, HEIGHT))
            strips.append(s)
            labels.append(label)
        lengths = [-(-s.shape[1] // STEP) for s in strips]
        images = batch(strips)                             # few different widths, or PyTorch's memory keeps growing
        images = np.pad(images, ((0, 0), (0, 0), (0, 0), (0, -images.shape[3] % 64)))
        return (torch.from_numpy(images), torch.tensor([v for x in labels for v in x], dtype=torch.long),
                torch.tensor(lengths), torch.tensor([len(x) for x in labels]))


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


@torch.no_grad()
def check(model, rows):
    """Share of whole lines right, character error, and how often an icon is read as text."""
    model.eval()
    right = lines = wrong = chars = quiet = icons = 0
    order = sorted(range(len(rows)), key=lambda i: (rows[i][1][2] - rows[i][1][0]) / max(1, rows[i][1][3] - rows[i][1][1]))
    for at in range(0, len(order), 32):
        part = [rows[i] for i in order[at:at + 32]]
        strips = [strip(cut(r)) for r in part]
        with torch.autocast("cpu", torch.bfloat16):          # some donors are far slower without
            probs = model(torch.from_numpy(batch(strips)))
        probs = probs.float().softmax(-1).numpy()
        for r, s, p in zip(part, strips, probs):
            text = "".join(c[0] for c in decode(p[:-(-s.shape[1] // STEP)], model.charset)).strip()
            if r[2]:
                lines, right = lines + 1, right + (text == r[2])
                wrong, chars = wrong + edits(text, r[2]), chars + len(r[2])
            else:
                icons, quiet = icons + 1, quiet + (not text)
    return dict(lines_right=right / max(1, lines), char_error=wrong / max(1, chars), icons_silent=quiet / max(1, icons))


def judge(model, dev):
    """The check on clean and on blurred lines, for the log, and the mean character error."""
    both = {k: check(model, rows) for k, rows in dev.items()}
    error = sum(v["char_error"] for v in both.values()) / len(both)
    return error, " | ".join(k + " " + " ".join(f"{n} {x:.4f}" for n, x in v.items()) for k, v in both.items())


def save(model, path):
    torch.save(dict(state=model.state_dict(), charset=model.charset), path)


def restore(path, donor, charset=None):
    kept = torch.load(path, weights_only=True)
    model, _ = from_donor(donor, kept["charset"])
    model.load_state_dict(kept["state"])
    return extend(model, charset) if charset and list(charset) != kept["charset"] else model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["work/train"])
    p.add_argument("--dev", default="work/dev")
    p.add_argument("--donor", default="work/donor")
    p.add_argument("--start", help="a saved model to go on from; the donor when left out")
    p.add_argument("--out", default="work/model.pt")
    p.add_argument("--minutes", type=float, default=40)
    p.add_argument("--emoji", type=float, default=1, help="the share of the lines with an emoji to use")
    p.add_argument("--camera", type=float, default=0.0, help="the share of the lines that get the blur of a camera")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--rate", type=float, default=6e-4)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if a.start:
        model = restore(a.start, a.donor, LATIN)
    else:
        model, new = from_donor(a.donor, LATIN)
        print(f"{len(LATIN)} characters, {len(new)} of them new to the donor", flush=True)
    rng = random.Random(a.seed)
    rows = [r for d in a.data for r in load(d) if rng.random() < a.emoji or EMOJIS.isdisjoint(r[2])]
    dev = load(a.dev)[:500]
    print(f"{len(rows)} training lines, {len(dev)} development lines", flush=True)
    dev = dict(clean=dev, blurred=blurred(dev), **(dict(camera=blurred(dev, camera)) if a.camera else {}))
    print("before", judge(model, dev)[1], flush=True)

    model.to(memory_format=torch.channels_last)
    head = list(model.head.parameters())
    rest = [q for n, q in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW([dict(params=rest, lr=a.rate * 0.4), dict(params=head, lr=a.rate)], weight_decay=0.01)
    peak = [g["lr"] for g in opt.param_groups]
    data = torch.utils.data.DataLoader(Lines(rows, model.charset, a.batch, 10 ** 7, a.seed, a.camera), batch_size=None,
                                       num_workers=1, prefetch_factor=6)
    steady = copy.deepcopy(model)                          # a running average of the weights, which reads better than the last ones
    start, best, told, total, seen = time.time(), 1.0, 0, 0.0, 0
    for step, (image, target, length, count) in enumerate(data):
        done = (time.time() - start) / (a.minutes * 60)
        if done >= 1:
            break
        warm = min(1, (step + 1) / 300)
        for g, lr in zip(opt.param_groups, peak):
            g["lr"] = lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
        model.eval()                                       # keep the donor's batch statistics
        with torch.autocast("cpu", torch.bfloat16):
            out = model(image.to(memory_format=torch.channels_last))
        scores = F.log_softmax(out.float(), -1).transpose(0, 1)
        loss = F.ctc_loss(scores, target, length, count, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(steady.parameters()), list(model.parameters()), max(1 / (step + 1), 0.004))
        total, seen = total + loss.item(), seen + 1
        if done >= told:
            told += 0.1
            error, words = judge(steady, dev)
            if error < best:
                best = error
                save(steady, a.out)
            print(f"{done:4.0%} step {step} loss {total / seen:.3f} {words}", flush=True)
            total = seen = 0
    error, words = judge(steady, dev)
    print("after", words, flush=True)
    if error <= best:
        save(steady, a.out)
    else:                                                  # the practice lines may not hold what this round was for
        last = Path(a.out).with_suffix(".last.pt")
        save(steady, last)
        print(f"{a.out} holds earlier weights, which made fewer mistakes on the practice lines; the last ones are in {last}")


if __name__ == "__main__":
    main()
