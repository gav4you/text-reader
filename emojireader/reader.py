"""Finds the emojis in a picture and says which they are (ONNX, CPU)."""
import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).parent
MODEL = HERE / "model.onnx"
FINDER = HERE / "finder.onnx"
EMOJIS = (HERE / "emojis.txt").read_text(encoding="utf-8").strip()
FILLS = 0.8        # an emoji's share of the square it is judged in, about as in training
STEP = 4           # the finder answers for squares of this many pixels
SURE = 0.3         # and marks an emoji from here on. Set on the development pages
TALL = 2048        # a longer page is searched in parts of this many rows, to spare memory
LAP = 256          # which share this many
FAINT = 0.15       # it marks these too, but then the name must be sure
NAMED = 0.8        # by this much
KEEP = 0.35        # a named emoji is reported from this confidence on. Set there too


class Emoji(NamedTuple):
    text: str | None          # None: an icon, a word or nothing
    confidence: float
    box: tuple | None = None  # left, top, right, bottom
    faint: bool = False       # hardly noticed: where anything else was read clearly, that is right


def square(picture, x, y, size, side):
    """The square of `size` pixels around (x, y), as `side` pixels, edges repeated where it sticks out. RGB."""
    h, w = picture.shape[:2]
    left, top = int(round(x - size / 2)), int(round(y - size / 2))
    across, down = np.clip(np.arange(left, left + size), 0, w - 1), np.clip(np.arange(top, top + size), 0, h - 1)
    part = picture[down[:, None], across]
    return cv2.resize(part, (side, side), interpolation=cv2.INTER_AREA if size > side else cv2.INTER_CUBIC)


def rgb(picture):
    """A Pillow image or a uint8 array, grey or with see-through parts or not, as an RGB array. What shows through
    is white, unless black or grey is unlike more of the picture's own ink."""
    if hasattr(picture, "convert"):
        picture = picture.convert("RGBA" if picture.has_transparency_data else "RGB")
    picture = np.asarray(picture)
    if picture.ndim == 2:
        return cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)
    if picture.shape[2] == 4:
        ink = picture[..., :3][picture[..., 3] > 30].mean(1)
        behind = min((255, 0, 128), key=lambda c: (np.abs(ink - c) < 60).mean().round(2)) if len(ink) else 255
        a = picture[..., 3:] / 255
        return np.round(picture[..., :3] * a + behind * (1 - a)).astype(np.uint8)
    return picture


def overlap(a, b):
    """The shared part of two boxes, of all they cover together."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def boxes_of(marks, sure=FAINT):
    """The finder's answer as (box, chance) pairs, surest first: each point that beats its neighbours and overlaps no surer one."""
    peak = marks[0]
    top = (peak >= sure) & (peak >= cv2.dilate(peak, np.ones((3, 3), np.uint8)))
    out = []
    for i, j in sorted(zip(*np.nonzero(top)), key=lambda at: -peak[at]):
        _, w, h, x, y = marks[:, i, j]
        x, y = (j + x) * STEP, (i + y) * STEP
        box = tuple(float(v) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        if all(overlap(box, other) < 0.4 for other, _ in out):
            out.append((box, float(peak[i, j])))
    return out


class EmojiReader:
    def __init__(self, model=MODEL, threads=0, finder=FINDER):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.finder = ort.InferenceSession(str(finder), options, providers=["CPUExecutionProvider"]) if finder else None
        meta = self.session.get_modelmeta().custom_metadata_map
        self.emojis = json.loads(meta["emojis"])
        self.known = frozenset(json.loads(meta["known"]))        # it has seen drawings of these
        self.side = self.session.get_inputs()[0].shape[2]

    def chances(self, picture, places, batch=32):
        """For each (x, y, size) in an RGB picture: the chance of "not an emoji", then of each of `self.emojis`."""
        if not len(places):
            return np.empty((0, len(self.emojis) + 1), np.float32)
        x = np.stack([square(picture, *at, self.side) for at in places]).transpose(0, 3, 1, 2).astype(np.float32) / 255
        return np.concatenate([self.session.run(None, {"image": x[i:i + batch]})[0] for i in range(0, len(x), batch)])

    def name(self, picture, boxes=None, sure=None):
        """An `Emoji` for each (left, top, right, bottom) in an RGB picture. Without boxes, the whole picture is one.
        `sure`: for each box, how sure it is already that an emoji is there."""
        picture = rgb(picture)
        if boxes is None:
            boxes = [(0, 0, picture.shape[1], picture.shape[0])]
        places = [((a + c) / 2, (b + d) / 2, max(1, round(max(c - a, d - b) / FILLS))) for a, b, c, d in boxes]
        out = []
        for box, p, known in zip(boxes, self.chances(picture, places), sure or [0] * len(boxes)):
            p[0] *= 1 - known
            k = int(p.argmax())
            out.append(Emoji(self.emojis[k - 1] if k else None, float(p[k] / p.sum()), tuple(box), 0 < known < SURE))
        return out

    def find(self, picture):
        """Where the emojis in a picture are, as (box, chance) pairs."""
        if not self.finder:
            raise ValueError("this reader was made without a finder: it can only name")
        picture = rgb(picture)
        h, w = picture.shape[:2]
        parts, tops = [], range(0, max(1, h - LAP), TALL - LAP)
        for top in tops:
            part = picture[top:top + TALL]
            whole = cv2.copyMakeBorder(part, 0, -part.shape[0] % 32, 0, -w % 32, cv2.BORDER_REPLICATE)
            marks = self.finder.run(None, {"image": whole.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
            first, last = LAP // 2 if top else 0, TALL - LAP // 2 if top != tops[-1] else h        # each middle belongs to one part
            parts += [((a, b + top, c, d + top), sure) for (a, b, c, d), sure in boxes_of(marks) if first <= (b + d) / 2 < last]
        return [(tuple(float(np.clip(v, 0, most)) for v, most in zip(box, (w, h, w, h))), sure) for box, sure in parts]

    def read(self, picture):
        """The emojis in a picture (a Pillow image or a uint8 array, RGB), in no particular order."""
        picture = rgb(picture)
        found = self.find(picture)
        return [e for e in self.name(picture, [box for box, _ in found], [sure for _, sure in found]) if e.text and e.confidence >= (NAMED if e.faint else KEEP)]
