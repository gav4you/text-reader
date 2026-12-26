"""Says which emoji a picture shows, or that it shows none (ONNX, CPU)."""
import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).parent
MODEL = HERE / "model.onnx"
EMOJIS = (HERE / "emojis.txt").read_text(encoding="utf-8").strip()
FILLS = 0.8        # an emoji's share of the square it is judged in, about as in training


class Emoji(NamedTuple):
    text: str | None          # None: an icon, a word or nothing
    confidence: float


def square(picture, x, y, size, side):
    """The square of `size` pixels around (x, y), as `side` pixels, edges repeated where it sticks out. RGB."""
    h, w = picture.shape[:2]
    left, top = int(round(x - size / 2)), int(round(y - size / 2))
    across, down = np.clip(np.arange(left, left + size), 0, w - 1), np.clip(np.arange(top, top + size), 0, h - 1)
    part = picture[down[:, None], across]
    return cv2.resize(part, (side, side), interpolation=cv2.INTER_AREA if size > side else cv2.INTER_CUBIC)


class EmojiReader:
    def __init__(self, model=MODEL, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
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

    def name(self, picture, boxes=None):
        """An `Emoji` for each (left, top, right, bottom) in an RGB picture. Without boxes, the whole picture is one."""
        picture = np.asarray(picture)
        if boxes is None:
            boxes = [(0, 0, picture.shape[1], picture.shape[0])]
        places = [((a + c) / 2, (b + d) / 2, max(1, round(max(c - a, d - b) / FILLS))) for a, b, c, d in boxes]
        best = [(int(p.argmax()), float(p.max())) for p in self.chances(picture, places)]
        return [Emoji(self.emojis[k - 1] if k else None, sure) for k, sure in best]
