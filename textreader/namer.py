"""A second opinion on emojis: which one it is, or that it is an icon after all (ONNX, CPU)."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

NAMER = Path(__file__).parent / "models" / "emoji.onnx"


@dataclass(frozen=True)
class Looks:
    """Where to look and what to believe. Distances are shares of the line's height. Set on the development pages."""
    late: float = 0.12        # the recogniser reports an emoji this far to the right of its middle
    share: float = 0.5        # how much the recogniser's own opinion counts
    icon: float = 1.0         # below 1, the network's "not an emoji" counts for less


LOOKS = Looks()


def window(crop, x, side):
    """The square of a line crop (RGB) around `x` pixels from its left, edges repeated where it sticks out."""
    h, w = crop.shape[:2]
    left = int(round(x - h / 2))
    before, after = max(0, -left), max(0, left + h - w)
    part = crop[:, min(max(0, left), w - 1):max(0, left) + h - before - after]
    if part.shape[1] == 0:
        part = crop[:, -1:] if left > 0 else crop[:, :1]
        before = h - 1 if left <= 0 else 0
        after = 0 if left <= 0 else h - 1
    part = cv2.copyMakeBorder(part, 0, 0, before, after, cv2.BORDER_REPLICATE)
    return cv2.resize(part, (side, side), interpolation=cv2.INTER_AREA if h > side else cv2.INTER_CUBIC)


def combine(own, other, share=LOOKS.share, icon=LOOKS.icon):
    """Both opinions as one. `own` (namer): "not an emoji" first; `other` (recogniser): emojis only, as it
    reads nearly every icon as some emoji and so has no say on that."""
    score = np.log(own + 1e-6)
    score[:, 1:] += share * np.log(other + 1e-4)
    score[:, 0] += share * np.log(0.1) + np.log(icon)
    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Namer:
    def __init__(self, charset, model=NAMER, threads=0, looks=LOOKS):
        """`charset`: the recogniser's characters, to line its opinion up with ours."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.emojis = json.loads(meta["emojis"])
        self.known = frozenset(json.loads(meta["known"]))        # it has seen drawings of these
        self.columns = [1 + charset.index(e) for e in self.emojis]
        self.side = self.session.get_inputs()[0].shape[2]
        self.looks = looks

    def ask(self, crop, places, batch=32):
        x = np.stack([window(crop, at, self.side) for at in places]).transpose(0, 3, 1, 2).astype(np.float32) / 255
        return np.concatenate([self.session.run(None, {"image": x[i:i + batch]})[0] for i in range(0, len(x), batch)])

    def middle(self, c, h, w):
        return (c[2] + c[3]) / 2 * w - self.looks.late * h

    def __call__(self, crop, chars):
        """The characters of one line with its emojis named again and icons turned into spaces."""
        chars = list(chars)
        h, w = crop.shape[:2]
        at = [i for i, c in enumerate(chars) if c[0] in self.known]
        if at:
            own = self.ask(crop, [self.middle(chars[i], h, w) for i in at])
            for i, p in zip(at, combine(own, np.stack([chars[i][4][self.columns] for i in at]), self.looks.share, self.looks.icon)):
                k = int(p.argmax())
                chars[i] = (self.emojis[k - 1] if k else " ", float(p[k]), *chars[i][2:])
        return chars
