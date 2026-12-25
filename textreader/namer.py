"""A second opinion on emojis: which one it is, or that it is an icon after all (ONNX, CPU)."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

NAMER = Path(__file__).parent / "models" / "emoji.onnx"
SIDE = 40          # the network sees squares of this size
SHARE = 0.5        # how much the recogniser's own opinion counts; set on the development pages


def window(crop, x):
    """The square of a line crop (RGB) around `x` pixels from its left, edges repeated where it sticks out."""
    h, w = crop.shape[:2]
    left = int(round(x - h / 2))
    before, after = max(0, -left), max(0, left + h - w)
    part = crop[:, max(0, left):max(0, left) + h - before - after]
    part = cv2.copyMakeBorder(part, 0, 0, before, after, cv2.BORDER_REPLICATE)
    return cv2.resize(part, (SIDE, SIDE), interpolation=cv2.INTER_AREA if h > SIDE else cv2.INTER_CUBIC)


def combine(own, other, share=SHARE):
    """Both opinions as one. `own` (namer): "not an emoji" first; `other` (recogniser): emojis only, as it
    reads nearly every icon as some emoji and so has no say on that."""
    score = np.log(own + 1e-6)
    score[:, 1:] += share * np.log(other + 1e-4)
    score[:, 0] += share * np.log(0.1)
    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Namer:
    def __init__(self, charset, model=NAMER, threads=0):
        """`charset`: the recogniser's characters, to line its opinion up with ours."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.emojis = json.loads(meta["emojis"])
        self.known = frozenset(json.loads(meta["known"]))        # it has seen drawings of these
        self.columns = [1 + charset.index(e) for e in self.emojis]

    def __call__(self, crop, chars):
        """The characters of one line with its emojis named again. An icon becomes a space."""
        at = [i for i, c in enumerate(chars) if c[0] in self.known]
        if not at:
            return chars
        x = np.stack([window(crop, (chars[i][2] + chars[i][3]) / 2 * crop.shape[1]) for i in at])
        own = self.session.run(None, {"image": x.transpose(0, 3, 1, 2).astype(np.float32) / 255})[0]
        chars = list(chars)
        for i, p in zip(at, combine(own, np.stack([chars[i][4][self.columns] for i in at]))):
            k = int(p.argmax())
            chars[i] = (self.emojis[k - 1] if k else " ", float(p[k]), *chars[i][2:])
        return chars
