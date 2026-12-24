"""Names one emoji at a time, or says that a picture is not an emoji (ONNX, CPU)."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

NAMER = Path(__file__).parent / "models" / "emoji.onnx"
SIDE = 40          # the network sees squares of this size


def window(crop, x):
    """The square of a line crop (RGB) around `x` pixels from its left, edges repeated where it sticks out."""
    h, w = crop.shape[:2]
    left = int(round(x - h / 2))
    before, after = max(0, -left), max(0, left + h - w)
    part = crop[:, max(0, left):max(0, left) + h - before - after]
    part = cv2.copyMakeBorder(part, 0, 0, before, after, cv2.BORDER_REPLICATE)
    return cv2.resize(part, (SIDE, SIDE), interpolation=cv2.INTER_AREA if h > SIDE else cv2.INTER_CUBIC)


class Namer:
    def __init__(self, model=NAMER, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.emojis = json.loads(self.session.get_modelmeta().custom_metadata_map["emojis"])
        self.known = frozenset(self.emojis)

    def __call__(self, windows):
        """For each square: (emoji or "", confidence)."""
        if not windows:
            return []
        x = np.stack(windows).transpose(0, 3, 1, 2).astype(np.float32) / 255
        probs = self.session.run(None, {"image": x})[0]
        return [(self.emojis[k - 1] if k else "", float(p[k])) for p, k in zip(probs, probs.argmax(1))]
