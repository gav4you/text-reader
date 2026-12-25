"""Reads one line of text at a time with the trained model (ONNX, CPU)."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .image import STEP, batch, padded, strip

MODEL = Path(__file__).parent / "models" / "latin.onnx"


def decode(probs, charset):
    """Greedy CTC: a list of (character, confidence, first step, last step).

    `probs` is (steps, classes); class 0 is the blank."""
    best = probs.argmax(1)
    conf = probs.max(1)
    out, prev = [], 0
    for t, k in enumerate(best):
        if k and k == prev:
            ch, c, a, _ = out[-1]
            out[-1] = (ch, max(c, float(conf[t])), a, t)
        elif k:
            out.append((charset[k - 1], float(conf[t]), t, t))
        prev = k
    return out


class Recognizer:
    def __init__(self, model=MODEL, threads=0, batch_size=8):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options,
                                            providers=["CPUExecutionProvider"])
        self.charset = json.loads(self.session.get_modelmeta().custom_metadata_map["charset"])
        self.batch_size = batch_size

    def __call__(self, crops):
        """For each crop: its characters, and the chance of each class at each step.

        A character is (text, confidence, x0, x1, probs, first step, last step), x as a share of the
        width. `probs` holds the highest chance each class reached while the character was read."""
        strips = [strip(c) for c in crops]
        alike = {}                                            # only strips padded to one width go together, so
        for i, s in enumerate(strips):                        # that a line reads the same whatever else is read
            alike.setdefault(padded(s.shape[1]), []).append(i)
        out = [None] * len(strips)
        for part in (some[i:i + self.batch_size] for some in alike.values() for i in range(0, len(some), self.batch_size)):
            probs = self.session.run(None, {"image": batch([strips[j] for j in part])})[0]
            for j, p in zip(part, probs):
                width = strips[j].shape[1]
                steps = -(-width // STEP)
                p = np.asarray(p[:steps])
                out[j] = [(ch, c, a * STEP / width, min(1.0, (b + 1) * STEP / width), p[a:b + 1].max(0), a, b)
                          for ch, c, a, b in decode(p, self.charset)], p
        return out
