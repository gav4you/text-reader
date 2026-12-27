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
    def __init__(self, model=MODEL, threads=0, batch_size=8, charset=None):
        """`charset`: the characters to choose from, for one of PP-OCR's own models, which know thousands more."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options,
                                            providers=["CPUExecutionProvider"])
        about = self.session.get_modelmeta().custom_metadata_map
        self.entry, self.columns = self.session.get_inputs()[0].name, None
        if charset is None:
            self.charset = json.loads(about["charset"])
        else:
            self.charset = charset
            index = {c: i for i, c in enumerate([*about["character"].split("\n"), " "], 1)}
            self.columns = np.array([0, *(index.get(c, -1) for c in charset)])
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
            probs = self.session.run(None, {self.entry: batch([strips[j] for j in part])})[0]
            if self.columns is not None:
                lost = ~np.isin(probs.argmax(2), self.columns)             # a sign that only the donor knows, as the ⁄ of "1⁄2"
                probs = np.where(self.columns < 0, 0, probs[:, :, self.columns])
                probs[lost] = np.eye(1, probs.shape[2], dtype=probs.dtype) * 0.99
            else:
                lost = np.zeros(probs.shape[:2], bool)
            for j, p, gone in zip(part, probs, lost):
                width = strips[j].shape[1]
                steps = -(-width // STEP)
                p = np.asarray(p[:steps])
                read = decode(p, self.charset)
                for t in np.flatnonzero(gone[:steps]):            # the letters beside it are no whole word, "12"
                    for k in (max((k for k, c in enumerate(read) if c[3] < t), default=None),
                              min((k for k, c in enumerate(read) if c[2] > t), default=None)):
                        if k is not None:
                            read[k] = (read[k][0], 0.0, *read[k][2:])
                out[j] = [(ch, c, a * STEP / width, min(1.0, (b + 1) * STEP / width), p[a:b + 1].max(0), a, b) for ch, c, a, b in read], p
        return out
