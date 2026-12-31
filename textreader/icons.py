"""Tells an icon that was read as a letter or digit from a real one, by a look at the picture.

A small network sees the place of a short word with what stands around it. By itself it would now and then take a real
digit on a blurred page or in a badge for an icon. So a word goes only if the reader was unsure of it anyway and just
one of its readings has it, and is otherwise marked as unsure. A reader with one size only marks. Trained by training/icons.py.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("models") / "icons.onnx"
HIGH, WIDE = 40, 80
MANY = 256                    # looked at together, or a page full of numbers takes gigabytes


@dataclass(frozen=True)
class Limits:
    """Set on the development pages and on tables of lone digits, see lab/experiments/TXT-005-icon-or-letter."""
    signs: int = 2            # longer words are not looked at
    out: float = 0.9          # how surely an icon, for an unsure word that one reading has to go
    doubt: float = 0.5        # and for any to become unsure
    small: float = 14         # in a box lower than this many pixels a real digit is too much of a smudge to tell


LIMITS = Limits()


def signs(text):
    """Its letters and digits."""
    return "".join(c for c in text if c.isalnum())


def look(grey, box):
    """What is around the middle of a word's box: two of its heights high and four wide."""
    x0, y0, x1, y1 = box
    high = max(6.0, y1 - y0)
    s = HIGH / (2 * high)
    if s < 0.7:
        k = max(1, round(1 / s))
        reach = int(2 * high + k + 2)                      # smoothing the whole of a large picture for one word takes long
        left, top = max(0, int((x0 + x1) / 2) - reach), max(0, int((y0 + y1) / 2) - reach)
        grey = cv2.blur(grey[top:top + 2 * reach + 1, left:left + 2 * reach + 1], (k, k))
        x0, x1, y0, y1 = x0 - left, x1 - left, y0 - top, y1 - top
    m = np.float32([[s, 0, WIDE / 2 - s * (x0 + x1) / 2], [0, s, HIGH / 2 - s * (y0 + y1) / 2]])
    return cv2.warpAffine(grey, m, (WIDE, HIGH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def level(looks):
    """The paper becomes 0 and the ink 1 or -1, for black on white as for white on black."""
    x = np.asarray(looks, np.float32)
    x = x - np.partition(x.reshape(len(x), -1), (HIGH * WIDE - 1) // 2, 1)[:, (HIGH * WIDE - 1) // 2, None, None]
    return (x / np.maximum(12, np.abs(x).max((1, 2), keepdims=True)))[:, None]


class IconCheck:
    def __init__(self, model=MODEL, threads=0, limits=LIMITS):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.limits = limits

    def chances(self, image, boxes):
        """How likely an icon stands at each box of an RGB picture, from 0 to 1."""
        if not boxes:
            return np.zeros(0, np.float32)
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        score = []
        for i in range(0, len(boxes), MANY):
            x = level([look(grey, b) for b in boxes[i:i + MANY]])
            score.append((self.session.run(None, {"x": x})[0] + self.session.run(None, {"x": -x})[0]) / 2)
        return 1 / (1 + np.exp(-np.concatenate(score)))

    def __call__(self, image, words, readings, skip=()):
        """The places in `words` of those to drop, and of those to doubt. Those in `skip` are not looked at, nor are
        letters with an accent, which the network never saw."""
        asked = [i for i, w in enumerate(words) if i not in skip and 0 < len(signs(w.text)) <= self.limits.signs and signs(w.text).isascii()]
        drop, doubt = set(), set()
        for i, p in zip(asked, self.chances(image, [words[i].box for i in asked])):
            w = words[i]
            if p > self.limits.out and w.unsure and w.box[3] - w.box[1] >= self.limits.small and sum(has(r, w) for r in readings) < 2:
                drop.add(i)
            elif p > self.limits.doubt:
                doubt.add(i)
        return drop, doubt


def has(reading, word):
    """Whether a reading has the same letters and digits in the same place."""
    x0, y0, x1, y1 = word.box
    return any(signs(w.text) == signs(word.text) and min(w.box[2], x1) - max(w.box[0], x0) > -3
               and min(w.box[3], y1) - max(w.box[1], y0) > 0.4 * min(w.box[3] - w.box[1], y1 - y0) for w in reading)
