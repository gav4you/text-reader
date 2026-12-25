"""Finds the lines in a picture, reads them, and combines several readings.

Lines are found at two sizes. At the larger one, which leads, by PP-OCRv6's own
detector: it is best at ordinary text. At the smaller one by the copy we trained
to notice emojis too. The recogniser reads each line, and a small network of its
own has a second look at every emoji. Tesseract is an optional helper, off unless asked for: it
corrected nothing on the development pages and added wrong words.
"""
import shutil
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .image import crop_quad
from .namer import NAMER, Namer
from .recognizer import MODEL, Recognizer
from .spelling import Speller

FINDER = MODEL.with_name("finder.onnx")
FINDERS = {1: FINDER, 2: None}


@dataclass(frozen=True)
class Word:
    text: str
    box: tuple          # x0, y0, x1, y1 in the picture's pixels
    confidence: float   # 0 to 1
    source: str = ""


@dataclass(frozen=True)
class Rules:
    """When a helper reading may change the leading one. Set on the development pages."""
    unsure: float = 0.90      # the leader's word may be replaced below this
    sure: float = 0.95        # the helper must reach this to replace a word
    fill: float = 0.90        # and this to add a word where the leader has none
    emoji: float = 0.50       # the same for an emoji, which the line finder often misses at one size
    keep: float = 0.50        # words below this are dropped


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area


def _centre_in(a, b):
    x, y = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def touches(a, b):
    return _centre_in(a, b) or _centre_in(b, a) or iou(a, b) > 0.2


def _has_emoji(text):
    return any(ord(c) > 0x2300 for c in text)


def _is_emoji(char):
    return _has_emoji(char) and char not in "⌘▲▼▶★☆✓✕"


def merge(lead, helper, rules):
    """The leading words, with unsure ones replaced and empty places filled by the helper."""
    out = []
    for w in lead:
        if w.confidence < rules.unsure:
            same = [h for h in helper if h.confidence >= rules.sure and iou(h.box, w.box) > 0.5]
            if same:
                w = max(same, key=lambda h: iou(h.box, w.box))
        if _has_emoji(w.text):
            same = [h for h in helper if _has_emoji(h.text) and iou(h.box, w.box) > 0.5]
            w = max([w, *same], key=lambda h: h.confidence)
        out.append(w)
    out = [w for w in out if w.confidence >= rules.keep]      # so that they don't hide a sure word of the helper
    for h in helper:
        wanted = h.confidence >= rules.fill and sum(c.isalnum() for c in h.text) >= 2
        wanted = wanted or h.confidence >= rules.emoji and _has_emoji(h.text)
        if wanted and not any(touches(h.box, w.box) for w in out):
            out.append(h)
    return out


def tidy(chars):
    """Settles two pairs that look the same by the characters around them: l and I in "VIl", − and – in "1954−1978"."""
    out = list(chars)
    ends = [-1, *(i for i, c in enumerate(chars) if not (c[0].isascii() and c[0].isalpha())), len(chars)]
    for a, b in zip(ends, ends[1:]):
        word = "".join(c[0] for c in chars[a + 1:b])
        rest = word.replace("l", "")
        formula = "Al" in word or "Cl" in word                                # as in HCl and AlN
        before = "".join(c[0] for c in chars[:a + 1]).split(" ")
        second = word == "Il" and len(before) > 1 and before[-1] == "" and before[-2][:1].isupper()     # "War Il", not "Il Trovatore"
        if "l" in word and rest.isupper() and (len(rest) > 1 or word in ("Vl", "Xl") or second) and not formula:
            out[a + 1:b] = [("I", *c[1:]) if c[0] == "l" else c for c in chars[a + 1:b]]
    for i in range(2, len(out) - 2):
        if out[i][0] == "−" and all(out[k][0].isdigit() for k in (i - 2, i - 1, i + 1, i + 2)):
            out[i] = ("–", *out[i][1:])
    return out


def split_words(chars):
    """Characters grouped at spaces: (text, confidence, x0, x1). Confidence is the weakest letter's.

    An emoji is a word of its own, also right beside a letter or digit."""
    words, run = [], []
    for c in [*chars, (" ", 1.0, 1.0, 1.0)]:
        pair = run and (run[-1][0], c[0])
        if run and (c[0].isspace() or any(_is_emoji(a) and b.isalnum() for a, b in (pair, pair[::-1]))):
            words.append(("".join(r[0] for r in run), min(r[1] for r in run), run[0][2], run[-1][3]))
            run = []
        if not c[0].isspace():
            run.append(c)
    return words


class TextReader:
    def __init__(self, model=MODEL, scales=(1, 2), tesseract=False, rules=Rules(), threads=0,
                 finders=FINDERS, namer=NAMER, language="en"):
        """`tesseract`: True, False, or None to use it when it is installed. `finders`: a line finder for each
        size, None for PP-OCRv6's own. `namer`: None to keep the recogniser's own names for emojis. `language`: the word list
        that settles unsure letters, None for no list."""
        from rapidocr import RapidOCR
        self.recognize = Recognizer(model, threads)
        self.name = Namer(self.recognize.charset, namer, threads) if namer else None
        self.spell = Speller(self.recognize.charset, language) if language else None
        made = {f: RapidOCR(params={"Global.log_level": "critical", "Global.max_side_len": 8192,
                                    "Global.use_cls": False, "Global.use_rec": False,
                                    "Det.model_path": str(f) if f else None,
                                    "EngineConfig.onnxruntime.intra_op_num_threads": threads or -1})
                for f in {finders.get(s) for s in scales}}
        self.finders = {s: made[finders.get(s)] for s in scales}
        self.scales = scales
        self.rules = rules
        found = shutil.which("tesseract") is not None
        if tesseract and not found:
            raise RuntimeError("tesseract is not installed")
        self.tesseract = found if tesseract is None else tesseract

    def find_lines(self, image, scale=1):
        """Corner points of each line, in reading order. `image` is RGB, already at that scale."""
        found = self.finders[scale](image[:, :, ::-1], use_det=True, use_cls=False, use_rec=False)
        boxes = getattr(found, "boxes", None)
        return [] if boxes is None else [np.asarray(b, np.float32) for b in boxes]

    def read_once(self, image, scale=1):
        """One reading of the whole picture at one size."""
        big = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale,
                                                  interpolation=cv2.INTER_CUBIC)
        crops, backs = [], []
        for quad in self.find_lines(big, scale):
            crop, back = crop_quad(big, quad)
            if crop.shape[0] >= 4 and crop.shape[1] >= 4:
                crops.append(crop)
                backs.append(back)
        words = []
        for crop, back, (chars, grid) in zip(crops, backs, self.recognize(crops)):
            h, w = crop.shape[:2]
            chars = tidy(chars)
            if self.spell:
                chars = self.spell(chars, grid)
            if self.name:
                chars = self.name(crop, chars)
            for text, conf, x0, x1 in split_words(chars):
                corners = np.float32([[[x0 * w, 0], [x1 * w, 0], [x1 * w, h], [x0 * w, h]]])
                p = cv2.perspectiveTransform(corners, back)[0] / scale
                box = (*map(float, p.min(0)), *map(float, p.max(0)))
                words.append(Word(text, box, conf, f"model@{scale}x"))
        return words

    def read_tesseract(self, image, lang="eng"):
        import pytesseract
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        grey = cv2.resize(grey, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        d = pytesseract.image_to_data(grey, lang=lang, config="--psm 11",
                                      output_type=pytesseract.Output.DICT)
        words = []
        for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"],
                                          d["width"], d["height"]):
            if text.strip() and float(conf) >= 0:
                words.append(Word(text.strip(), (x / 2, y / 2, (x + w) / 2, (y + h) / 2),
                                  float(conf) / 100, "tesseract"))
        return words

    def readings(self, image):
        """Every reading, the leading one first. The largest size leads."""
        out = [self.read_once(image, s) for s in sorted(self.scales, reverse=True)]
        if self.tesseract:
            out.append(self.read_tesseract(image))
        return out

    def combine(self, readings):
        lead, *helpers = readings
        for helper in helpers:
            lead = merge(lead, helper, self.rules)
        return [replace(w, confidence=round(w.confidence, 4)) for w in lead
                if w.confidence >= self.rules.keep]

    def read(self, image):
        """The words in an RGB picture (a Pillow image or a uint8 array)."""
        image = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
        return self.combine(self.readings(image))
