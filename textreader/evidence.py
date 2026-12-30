"""Chooses between the readings of a word by how well each fits every picture of it.

A word is read up to four times: at two sizes, by one or two recognisers. Each
reading may be sure and still wrong. But a recogniser also tells how likely any
other text is on the same strip, so every text that was read is tried on all the
strips, and the one that fits them best together wins. What the recognisers often
confuse, and what the word list says, stays as the rules in reader.py left it.
"""
import re
import unicodedata
from dataclasses import dataclass, replace
from functools import cached_property

import cv2
import numpy as np

from .image import HEIGHT, MIN_WIDTH, STEP
from .spelling import NEVER, UNFIT, fit

LARGER = 2.0        # the larger recogniser's say, against 1 for the small one
WORST = 12.0        # one strip can't speak against a text more than this, in natural logs of chance
MARGIN = 6.0        # another text must fit this much better than the one it replaces
SURE = 0.5          # and have been read at least this surely once
OUTSIDE = 0.3       # how far a word may stick out of a strip, in line heights
FLOOR = 1e-5
MARK = re.compile(r"[-–−.,:'’]")
LOOKS = str.maketrans("@I|l“”‘’–−—", "aIII\"\"''---")     # what the recognisers take for each other, settled elsewhere
KINDS = "'‘’", "\"“”", "-–−—"        # which kind of mark it is, was settled for the page
INNER = re.compile(r"(?<=[A-Za-z])(?:[-.'’](?=[A-Za-z])|-$)")     # a mark inside a word, or a hyphen at its end


@dataclass(frozen=True)
class Strip:
    """One line as one recogniser saw it."""
    grid: tuple         # the classes with a chance worth keeping, and that chance at each step
    words: list         # (text, confidence, x0, x1), x as a share of the width
    back: np.ndarray    # the matrix from the crop to the page at this size
    size: tuple         # the crop's height and width
    scale: int
    larger: bool
    crop: np.ndarray = None

    @classmethod
    def of(cls, probs, *rest):
        kept = np.flatnonzero(probs.max(0) > 1e-4)
        return cls((kept, probs[:, kept]), *rest)

    def chances(self, x0, x1, classes):
        """Log chance of each class at each step between two places."""
        kept, probs = self.grid
        steps = max(MIN_WIDTH, HEIGHT * self.size[1] / self.size[0]) / STEP
        a = max(0, int(x0 * steps + 0.5))
        b = max(int(np.ceil(x1 * steps)), a + 1)
        full = np.full((len(probs[a:b]), classes), FLOOR)
        full[:, kept] = np.maximum(probs[a:b], FLOOR)
        return np.log(full)

    @cached_property
    def there(self):
        """The matrix from the page to the crop, and the box on the page around the crop."""
        return np.linalg.inv(self.back), self.box(0.0, 1.0)

    def place(self, box):
        """Where a box of the page lies on the strip: its ends and its middle height, as shares."""
        x0, y0, x1, y1 = (v * self.scale for v in box)
        middle = np.float32([[[x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]]])
        (a, c), (b, d) = cv2.perspectiveTransform(middle, self.there[0])[0]
        h, w = self.size
        return a / w, b / w, (c + d) / 2 / h

    def box(self, x0, x1):
        """The box on the page around a part of the strip."""
        h, w = self.size
        corners = np.float32([[[x0 * w, 0], [x1 * w, 0], [x1 * w, h], [x0 * w, h]]])
        p = cv2.perspectiveTransform(corners, self.back)[0] / self.scale
        return (*map(float, p.min(0)), *map(float, p.max(0)))

    def leaves_out(self, word, here, words):
        """Whether these words of the strip have fewer characters than a word of the page, and the strip has the missing ones in a
        word that lies mostly outside its box: "A B" for "AB1", where the strip has "A B 12". The 1 would be gone from the page,
        unless the page has that other word too: "SIMPLIFIED" for "SIMPLIFIEDT" loses nothing where "TAX" comes next."""
        x0, x1, _ = self.place(word.box)
        return sum(_letters(w[0]) for w in here) < _letters(word.text) and any(
            min(x1, w[3]) > max(x0, w[2]) and not self.stands(w, word, words) for w in self.words if w not in here)

    def stands(self, own, word, words):
        """Whether the page has a word of this strip on its own, beside the word given."""
        a, b = own[2:]
        return any(w is not word and _spelt(w.text) == _spelt(own[0]) and _inside(w.box, self.there[1])
                   and min(b, x1) - max(a, x0) > 0.5 * (b - a) for w in words for x0, x1, _ in [self.place(w.box)])

    def reading(self, box, text=""):
        """This strip's words at a box, and where the room for them starts and ends. None when it has none. Words that the box
        only touches count if the text there needs them: "9 R H E" for "9RHE" whose box starts too late."""
        if not _inside(box, self.there[1]):
            return None
        x0, x1, y = self.place(box)
        if not 0.15 < y < 0.85 or max(-x0, x1 - 1) * self.size[1] / self.size[0] > OUTSIDE:
            return None
        here = [w for w in self.words if min(x1, w[3]) - max(x0, w[2]) > 0.5 * min(w[3] - w[2], x1 - x0)]
        if not here:
            return None
        touched = [w for w in self.words if min(x1, w[3]) > max(x0, w[2])]
        if len(touched) > len(here) and _spelt(" ".join(w[0] for w in touched)) == _spelt(text):
            here = touched
        a, b = min(w[2] for w in here), max(w[3] for w in here)
        before = [w[3] for w in self.words if w not in here and w[3] <= a + 1e-6]
        after = [w[2] for w in self.words if w not in here and w[2] >= b - 1e-6]
        return here, (max(before) + a) / 2 if before else 0.0, (b + min(after)) / 2 if after else 1.0


def _inside(a, b):
    """Whether the middle of a box lies in another."""
    return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]


def _core(text):
    """A text without the marks at its ends."""
    return re.sub(r"^[\W_]+|[\W_]+$", "", text)


def _round(text):
    """A text with every o as a capital, and every zero too."""
    return text.translate(LOOKS).replace("0", "O").upper()


def _accents(text):
    """How many letters carry an accent or a stroke."""
    return sum(c in "øØłŁıđĐ" or len(unicodedata.normalize("NFD", c)) > 1 for c in text)


def _letters(text):
    """How many letters and digits a text has."""
    return sum(map(str.isalnum, text))


def _spelt(text):
    """Only the letters and digits of a text, with every zero as an O."""
    return "".join(filter(str.isalnum, _round(text)))


def twice(word, text, box, words):
    """Whether a longer text for a word also covers the edge of its neighbour: "86RWD" for the "6RWD" after "GT8"."""
    high = box[3] - box[1]
    return _letters(text) > _letters(word.text) and any(
        w is not word and min(box[2], w.box[2]) - max(box[0], w.box[0]) > 0.05 * high and min(box[3], w.box[3]) - max(box[1], w.box[1]) > 0.5 * high for w in words)


def in_marks_of(old, new):
    """A text with the apostrophes, quotes and dashes of the one it replaces: which kind they are was settled for the page."""
    for plain in "'\"-":
        kinds = [c for c in old if c.translate(LOOKS) == plain]
        if len(kinds) == sum(c.translate(LOOKS) == plain for c in new):
            kinds = iter(kinds)
            new = "".join(next(kinds) if c.translate(LOOKS) == plain else c for c in new)
    return new


def may_replace(old, new, listed):
    """Whether the fit may decide between two texts, or a rule has already done so better."""
    if not any(c.isalnum() for c in new) or old.translate(LOOKS) == new.translate(LOOKS):
        return False
    if old.count("0") != new.count("0") and _round(old) == _round(new):
        return False                                # an o and a zero look the same: "0x1ABE" and "FCO"
    if _core(new).lower() in UNFIT:
        return False
    if "@" in old and "@" not in new:
        return False
    if len(new) < len(old) and MARK.sub("", new) == MARK.sub("", old) and (
            _core(new) != _core(old) or old[0] in "-−" and new[0] != old[0] or old[-1] == "-"):
        return False                                # a blur hides a mark, it doesn't add one: "3.50", "-5", "un-kind", "9:42"
    if len(new) > len(old) and _core(new) == _core(old):
        return False                                # but it does leave specks at the ends
    if new[-1] in "'’" and old.startswith(new):
        return False                                # "that's" cut in two
    if len(new) == len(old) and _accents(new) < _accents(old) and not all(listed(w) for w in new.split()):
        return False                                # nor does it add an accent, unless the word is only listed without: "Łukasz", but not "mödern"
    if old.isalpha() and listed(old) is not False and old in new:
        return False                                # "Log in" and "Login"
    return not all(listed(w) for w in old.split()) or all(listed(w) for w in new.split())


def votes(word, words, strips, skip):
    """The strips that can speak about a word, each with its reading there."""
    seen = []
    for s in strips if not skip(word.text) else ():
        r = s.reading(word.box, word.text)
        if r is None or any(skip(w[0]) for w in r[0]):
            continue
        box = s.box(r[0][0][2], r[0][-1][3])
        if not any(w is not word and _inside(w.box, box) for w in words):     # else it read two of the words as one
            seen.append((s, r))
    return seen


def disputed(words, strips, skip=lambda text: False):
    """The strips only the small recogniser read, of the words that not all strips read alike."""
    read = {id(s.crop) for s in strips if s.larger}
    out = {}
    for word in words:
        seen = votes(word, words, strips, skip)
        if len({" ".join(w[0] for w in here).translate(LOOKS) for _, (here, _, _) in seen}) > 1:
            out.update((id(s.crop), s) for s, _ in seen if id(s.crop) not in read)
    return list(out.values())


def weigh(words, strips, charset, listed=lambda text: None, skip=lambda text: False):
    """The words, with those replaced for which another reading fits all the strips better.

    `skip` tells which texts, such as emojis, are left alone."""
    index = {c: i for i, c in enumerate(charset, 1)}
    kinds = [[index[c] for c in marks if c in index] for marks in KINDS]
    out = []
    for word in words:
        seen = votes(word, words, strips, skip)
        texts = {word.text: None}
        for s, (here, _, _) in seen:
            text, sure = " ".join(w[0] for w in here), min(w[1] for w in here)
            if (text != word.text and sure >= SURE and (text not in texts or sure > texts[text][0]) and may_replace(word.text, text, listed)
                    and not s.leaves_out(word, here, words) and not twice(word, text, s.box(here[0][2], here[-1][3]), words)):
                texts[text] = sure, s, here
        if len(texts) < 2 or not all(c in index for t in texts for c in t):
            out.append(word)
            continue
        total = np.zeros(len(texts))
        for s, (_, x0, x1) in seen:
            grid = s.chances(x0, x1, len(charset) + 1)
            for k in kinds:                         # so the plain mark of a misreading is no better than the typeset one of the word
                if k:
                    grid[:, k] = grid[:, k].max(1, keepdims=True)
            fits = np.array([fit(grid, [index[c] for c in t]) if len(grid) >= len(t) else NEVER for t in texts])
            total += (LARGER if s.larger else 1) * np.maximum(fits - fits.max(), -WORST)
        best = int(total.argmax())
        if total[best] <= total[0] + MARGIN:
            out.append(word)
            continue
        _, s, here = list(texts.values())[best]
        new = in_marks_of(word.text, list(texts)[best]).split(" ")
        out += [replace(word, text=t, box=s.box(w[2], w[3]), confidence=w[1], source=f"model@{s.scale}x") for t, w in zip(new, here)]
    return out
