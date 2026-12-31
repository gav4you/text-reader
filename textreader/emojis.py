"""Puts the emojis that the emoji reader found among the words."""
import unicodedata
from dataclasses import replace

import numpy as np

from emojireader.reader import EMOJIS

STROKES = frozenset("➕➖➗✖✔❌❗❕❓❔〰➰🟰")          # drawn like signs: where the line's reading has a sign, it stays
TYPED = {"❓": "?", "❔": "?", "❗": "!", "❕": "!"}     # what the line's reading takes for an emoji beside one, as in "🎉?"
BUTTONS = frozenset("⚪⭕🔲\ufe0f")                    # what the line's reading makes of empty buttons to choose from
DRAWN = 0.9          # so they must be named this surely
CLEAR = 0.8          # a word with letters read at least this surely is not taken for an emoji, nor is one with a digit or a single sign. The scraps
                     # of emojis that read as a number are less sure than this
SURER = 0.95         # unless it has letters only and the emoji is at least this sure
SHAPES = frozenset("🔴🟠🟡🟢🔵🟣🟤⚫⚪🟥🟧🟨🟩🟦🟪🟫⬛⬜◼◻◾◽▪▫🔶🔷🔸🔹🔺🔻⭕🔘")      # a number may be written on one, so it stays, however unsure
SHOWS = {"🔜": "soon", "🔚": "end", "🔙": "back", "🔛": "on", "🔝": "top", "🆗": "ok", "🆕": "new", "🆓": "free", "🆒": "cool", "🆙": "up", "🆖": "ng", "🆘": "sos",
         "🆔": "id", "🆚": "vs", "🅰": "a", "🅱": "b", "🆎": "ab", "🅾": "o", "🅿": "p", "Ⓜ": "m", "🏧": "atm", "🚾": "wc", "🔤": "abc", "🔡": "abcd", "🔠": "abcd",
         "💤": "zz"}
# What is written on an emoji: there, the same word speaks for it, not against. 💯 and 🔢 are left out: a number read clearly stays, whatever it is on.
CAPTION = 0.35       # a caption is lower than this share of the emoji's height
APART = 0.2          # emojis side by side are one word unless this share of their height lies between them. Styles differ: 0.1 suits
                     # Twemoji and 0.27 OpenMoji, and this errs least over nine of them


def _amount(text):
    """Whether it has a digit, a percent sign or a sign for money."""
    return any(c.isnumeric() or c == "%" or unicodedata.category(c) == "Sc" for c in text)


def _middle_in(a, b):
    return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]


def join(found, word):
    """Emojis that touch as one word, as in "🎉🎉". `word(text, box, confidence)` makes a word."""
    rows = []
    for e in sorted(found, key=lambda e: e.box[0]):
        for row in rows:
            a, h = row[-1].box, max(row[-1].box[3] - row[-1].box[1], e.box[3] - e.box[1])
            if -0.5 * h < e.box[0] - a[2] < APART * h and abs(a[1] + a[3] - e.box[1] - e.box[3]) < 0.5 * h:
                row.append(e)
                break
        else:
            rows.append([e])
    return [word("".join(e.text for e in row), (min(e.box[0] for e in row), min(e.box[1] for e in row), max(e.box[2] for e in row),
                                                 max(e.box[3] for e in row)), min(e.confidence for e in row)) for row in rows]


def _typed(w, found):
    """A word with ❔ and the like as typed signs, except those that were found in the picture too."""
    step, text = (w.box[2] - w.box[0]) / len(w.text), ""
    for i, c in enumerate(w.text):
        box = (w.box[0] + i * step, w.box[1], w.box[0] + (i + 1) * step, w.box[3])
        text += c if c not in TYPED or any(
            e.text in TYPED and (_middle_in(box, e.box) or _middle_in(e.box, box)) for e in found) else TYPED[c]
    return w if text == w.text else replace(w, text=text)


def _within(words, found, is_emoji):
    """The words that hold an emoji beside other characters, as in "🎉!", with the found names in them; what is left of `found`.
    Each found emoji names the one nearest to it and leaves the others as they were read."""
    out = []
    for w in words:
        shares = np.cumsum([0] + [2 if is_emoji(c) else 1 for c in w.text])         # an emoji is about twice as wide as a sign
        edges = w.box[0] + shares / shares[-1] * (w.box[2] - w.box[0])
        there = {i: (edges[i], w.box[1], edges[i + 1], w.box[3]) for i, c in enumerate(w.text) if is_emoji(c)}
        if there and len(there) < len(w.text):
            text = list(w.text)
            near = [(abs(b[0] + b[2] - e.box[0] - e.box[2]) / 2, i, k) for i, b in there.items() for k, e in enumerate(found)
                    if _middle_in(e.box, w.box) or _middle_in(b, e.box)]
            named, used = set(), set()
            for far, i, k in sorted(near):
                if i not in named and k not in used and far < found[k].box[3] - found[k].box[1]:
                    named.add(i)
                    used.add(k)
                    text[i] = found[k].text
            more = (w.box[3] - w.box[1]) / 3
            whole = (w.box[0] - more, w.box[1], w.box[2] + more, w.box[3])
            used |= {k for k, e in enumerate(found) if e.text in STROKES and _middle_in(e.box, whole)}      # the "!" itself
            w, found = replace(w, text="".join(text)), [e for k, e in enumerate(found) if k not in used]
        out.append(w)
    return out, found


def place(words, found, word, is_emoji):
    """The words with the `found` emojis in the place of what was read there. An emoji only the line's reading has is kept
    unless it looks like an empty button, and so are signs, words and numbers that were read clearly, and any number on a plain shape: then it is the emoji
    that goes. One that the finder hardly noticed also gives way to a word read less clearly."""
    def read(w):
        return not any(map(is_emoji, w.text)) and (w.confidence >= CLEAR or _amount(w.text) or any(map(str.isalnum, w.text)))

    def shows(w, e):
        """Whether the word is what this emoji, surely named, has written on it."""
        return e.confidence >= DRAWN and w.text.lower() == SHOWS.get(e.text)

    def caption(w, e):
        """Whether it is a clear small word at the upper or lower end of a large emoji. The box of such an emoji reaches over its caption: both stay."""
        high, tall = w.box[3] - w.box[1], e.box[3] - e.box[1]
        off = abs(w.box[1] + w.box[3] - e.box[1] - e.box[3]) / 2
        return w.confidence >= CLEAR and (len(w.text) > 1 or _amount(w.text)) and high < CAPTION * tall and off > tall / 4 and not shows(w, e) and not any(map(is_emoji, w.text))

    def near(w, e):
        return _middle_in(w.box, e.box) or _middle_in(e.box, w.box)

    def mark(e):
        """Whether a found ❔ is one: nothing else was read there, or the line's reading has such an emoji there too."""
        there = [w for w in words if near(w, e)]
        if not there and not e.faint:
            return True
        return e.confidence >= DRAWN and (not e.faint or all(any(c in TYPED for c in w.text) for w in there))
    words = [w for w in words if not (w.text and BUTTONS.issuperset(w.text) and w.confidence < CLEAR and not any(near(w, e) for e in found))]
    found = [e for e in found if not (e.faint and any(read(w) and near(w, e) and not shows(w, e) and not caption(w, e) for w in words))]
    found = [e for e in found if e.text not in TYPED or mark(e)]
    words, found = _within([_typed(w, found) if any(is_emoji(c) and c not in TYPED for c in w.text) else w for w in words], found, is_emoji)

    def stays(w, e):
        if caption(w, e):
            return False
        large = w.box[3] - w.box[1] >= (e.box[3] - e.box[1]) / 2           # a smaller "sign" is a piece of the emoji's drawing
        if len(w.text) == 1 and w.confidence >= CLEAR and w.text not in EMOJIS and not w.text.isalnum() and large and _middle_in(w.box, e.box):
            return True                                                   # also a sign such as ◆, which is_emoji takes for one
        if any(map(is_emoji, w.text)) or not _middle_in(w.box, e.box):
            return False
        if _amount(w.text):
            return w.confidence >= CLEAR or e.text in SHAPES
        if any(c.isalnum() for c in w.text):
            return w.confidence >= CLEAR and e.confidence < SURER and not shows(w, e)
        return len(w.text) == 1 and e.text in STROKES

    def part(w, e):
        """Whether it is likely a sign in a word that was read clearly, as in "3+4=7"."""
        return (e.text in STROKES and e.confidence < DRAWN and _middle_in(e.box, w.box) and w.confidence >= CLEAR and len(w.text) > 1
                and not any(map(is_emoji, w.text)))
    found = [e for e in found if not any(stays(w, e) or part(w, e) for w in words)]
    out = []
    for w in words:
        if all(map(is_emoji, w.text)):
            x0, y0, x1, y1 = w.box
            step = (x1 - x0) / len(w.text)
            slots = [(c, (x0 + i * step, y0, x0 + (i + 1) * step, y1)) for i, c in enumerate(w.text)]
            left = [(c, b) for c, b in slots if not any(_middle_in(b, e.box) or _middle_in(e.box, b) for e in found)]
            if len(left) == len(slots):
                out.append(w)
            else:
                out += [replace(w, text=c, box=b) for c, b in left]
        elif any(map(is_emoji, w.text)) or not any(_middle_in(w.box, e.box) and not caption(w, e) and w.box[2] - w.box[0] < 1.2 * (e.box[2] - e.box[0]) for e in found):
            out.append(w)
    return out + join(found, word)
