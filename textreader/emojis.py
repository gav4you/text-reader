"""Puts the emojis that the emoji reader found among the words."""
from dataclasses import replace

STROKES = frozenset("➕➖➗✖✔❌❗❕❓❔〰➰")          # drawn like signs: where the line's reading has a sign, it stays
CLEAR = 0.8          # a word with letters or digits read at least this surely is not taken for an emoji
SURER = 0.95         # unless it has no digit and the emoji is at least this sure, as with 🔙, which reads BACK
APART = 0.2          # emojis side by side are one word unless this share of their height lies between them. Styles differ: 0.1 suits
                     # Twemoji and 0.27 OpenMoji, and this errs least over nine of them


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


def _within(words, found, is_emoji):
    """The words that hold an emoji beside other characters, as in "🎉!", with the found names in them; what is left of `found`."""
    out = []
    for w in words:
        there = [i for i, c in enumerate(w.text) if is_emoji(c)]
        text, wide = list(w.text), (w.box[2] - w.box[0]) / len(w.text)
        spots = [(w.box[0] + i * wide, w.box[1], w.box[0] + (i + 1) * wide, w.box[3]) for i in there]
        inside = sorted((e for e in found if _middle_in(e.box, w.box) or any(_middle_in(b, e.box) for b in spots)), key=lambda e: e.box[0])
        if there and inside and len(there) < len(text):
            if len(inside) != len(there):               # each to the nearest
                nearest = {i: min(inside, key=lambda e, i=i: abs((e.box[0] + e.box[2]) / 2 - w.box[0] - (i + 0.5) * wide)) for i in there}
            else:
                nearest = dict(zip(there, inside))
            for i, e in nearest.items():
                text[i] = e.text
            w, found = replace(w, text="".join(text)), [e for e in found if e not in inside]
        out.append(w)
    return out, found


def place(words, found, word, is_emoji):
    """The words with the `found` emojis in the place of what was read there. An emoji only the line's reading has is kept,
    and so is a sign, and a word with letters or digits that was read clearly: then it is the emoji that goes."""
    words, found = _within(words, found, is_emoji)

    def stays(w, e):
        if any(map(is_emoji, w.text)) or not _middle_in(w.box, e.box):
            return False
        if any(c.isalnum() for c in w.text):
            return w.confidence >= CLEAR and (any(c.isdigit() for c in w.text) or e.confidence < SURER)
        return len(w.text) == 1 and e.text in STROKES
    found = [e for e in found if not any(stays(w, e) for w in words)]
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
        elif any(map(is_emoji, w.text)) or not any(_middle_in(w.box, e.box) and w.box[2] - w.box[0] < 1.2 * (e.box[2] - e.box[0]) for e in found):
            out.append(w)
    return out + join(found, word)
