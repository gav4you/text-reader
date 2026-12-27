"""Puts the emojis that the emoji reader found among the words."""
from dataclasses import replace

STROKES = frozenset("➕➖➗✖✔❌❗❕❓❔〰➰")          # drawn like signs: where the line's reading has a sign, it stays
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


def place(words, found, word, is_emoji):
    """The words with the `found` emojis in the place of what was read there. An emoji only the line's reading has is kept."""
    signs = [w.box for w in words if len(w.text) == 1 and not w.text.isalnum() and not is_emoji(w.text)]
    found = [e for e in found if not (e.text in STROKES and any(_middle_in(b, e.box) for b in signs))]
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
        elif not any(_middle_in(w.box, e.box) and w.box[2] - w.box[0] < 1.2 * (e.box[2] - e.box[0]) for e in found):
            out.append(w)
    return out + join(found, word)
