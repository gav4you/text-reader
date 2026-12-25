"""Word scores against known answers."""
from training.charset import EMOJI

_EMOJI = set(EMOJI)


def clean(text):
    """Without what can't be seen: which kind of emoji sign it is, and whether "..." is one character or three."""
    return text.replace("\ufe0f", "").replace("\ufe0e", "").replace("…", "...").strip()


def centre_in(a, b, pad=2):
    x, y = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad


def same_place(a, b):
    return centre_in(a, b) or centre_in(b, a)


def kind_of(word):
    return "emoji" if any(c in _EMOJI for c in word["text"]) else "photo" if word["kind"] == "photo" else "text"


def score(page, words):
    """Counts for one page. `words` are (text, box) pairs from a reader.

    A true word is right when a word with exactly the same text sits in its
    place. An icon is misread when a letter or digit is reported inside it.
    Junk is any reported word that matches no true word in its place."""
    truth = [(clean(w["text"]), w["box"], kind_of(w)) for w in page["words"]]
    found = [(clean(t), b) for t, b in words if clean(t)]
    out = {f"{k}_{x}": 0 for k in ("text", "photo", "emoji") for x in ("words", "right")}
    for t, b, k in truth:
        out[f"{k}_words"] += 1
        out[f"{k}_right"] += any(t == f and same_place(b, fb) for f, fb in found)
    out["found"] = len(found)
    out["junk"] = sum(not any(f == t and same_place(b, fb) for t, b, _ in truth) for f, fb in found)
    out["icons"] = len(page["icons"])
    out["icons_misread"] = sum(any(any(c.isascii() and c.isalnum() for c in f) and centre_in(fb, i, 0) and fb[2] - fb[0] < 2 * (i[2] - i[0])
                                   for f, fb in found) for i in page["icons"])
    return out


def total(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]}
