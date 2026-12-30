"""TXT-001: draws lines of amounts, formulas and codes, and counts how many each of three recognisers reads wrong.

    python test.py FOLDER [--retrained MODEL] [--seed NUMBER] [--margin SHARE]

It fails if the retrained one is worse than the one before in any of them or than when it was recorded, or if the score misses a planted mistake.
"""
import argparse
import io
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
import rapidocr
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from textreader.recognizer import MODEL, Recognizer  # noqa: E402
from training.fonts import GROUPS, fetch  # noqa: E402

BEFORE = "https://raw.githubusercontent.com/gav4you/text-reader/f9db078/textreader/models/latin.onnx"
KNOWN = "H2O CO2 O2 SO2 NO2 N2O H2SO4 HNO3 CaCO3 Fe2O3 Al2O3 SiO2 TiO2 C6H12O6 H2O2 SpO2 NaOH CuSO4 K2O VO2".split()       # in the training text as well
NEW = "N2O5 Sb2O3 Co3O4 Ga2O3 Rb2O V2O5 WO3 CeO2 Na2SO4 C8H10N4O2".split()                                                # not in it
LIMITS = {"amounts": 0.02, "formulas": 0.15, "zeros": 0.05}                      # the prediction: the retrained one stays below these

KEPT = {"amounts": 0.02, "formulas": 0.16, "zeros": 0.12}                         # a little above the third run: a later model may not be worse


def amount(r):
    n = r.randint(1, 10 ** r.randint(1, 6))
    return r.choice(["$", "€", "£", ""]) + r.choice([f"{n:,}.{r.randrange(100):02}", f"{n:,}.{r.randrange(100):02}", f"{n:,}", f"{n}"])


def line(kind, r):
    if kind == "amounts":
        return [amount(r) for _ in range(r.choice([1, 2, 3]))]
    if kind == "formulas":
        f = r.choice(r.choice([KNOWN, KNOWN, NEW]))
        return r.choice([[f], [f, r.choice(["level", "sensor", "filter"])], [r.choice(["Water", "Total"]), f], [f, f"{r.randint(1, 99)}%"]])
    code = r.choice("ABCDEFHKLMNPRSTX") + r.choice(["0", f"0{r.randint(1, 9)}", f"{r.randint(1, 9)}0"])
    return r.choice([[code], ["Room", code], [code, str(r.randint(1, 99))]])


def picture(words, face, r, margin=None):
    size = r.choice([13, 14, 15, 16, 18, 20, 24])
    font = ImageFont.truetype(io.BytesIO(face), size)
    gaps = [r.choice([font.getlength(" "), 0.6 * size, 2 * size]) for _ in words]
    width = sum(font.getlength(w) for w in words) + sum(gaps)
    ink, paper = r.choice([("#111111", "#ffffff"), ("#555555", "#ffffff"), ("#e8e8e8", "#1c1c28"), ("#1a3c8a", "#eef3ff")])
    img = Image.new("RGB", (int(width) + 2 * size, 3 * size), paper)
    x = left = size
    for w, gap in zip(words, gaps):
        ImageDraw.Draw(img).text((x, size), w, ink, font)
        end = x + font.getlength(w)
        x = end + gap
    top, bottom = size + 0.1 * size, size + 1.35 * size
    pad = (r.uniform(0.05, 0.3) if margin is None else margin) * size                     # what the reader's line finder leaves around a line
    return np.ascontiguousarray(np.asarray(img)[int(top - pad):int(bottom + pad), int(left - pad):int(end + pad) + 1])


def planted(kind, words, r):
    """The answer with one mistake in it, as a reader could make it."""
    words = list(words)
    i = next(i for i, w in enumerate(words) if (kind == "formulas" and "O" in w) or (kind != "formulas" and any(c.isdigit() for c in w)))
    if kind == "formulas":
        words[i] = words[i].replace("O", "0", 1)
    elif kind == "zeros" or r.random() < 0.5:
        at = next(k for k, c in enumerate(words[i]) if c.isdigit())
        words[i] = words[i][:at] + str((int(words[i][at]) + 1) % 10) + words[i][at + 1:]
    elif len(words) > 1:
        words[:2] = [words[0] + words[1]]
    else:
        at = next(k for k, c in enumerate(words[i]) if c.isdigit()) + 1
        words[i] = words[i][:at] + " " + words[i][at:] if at < len(words[i]) else words[i] + "0"
    return " ".join(words)


def right(words, read):
    return read.split() == list(words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--retrained", default=MODEL)
    p.add_argument("--seed", type=int, default=20261231, help="the first run had 20261229, the second 20261230")
    p.add_argument("--margin", type=float, help="around a line, as a share of its size. The first two runs had 0.05. Left out, every line has another one")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    before = a.folder / "before.onnx"
    if not before.exists():
        before.write_bytes(urllib.request.urlopen(BEFORE, timeout=120).read())
    faces = []
    for family in GROUPS["test"].split():
        for weight in fetch(family, "test", a.folder)["weights"][::3]:
            faces.append((a.folder / "test" / family / f"{weight}.woff2").read_bytes())
    own = Path(rapidocr.__file__).parent / "models" / "PP-OCRv6_rec_small.onnx"
    retrained = Recognizer(a.retrained)
    readers = {"before": Recognizer(before), "retrained": retrained, "PP-OCRv6": Recognizer(own, charset=retrained.charset)}

    r = random.Random(a.seed)
    lines = [(kind, line(kind, r)) for kind, n in (("amounts", 2000), ("formulas", 600), ("zeros", 400)) for _ in range(n)]
    crops = [picture(words, r.choice(faces), r, a.margin) for _, words in lines]
    missed = [words for kind, words in lines if right(words, planted(kind, words, r))]
    print(f"{len(lines)} lines in {len(faces)} faces. The score missed {len(missed)} of {len(lines)} planted mistakes.\n")
    wrong, broken = {}, {}
    for name, reader in readers.items():
        read = ["".join(c[0] for c in chars) for chars, _ in reader(crops)]
        for kind in LIMITS:
            mine = [(w, t) for (k, w), t in zip(lines, read) if k == kind]
            bad = [(" ".join(w), " ".join(t.split())) for w, t in mine if not right(w, t)]
            wrong[name, kind] = len(bad) / len(mine)
            broken[name, kind] = sum(w.replace(" ", "") == t.replace(" ", "") for w, t in bad)
            print(f"{name:10} {kind:9} {len(bad):4} of {len(mine)} wrong, {broken[name, kind]:3} of them only cut or joined. {bad[:4]}")
            if kind == "formulas":
                print(" " * 21 + "not in the training text:", sum(any(x in NEW for x in w) and not right(w, t) for w, t in mine), "of", sum(any(x in NEW for x in w) for w, _ in mine))
    over = [f"{kind} {wrong['retrained', kind]:.1%}" for kind in LIMITS if wrong["retrained", kind] >= LIMITS[kind]]
    print("\nThe prediction", f"was too hopeful: {', '.join(over)}." if over else "holds.")
    worse = [kind for kind in LIMITS if wrong["retrained", kind] > wrong["before", kind]]
    if broken["retrained", "amounts"] > broken["before", "amounts"]:
        worse.append("cut or joined amounts")
    print("Worse than before:", ", ".join(worse) or "nothing.")
    lost = [kind for kind in KEPT if wrong["retrained", kind] > KEPT[kind]]
    print("Worse than when it was recorded:", ", ".join(lost) or "nothing.")
    sys.exit(bool(worse or lost or missed))


if __name__ == "__main__":
    main()
