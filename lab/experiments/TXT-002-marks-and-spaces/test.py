"""TXT-002: draws short sums, measures, blood groups and marks, and counts how many each of three recognisers reads wrong.

    python test.py FOLDER [--retrained MODEL] [--seed NUMBER]

It fails if the retrained one is worse than the one before in any of them, or if the score misses a planted mistake.
"""
import argparse
import importlib.util
import random
import sys
import urllib.request
from pathlib import Path

import rapidocr

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from textreader.recognizer import MODEL, Recognizer  # noqa: E402
from training.fonts import GROUPS, fetch  # noqa: E402

spec = importlib.util.spec_from_file_location("txt001", Path(__file__).resolve().parents[1] / "TXT-001-numbers-and-formulas" / "test.py")
first = importlib.util.module_from_spec(spec)
spec.loader.exec_module(first)

BEFORE = "https://raw.githubusercontent.com/gav4you/text-reader/c815004/textreader/models/latin.onnx"
LINES = {"signs": 500, "tight": 300, "litres": 300, "ones": 300, "letters O": 400, "spaces": 400, "marks": 800}
LIMITS = {"signs": 0.15, "tight": 0.1, "litres": 0.15, "ones": 0.1, "letters O": 0.15, "spaces": 0.05, "marks": 0.03}      # the prediction: the retrained one stays below these


def line(kind, r):
    n, m, x = r.randint(1, 40), r.randint(1, 40), r.choice("abnxy")
    if kind in ("signs", "tight"):
        text = r.choice([f"{n} + {m} = {n + m}", f"{n + m} - {m} = {n}", f"{n} x {m} = {n * m}", f"{x} = {n}", f"{x} + {n}", f"{x}2 + {n}{x} + {m} = 0", f"{n} / {m}", f"+ {n}", f"- {n}%"])
        return text if kind == "signs" else text.replace(" ", "")
    if kind == "litres":
        return r.choice([f"{n} l", f"{n % 10}.{m % 10} l", f"{n} l water", f"Milk {n % 4 + 1} l"])
    if kind == "ones":                                                                                # what a reader would break that takes every such stroke for litres
        return r.choice([f"{n} 1", f"{n} 1 {m}", f"Table {n} 1", f"{n % 10}.{m % 10} 1"])
    if kind == "letters O":
        return r.choice([f"TO {n}", f"GO {n}", f"PO {n}", f"FROM {m} TO {n}", "Blood O+", "Blood type O-", "Type O", f"O+ {n}"])
    if kind == "spaces":
        two = "".join(r.choice("ABDEFGHJLNPQRSTUWXYZ") for _ in range(2))
        return r.choice([f"{r.choice('BEGLMNSW')}{r.randint(1, 19)} {r.randint(1, 9)}{two}", f"SW{r.randint(1, 9)}A {r.randint(1, 9)}{two}", f"No. {n}", f"Rp. {n}", f"Page {n} of {m}", f"{n} of {m}"])
    return r.choice([f"{r.randint(1, 9)}.{r.randrange(100):02}", f"{r.randrange(24):02}:{r.randrange(60):02}:{r.randrange(60):02}", f"{n}{r.choice(',.')}{r.randrange(1000):03}", f"{r.choice([1, 3, 5])}/{r.choice([4, 8])}\"", f".{m % 9 + 1} mg", f"{n}\" x {m}\""])


def planted(kind, text, r):
    """The answer with one mistake in it, as a reader could make it."""
    if kind == "ones":
        return text.replace(" 1", " l", 1)
    if kind == "letters O":
        return text.replace("O", "0", 1)
    if kind == "litres":
        return text.replace(" l", " 1", 1)
    if kind == "tight":
        return text[:1] + " " + text[1:]
    if kind == "marks":
        at = next(i for i, c in enumerate(text) if c in ".,:/\"")
        return text[:at] + text[at + 1:]
    return text.replace(" ", "", 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--retrained", default=MODEL)
    p.add_argument("--seed", type=int, default=20270101)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    before = a.folder / "before-c815004.onnx"
    if not before.exists():
        before.write_bytes(urllib.request.urlopen(BEFORE, timeout=120).read())
    faces = [(a.folder / "test" / family / f"{weight}.woff2").read_bytes() for family in GROUPS["test"].split() for weight in fetch(family, "test", a.folder)["weights"][::3]]
    own = Path(rapidocr.__file__).parent / "models" / "PP-OCRv6_rec_small.onnx"
    retrained = Recognizer(a.retrained)
    readers = {"before": Recognizer(before), "retrained": retrained, "PP-OCRv6": Recognizer(own, charset=retrained.charset)}

    r = random.Random(a.seed)
    lines = [(kind, line(kind, r)) for kind, n in LINES.items() for _ in range(n)]
    crops = [first.picture([text], r.choice(faces), r) for _, text in lines]
    missed = [text for kind, text in lines if planted(kind, text, r) == text]
    print(f"{len(lines)} lines in {len(faces)} faces. The score missed {len(missed)} of {len(lines)} planted mistakes.\n")
    wrong = {}
    for name, reader in readers.items():
        read = [" ".join("".join(c[0] for c in chars).split()) for chars, _ in reader(crops)]
        for kind, count in LINES.items():
            bad = [(text, t) for (k, text), t in zip(lines, read) if k == kind and t != text]
            wrong[name, kind] = len(bad) / count
            spaces = sum(w.replace(" ", "") == t.replace(" ", "") for w, t in bad)
            print(f"{name:10} {kind:9} {len(bad):4} of {count} wrong, {spaces:3} of them only by a space. {bad[:4]}")
    over = [f"{kind} {wrong['retrained', kind]:.1%}" for kind in LINES if wrong["retrained", kind] >= LIMITS[kind]]
    print("\nThe prediction", f"was too hopeful: {', '.join(over)}." if over else "holds.")
    worse = [kind for kind in LINES if wrong["retrained", kind] > wrong["before", kind]]
    print("Worse than before:", ", ".join(worse) or "nothing.")
    sys.exit(bool(worse or missed))


if __name__ == "__main__":
    main()
