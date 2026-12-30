"""Draws lines of amounts, dates and codes in ordinary typefaces, as screens and invoices show them.

    python -m training.amounts --lines 40000 --out work/amounts/lines.pkl

In many typefaces every digit is given the same width, so a 1 has a wide gap on
both sides, and a reader may take it for a space: "$11,840.00" becomes "$1
1,840.00". Here such numbers stand alone, side by side and beside words, so that
it learns which gaps are spaces. Formulas such as H2O teach it that a round sign
beside digits can be a letter, and codes such as F06 that it needn't be. The rows are what training.train reads.
"""
import argparse
import io
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import LATIN
from .fonts import load
from .print import PLAIN
from .words import Text, alike, dictionary

FORMULAS = """H2O H2O CO2 CO2 CO2 O2 O2 O3 N2O NO2 NO SO2 SO3 SO4 SpO2 SpO2 SaO2 PaO2 PaCO2 FiO2 VO2 PO2 pO2 pCO2 H2O2 HNO3 H2SO4 H3PO4 NaOH KOH Na2CO3 NaHCO3 CaCO3
    CaO MgO ZnO TiO2 SiO2 Al2O3 Fe2O3 Fe3O4 CuSO4 MgSO4 K2O P2O5 KNO3 NH4NO3 AgNO3 CH3OH C2H5OH C6H12O6 C12H22O11 CH3COOH KMnO4 Li2O LiCoO2 PbO2 MnO2 Cr2O3 BaSO4 CO2e
    HCO3 PO4 NOx COVID-19 ISO 9001 IPO 2021 O-ring O2 CO H2 N2 CH4 NH3 HCl AlCl3 NaCl CCl4""".split()          # an O among digits
SIGNS = ("$", "$", "$", "€", "€", "£", "£", "")


def amount(r):
    """A number as prices, totals and tables have it. Half begin with a 1, whose gaps are the widest."""
    n = int(r.choice(["1", "1", "1", "11", str(r.randint(2, 9)), str(r.randint(2, 9))]) + "".join(r.choice("01123456789") for _ in range(r.randint(0, 5))))
    sign, cents = r.choice(SIGNS), f"{r.randrange(100):02}"
    return r.choice([
        lambda: f"{sign}{n:,}.{cents}", lambda: f"{sign}{n:,}.{cents}", lambda: f"{sign}{n:,}.{cents}", lambda: f"{sign}{n:,}", lambda: f"{sign}{n}.{cents}", lambda: f"-{sign}{n:,}.{cents}", lambda: f"({sign}{n:,}.{cents})",
        lambda: f"{n:,}.{cents}".translate(str.maketrans(",.", ".,")) + r.choice(["", " €", "€"]), lambda: f"{sign}{n}", lambda: str(n), lambda: f"+{n % 1000}", lambda: f"{n % 1000}.{r.randrange(10)}%", lambda: f"{n % 100}%",
    ])()


def formula(r):
    """A capital O beside digits, alone or with what stands beside it in labels and reports."""
    f = r.choice(FORMULAS)
    return r.choice([lambda: f, lambda: f, lambda: f, lambda: f"{f} {r.randint(1, 100)}%", lambda: f"{f}: {r.randint(1, 999)}", lambda: f"{f} {r.choice(['sensor', 'level', 'emissions', 'max', 'tank', 'ppm', 'mg/L'])}",
                     lambda: f"{r.randint(2, 9)} {f}", lambda: f"({f})", lambda: f"{r.randint(1, 999)} {r.choice(['g', 'kg', 't', 'ppm'])} {f}", lambda: f"{f} + {r.choice(FORMULAS)}"])()


def place(r):
    """A short code with a zero, as rooms, shelves, seats and versions have. None that would be a formula with an O."""
    head, n = r.choice("ABCDEFGHIJKLMNPQRSTUVWXYZ"), r.randint(1, 9)
    code = r.choice([f"{head}0{n}", f"{head}0{n}", f"{head}0{n}", f"{head}{n}0", f"{head}00{n}", f"{head}0{n}{r.randrange(10)}", f"{head}{n}0{r.randrange(10)}", f"{head}-0{n}", f"{r.choice('ABCDEFGHKLMNPRSTVW')}{head}0{n}", f"0{n}{head}", f"{n}0{head}", f"{head}0", f"{head}0", f"{head}0"])
    if code.replace("0", "O") in FORMULAS:
        return place(r)
    return r.choice([lambda: code, lambda: code, lambda: f"{r.choice(['Room', 'Gate', 'Row', 'Unit', 'Level', 'Bay', 'Zone', 'Type', 'Page'])} {code}", lambda: f"{code} {r.randint(1, 99)}", lambda: f"{code}: {r.randint(1, 999)}", lambda: f"({code})", lambda: f"{code} {place(r)}"])()


def spaced(r):
    """What loses a space, a sign or a letter O between short numbers. Each also comes without its spaces, so that the picture decides."""
    n, m, k = (r.choice([r.randint(0, 12), r.randint(0, 99)]) for _ in range(3))
    x, sign, L = r.choice("abckmnxy"), r.choice("++--=/x×<>"), "ABCDEFGHJKLMNPQRSTUVWXYZ"      # noqa: N806
    out, inn = r.choice("ABCDEFGHKLMNPRSTW"), r.choice("ABDEFGHJLNPQRSTUWXYZ") + r.choice("ABDEFGHJLNPQRSTUWXYZ")
    line = r.choice([
        lambda: f"{n} {sign} {m}", lambda: f"{n} + {m} = {n + m}", lambda: f"{n + m} - {m} = {n}", lambda: f"{n} {r.choice('x×')} {m} = {n * m}", lambda: f"{x} = {n}", lambda: f"{x} + {n} = {m}", lambda: f"y = {n}{x} + {m}",
        lambda: f"{x}2 + {n}{x} + {m} = 0", lambda: f"{x} {sign} {n}", lambda: f"+ {n}", lambda: f"- {n}%", lambda: f"No. {n}", lambda: f"{n} / {m}", lambda: f"{n} of {m}", lambda: f"Rp. {n}",
        lambda: f"{out}{r.choice(['', r.choice(L)])}{r.randint(1, 20)} {r.randint(1, 9)}{inn}", lambda: f"{out}{r.randint(1, 9)}{r.choice(L)} {r.randint(1, 9)}{inn}", lambda: f"{out}{r.randint(0, 9)}{r.choice(L)} {r.randint(0, 9)}{r.choice(L)}{r.randint(0, 9)}",
        lambda: f"{n} l", lambda: f"{n} l", lambda: f"{n}.{r.randrange(10)} l", lambda: f"{n % 10}.{r.randrange(10)} l", lambda: f"0.{r.randint(1, 9)} l", lambda: f"{n} 1", lambda: f"{n} 1 {m}", lambda: f"{n % 10}.{r.randrange(10)} 1", lambda: f".{r.randint(1, 9)} {r.choice(['mg', 'ml', 'g'])}", lambda: f"{n} {r.randint(1, 7)}/{r.choice([2, 4, 8])}\"", lambda: f"{r.randint(1, 7)}/{r.choice([2, 4, 8])}\"", lambda: f"{n}\" x {m}\"",
        lambda: f"{r.choice(['TO', 'GO', 'NO', 'PO', 'NO.', 'P.O.', 'TOO', 'INTO'])} {n}", lambda: f"{r.choice(['A', 'B', 'AB', 'O'])}{r.choice('+-')}", lambda: f"{r.choice(['Blood', 'Type', 'Group'])} {r.choice(['O+', 'O-', 'O', 'AB+'])}",
        lambda: f"{r.randrange(24):02}:{r.randrange(60):02}:{r.randrange(60):02}", lambda: f"{r.randint(1, 9)}.{r.randrange(100):02}", lambda: f"{r.randint(1, 99)}{r.choice(',.')}{r.choice(['000', '500', f'{r.randrange(1000):03}'])}",
    ])()
    return line.replace(" ", "") if r.random() < 0.3 else line


def whole(r, text):
    """What has no space in it, although it looks as if two could stand there: without these a reader that learned from spaced() cuts "v1.22.4" after the 1."""
    d = lambda n: "".join(r.choice("01123456789") for _ in range(n))                               # noqa: E731
    c = lambda n: "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ11234567890") for _ in range(n))         # noqa: E731
    return r.choice([text.coded, text.coded, lambda: f"v{r.randint(0, 12)}.{r.randrange(40)}.{r.randrange(40)}", lambda: f"{c(4)}-{c(4)}", lambda: c(r.randint(5, 9)), lambda: f"{c(3)}-{d(4)}", lambda: f"{r.randint(1, 31):02}/{r.choice(['10', '11', '12', '01'])}/{r.randint(1990, 2035)}",
                     lambda: f"INV-{r.randint(2010, 2035)}-{d(5)}", lambda: f"{d(3)}x{d(3)}", lambda: spaced(r).replace(" ", "")])()


def other(r, text):
    d = lambda n: "".join(r.choice("01123456789") for _ in range(n))                               # noqa: E731
    return r.choice([
        lambda: f"{r.randint(1, 31):02}/{r.randint(1, 12):02}/{r.randint(1990, 2035)}", lambda: f"{r.randint(1990, 2035)}-{r.randint(1, 12):02}-{r.randint(1, 31):02}", lambda: f"{r.randint(1, 31)}.{r.randint(1, 12)}.{r.randint(1990, 2035)}",
        lambda: f"{r.randrange(24)}:{r.randrange(60):02}", lambda: f"0x{r.randrange(16 ** 4):04X}", lambda: f"#{d(r.randint(1, 7))}", lambda: f"{d(3)}-{d(3)}-{d(4)}", lambda: d(r.randint(1, 12)),
        lambda: alike(r), lambda: formula(r), lambda: formula(r), lambda: place(r), lambda: place(r), lambda: place(r), text.word, text.word, text.coded,
    ])()


def drawn(pieces, face, r):
    """The pieces on one line, with an ordinary space or a column's gap between them: (picture, box, text)."""
    size = r.choice([12, 13, 14, 15, 16, 18, 20, 24, 28])
    zoom = r.choice([1, 3])                                  # drawn large and made smaller letters fall between pixels, as in browsers. Else on whole ones, which leaves uneven gaps
    font = ImageFont.truetype(io.BytesIO(face), size * zoom)
    up, down = font.getmetrics()
    cell = max(font.getlength(c) for c in "0123456789") if r.random() < 0.5 else 0           # every digit as wide as the widest
    spread = r.choice([0, 0, 0, r.uniform(-0.02, 0.05)]) * size * zoom
    at, x = [], size * zoom
    for i, piece in enumerate(pieces):
        if i:
            x += font.getlength(" ") if r.random() < 0.6 else r.uniform(0.35, 2.5) * size * zoom
        if not cell and not spread:
            at.append((x, piece))
            x += font.getlength(piece)
            continue
        for c in piece:
            wide = cell if cell and c.isdigit() else font.getlength(c)
            at.append((x + (wide - font.getlength(c)) / 2, c))
            x += wide + spread
    img = Image.new("L", (round(x + size * zoom), up + down + size * zoom))
    draw = ImageDraw.Draw(img)
    for x, part in at:
        draw.text((x, size * zoom / 2), part, 255, font)
    ink = cv2.resize(np.asarray(img, np.float32) / 255, None, fx=1 / zoom, fy=1 / zoom, interpolation=cv2.INTER_AREA) if zoom > 1 else np.asarray(img, np.float32) / 255
    seen = np.argwhere(ink > 0.2)
    if not len(seen):
        return None
    dark = r.random() < 0.3
    paper, letters = [np.float32([r.uniform(*span) for _ in range(3)]) for span in (((5, 60), (170, 255)) if dark else ((225, 255), (0, 130)))]
    picture = paper + (letters - paper) * ink[..., None]
    top = size / 2
    box = (int(seen[:, 1].min()), round(top + 0.12 * up / zoom), int(seen[:, 1].max()) + 1, round(top + (up + 0.6 * down) / zoom))
    return np.clip(picture, 0, 255).astype(np.uint8), box, " ".join(pieces)


def some(job):
    count, seed, fonts, group = job
    r = random.Random(seed)
    text = Text(dictionary(held=group != "train"), LATIN, seed=seed)
    faces = [Path(fonts) / group / f["family"] / f"{w}.woff2" for f in load(fonts, group) for w in f["weights"]]
    faces, out = [f for f in faces if f.exists()], []
    while len(out) < count:
        pieces = [r.choices([amount, spaced, lambda r: other(r, text), lambda r: whole(r, text)], [40, 20, 20, 20])[0](r) for _ in range(r.choice([1, 1, 2, 2, 2, 3, 4]))]
        line = " ".join(pieces)
        if len(line) > 48 or not PLAIN.issuperset(line):
            continue
        made = drawn(pieces, r.choice(faces).read_bytes(), r)
        if made:
            out.append((cv2.imencode(".jpg", made[0], [cv2.IMWRITE_JPEG_QUALITY, r.randint(75, 98)])[1].tobytes(), *made[1:]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines", type=int, default=40000)
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--group", default="train")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(min(500, a.lines - n), a.seed * 100_003 + n, a.fonts, a.group) for n in range(0, a.lines, 500)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [row for part in pool.map(some, jobs) for row in part]
    a.out.write_bytes(pickle.dumps(rows))
    print(f"{len(rows)} lines in {a.out}")


if __name__ == "__main__":
    main()
