"""Pages of names, foreign words, prices, numbers, codes, e-mail and web addresses, which no word list helps with.

    python -m benchmark.codes --first 0 --count 25 --out work/bench/codes.pkl

Needs the fonts Inter, DejaVu, Carlito, Caladea and FreeFont, which most Linux systems package. The same fonts
and page number give the same page. Pages 0 to 24 are for practice; 100 to 115 and 200 to 215 have been scored.
"""
import argparse
import os
import pickle
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ["Inter-Regular.otf", "DejaVuSans.ttf", "Carlito-Regular.ttf", "Caladea-Regular.ttf", "DejaVuSansMono.ttf", "FreeSerif.ttf", "Inter-Medium.otf", "FreeSans.ttf"]


def files():
    """Every installed font file by its name."""
    found = subprocess.run(["fc-list", ":", "file"], capture_output=True, text=True, check=True).stdout.splitlines()
    return {os.path.basename(f.split(":")[0]): f.split(":")[0] for f in found}


NAMES = """Kowalczyk Nguyen Okonkwo Bjørnsen Müller Çelik Øystein Siobhan Aoife Nakamura Wojciech Szymański Dvořák Þórsson Åkesson Ibáñez Gonçalves
    Jovanović Xiaoling Mbeki Ruairí Zoë Anaïs Søren Günther Björk Łukasz Ştefan Yıldız Agnieszka Haaland Ødegaard Lindström Väisänen
    Papadopoulos Oyelaran Tshabalala Quispe Macnamara Fitzwilliam Vukašin Hrvoje Ingrid Thandiwe Chidi Leclerc Verstappen Räikkönen Ikea
    Lidl Nvidia Qantas Zalando Spotify Klarna Xero Asana Trello Figma Vercel Grafana Twilio Okta Wix Hulu Etsy Uber Lyft""".split()
FOREIGN = """straße größer fünf über Mädchen Gemütlichkeit crème brûlée garçon français être naïve señor mañana corazón niño búsqueda smørbrød kjøkken
    blåbær sjø fjell ærlig żółć gęś łódź częstochowa ciężki açúcar coração pão não você hôtel château œuvre voilà déjà noël jalapeño piñata
    vingt quatre zwölf dreißig keine nicht schön tschüss siedem dziękuję gracias bitte merci obrigado takk hvordan""".split()


def price(r): return r.choice(["$", "€", "£", "$", ""]) + f"{r.randint(1, 99999) / r.choice([1, 100]):,.2f}"


def number(r): return r.choice([f"{r.randint(100, 9999999):,}", f"{r.random() * 100:.{r.randint(1, 4)}f}", str(r.randint(10,
        99999)), f"{r.randint(1, 99)}.{r.randint(0, 9)}%", f"-{r.randint(1, 999)}", f"({r.randint(1, 99)})", f"{r.randint(1, 12)}:{r.randint(10, 59)}",
        f"20{r.randint(10, 26)}-{r.randint(1, 12):02}-{r.randint(1, 28):02}", f"{r.randint(1, 28):02}/{r.randint(1, 12):02}/20{r.randint(10, 26)}",
        f"+{r.randint(1, 99)}", f"{r.randint(1, 999)}x{r.randint(1, 999)}"])


def code(r):
    A = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    return r.choice(["".join(r.choice(A) for _ in range(r.randint(5, 9))), "SKU-" + str(r.randint(10000, 99999)),
        "".join(r.choice(A) for _ in range(4)) + "-" + "".join(r.choice(A) for _ in range(4)), "".join(r.choice("0123456789abcdef") for _ in range(8)),
        f"INV-{r.randint(2019, 2026)}-{r.randint(1, 99999):05}", f"v{r.randint(0, 9)}.{r.randint(0, 30)}.{r.randint(0, 30)}",
        "#" + str(r.randint(100, 99999)), r.choice("ptvxrnqkR") + "0", f"{r.choice('ABCDEFGH')}{r.randint(1, 99)}",
        f"0x{r.randint(0, 65535):04X}"])


def mail(r): return f"{r.choice(NAMES).lower().encode('ascii', 'ignore').decode() or 'kim'}{r.choice(['.', '_', ''])}{r.choice(['li', 'ray', 'smith', 'j', 'k2', '88'])}@{r.choice(['pikes', 'acme', 'northwind', 'uio', 'mit', 'proton', 'fastmail'])}.{r.choice(['org', 'com', 'net', 'edu', 'no', 'io', 'co.uk', 'de'])}"


def url(r): return r.choice(["https://", "www.", "", "http://"]) + r.choice(["example", "github", "docs.python",
        "nrk", "arxiv", "bit", "t"]) + "." + r.choice(["org", "com", "no", "ly", "co", "io"]) + r.choice(["", "/" + "".join(r.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(r.randint(3,
        8))), "/docs/v" + str(r.randint(1, 9)), "/abs/" + f"{r.randint(1000, 2612)}.{r.randint(10000, 99999)}"])


KINDS = {"name": lambda r: r.choice(NAMES), "foreign": lambda r: r.choice(FOREIGN), "price": price, "number": number, "code": code, "mail": mail, "url": url}


def page(seed):
    """A picture and its words with their places."""
    r = random.Random(seed)
    f = ImageFont.truetype(files()[FONTS[seed % len(FONTS)]], [13, 15, 17, 14, 16, 12][seed // len(FONTS) % 6])
    ink, paper = r.choice([("#111111", "#ffffff"), ("#333333", "#f4f4f4"), ("#e8e8e8", "#1c1c28"), ("#555555", "#ffffff"), ("#1a3c8a", "#eef3ff")])
    im = Image.new("RGB", (1100, 760), paper)
    d, words = ImageDraw.Draw(im), []
    y = 20
    while y < 720:
        x = 24
        while True:
            kind = r.choice(list(KINDS))
            text = KINDS[kind](r)
            w = d.textlength(text, font=f)
            if x + w > 1076:
                break
            d.text((x, y), text, fill=ink, font=f)
            words.append({"text": text, "box": d.textbbox((x, y), text, font=f), "kind": kind})
            x += w + r.choice([f.size * 0.6, f.size * 2, f.size * 4])
        y += int(f.size * r.choice([1.6, 2.2, 3]))
    return np.asarray(im), words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=25)
    p.add_argument("--out", type=Path, default=Path("work/bench/codes.pkl"))
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pages = [dict(zip(("image", "words"), page(n)), icons=[]) for n in range(a.first, a.first + a.count)]
    a.out.write_bytes(pickle.dumps(pages))
    print(len(pages), "pages,", sum(len(x["words"]) for x in pages), "words")


if __name__ == "__main__":
    main()
