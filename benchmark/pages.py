"""Made-up test pages with known answers.

Fonts, words, icons and emoji drawings here are never used in training. The
true words and boxes come from the page itself. Photos are the sample photos
that ship with scikit-image and scikit-learn.

    python -m benchmark.pages --group test --count 24 --out work/bench/test.pkl

With `--words unlisted` the pages hold no plain dictionary words, only what a
word list doesn't know and could spoil: names, invented words, "we'll",
"sign-up", "PayBridge", "API" and addresses.
"""
import argparse
import base64
import html
import json
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from training.charset import EMOJI
from training.fonts import face_css, load, package
from training.lines import icon_set
from training.words import dictionary

WORDS_JS = r"""() => {
  const out = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) {
    const e = n.parentElement;
    if (['STYLE', 'SCRIPT'].includes(e.tagName)) continue;
    const span = (at, end) => { const r = document.createRange(); r.setStart(n, at); r.setEnd(n, end); return r; };
    const found = [...n.textContent.matchAll(/\S+/g)].flatMap(m => {      // a word broken at a hyphen is two words
      const tops = [...span(m.index, m.index + m[0].length).getClientRects()].map(b => b.top);
      return Math.max(...tops) - Math.min(...tops) < 5 ? [m]
        : [...m[0].matchAll(/[^-]*-|[^-]+$/g)].map(k => Object.assign([k[0]], {index: m.index + k.index}));
    });
    for (const m of found) {
      const r = span(m.index, m.index + m[0].length);
      const b = r.getBoundingClientRect(), box = e.closest('[data-clip]')?.getBoundingClientRect();
      if (b.width < 1 || b.right > innerWidth || b.bottom > innerHeight) continue;
      if (box && (b.right > box.right + 1 || b.bottom > box.bottom + 1)) continue;
      out.push({text: m[0], box: [b.left, b.top, b.right, b.bottom], kind: e.closest('[data-kind]')?.dataset.kind || 'plain'});
    }
  }
  return out;
}"""
ICONS_JS = """() => [...document.querySelectorAll('.icon')].map(e => {
  const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; })"""

PHOTOS = {"dev": ["skimage:coffee.png", "skimage:motorcycle_left.png"],
          "test": ["sklearn:china.jpg", "sklearn:flower.jpg", "skimage:chelsea.png", "skimage:rocket.jpg",
                   "skimage:brick.png"]}


def photo(name):
    where, file = name.split(":")
    if where == "sklearn":
        import sklearn
        path = Path(sklearn.__file__).parent / "datasets/images" / file
    else:
        import skimage
        path = Path(skimage.__file__).parent / "data" / file
    img = cv2.imread(str(path))
    img = cv2.resize(img, (900, int(900 * img.shape[0] / img.shape[1])))
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()


def capital(word):
    """"word" as "Word". What has capitals or marks of its own stays as it is."""
    return word.capitalize() if word.isalpha() and word.islower() else word


def unlisted(words, seed=0, count=6000):
    """Made from held-out `words`, but none of it a plain word."""
    r = random.Random(seed)
    plain = sorted({w for w in words if w.isascii() and w.isalpha() and w.islower() and 2 < len(w) < 8})
    names = sorted({w for w in words if w.isascii() and w.isalpha() and w.istitle() and 2 < len(w) < 11 and w.lower() not in set(plain)})
    starts, vowels, ends = "b br ch d dr f fl g gr k kl l m n p pr r s sh st t tr v w z".split(), "a e i o u ai ea oo io".split(), ["", "", *"nrlxmst", "ck"]
    short = ("I'll we'll he'll she'll they'll you'll I'd we'd he'd she'd it's let's what's who's that's we're you're they're "
             "isn't don't won't can't aren't didn't doesn't hasn't wasn't I've we've you've").split()

    def one():
        a, b = r.choice(plain), r.choice(plain)
        return r.choice([
            lambda: r.choice(names), lambda: r.choice(names), lambda: r.choice(names),
            lambda: "".join(r.choice(starts) + r.choice(vowels) + r.choice(ends) for _ in range(r.choice([1, 2, 2, 3]))).capitalize(),
            lambda: r.choice(short), lambda: f"{a}-{b}", lambda: a.capitalize() + b.capitalize(), lambda: r.choice("ie") + a.capitalize(),
            lambda: "".join(r.choice("ABCDEFGHIKLMNOPRSTUVW") for _ in range(r.choice([2, 3, 3, 4]))),
            lambda: r.choice([f"{a}.com", f"{a}@{b}.org", f"@{a}{b}"]),
        ])()
    return sorted({one() for _ in range(count)})


class Maker:
    def __init__(self, seed, faces, icons, photos, words, any_word=False):
        self.r = r = random.Random(seed)
        self.icons, self.photos = icons, photos
        self.plain = words if any_word else [w for w in words if w.isascii() and w.isalpha() and w.islower() and 2 < len(w) < 11]
        self.body, self.head = r.choice(faces), r.choice(faces)
        self.dark = r.random() < 0.35
        self.accent = r.choice(["#2563eb", "#0f9d76", "#d9480f", "#9333ea", "#be123c", "#0e7490", "#ca8a04"])
        self.ink, self.muted = ("#eceff4", "#97a1b3") if self.dark else ("#1b2433", "#737d8f")
        self.back, self.card = ("#12161d", "#1c222c") if self.dark else (r.choice(["#f4f6fa", "#ffffff", "#faf7f2"]), "#ffffff")

    def words(self, n, style=""):
        ws = [self.r.choice(self.plain) for _ in range(n)]
        if style == "title":
            ws = [capital(w) for w in ws]
        elif style == "upper":
            ws = [w.upper() if w.isalpha() else w for w in ws]
        else:
            ws[0] = capital(ws[0])
        return " ".join(ws)

    def fact(self):
        r = self.r
        return r.choice([f"{r.randint(1, 99)}%", f"+{r.randint(1, 40)}%", f"${r.randint(1, 9)},{r.randint(100, 999)}.{r.randint(10, 99)}",
                         f"({r.randint(1, 20)})", f"{r.randint(1, 9)} of {r.randint(10, 20)}", f"{r.randint(1, 12)}:{r.randint(10, 59)} PM",
                         f"{r.choice(['Jan', 'Mar', 'Jul', 'Oct'])} {r.randint(1, 30)}, 2026", f"#{r.randint(100, 9999)}", f"{r.randint(1, 23)}h",
                         f"{r.randint(1, 9)}.{r.randint(0, 9)}k", f"{r.randint(10, 9999)}", f"{r.randint(1, 5)}.{r.randint(0, 9)}"])

    def icon(self, size, colour=None):
        return (f'<span class="icon" style="display:inline-block;flex:none;width:{size}px;height:{size}px;'
                f'color:{colour or self.accent}">{self.r.choice(self.icons)}</span>')

    def text(self, body, size, colour=None, weight=400, kind="plain", extra=""):
        return (f'<div data-kind="{kind}" style="font-size:{size}px;font-weight:{weight};color:{colour or self.ink};{extra}">'
                f'{html.escape(body)}</div>')

    def emoji(self):
        return self.r.choice(EMOJI)

    def block(self, w, h):
        r = self.r
        pick = r.choice(["stat", "list", "table", "hero", "hero", "emoji", "emoji", "form", "article", "icons"])
        pad, size = 16, r.choice([11, 12, 13, 14, 15, 16])
        paint = f"background:{self.card};border-radius:{r.choice([0, 8, 14])}px;box-shadow:0 1px 6px rgba(0,0,0,.12);"
        rows = []
        if pick == "stat":
            rows = [self.text(self.words(2, "title"), size, self.muted), self.text(self.fact(), 34, weight=700),
                    f'<div style="display:flex;gap:8px;align-items:center">{self.icon(16)}{self.text(self.fact() + " " + self.words(3), size, self.accent, 600)}</div>']
        elif pick == "list":
            rows = [self.text(self.words(2, "title"), 19, weight=700)] + [
                f'<div style="display:flex;gap:10px;align-items:center;margin-top:9px">{self.icon(size + 6)}'
                f'<div style="flex:1">{self.text(self.words(3), size)}</div>{self.text(self.fact(), size - 1, self.muted)}</div>' for _ in range(7)]
        elif pick == "table":
            head = "".join(f'<th style="text-align:left;padding:5px 8px;color:{self.muted};font-size:{size - 1}px">{self.words(1, "upper")}</th>' for _ in range(3))
            body = "".join("<tr>" + f'<td style="padding:5px 8px">{self.words(2)}</td><td style="padding:5px 8px">{html.escape(self.fact())}</td>'
                           f'<td style="padding:5px 8px">{self.words(1, "title")}</td></tr>' for _ in range(7))
            rows = [f'<table style="border-collapse:collapse;font-size:{size}px"><tr>{head}</tr>{body}</table>']
        elif pick == "hero":
            light = r.random() < 0.75
            veil = "rgba(0,0,0,.35)" if light else "rgba(255,255,255,.45)"
            ink = "#ffffff" if light else "#141a24"
            paint = f"background:linear-gradient({veil},{veil}),url({r.choice(self.photos)}) center/cover;border-radius:12px;"
            rows = [self.text(self.words(3, "title"), r.choice([24, 28, 34]), ink, 700, "photo"),
                    self.text(self.words(6), size + 1, ink, 400, "photo", "margin-top:8px"),
                    self.text(self.words(5), size, ink, 400, "photo", "margin-top:6px"),
                    f'<div style="margin-top:14px;display:inline-block;background:{self.accent};border-radius:18px;padding:7px 18px">'
                    f'{self.text(self.words(2, "title"), size, "#fff", 600)}</div>']
        elif pick == "emoji":
            rows = [self.text(f"{self.words(2, 'title')} {self.emoji()}", 19, weight=700, kind="emoji")] + [
                self.text(r.choice([f"{self.emoji()} {self.words(3)}", f"{self.words(2)} {self.emoji()} {self.words(1)}",
                                    f"{self.words(3)} {self.emoji()}{self.emoji()}", f"{self.emoji()} {self.fact()}"]),
                          r.choice([14, 16, 20]), kind="emoji", extra="margin-top:8px") for _ in range(6)]
        elif pick == "form":
            rows = [self.text(self.words(2, "title"), 20, weight=700)] + [
                self.text(self.words(2), size, weight=600, extra="margin-top:9px") +
                f'<div style="border:1px solid {self.muted};border-radius:6px;padding:6px 10px;margin-top:3px">{self.text(self.words(2), size, self.muted)}</div>'
                for _ in range(3)] + [f'<div style="margin-top:12px;display:inline-block;background:{self.accent};border-radius:6px;padding:8px 20px">'
                                      f'{self.text(self.words(2, "title"), size, "#fff", 600)}</div>']
        elif pick == "article":
            rows = [f'<div style="font-family:\'{self.head["family"]}\'">{self.text(self.words(4), 22, weight=700)}</div>',
                    f'<p style="font-size:{size}px;line-height:1.5;margin:8px 0"><b>{self.words(1)}:</b> '
                    + " ".join(self.words(r.randint(6, 12)) + r.choice([".", "?", "!", ";"]) for _ in range(3)) + "</p>"]
        else:
            rows = [self.text(self.words(2, "title"), 18, weight=700)] + [
                '<div style="display:flex;gap:18px;margin-top:14px">' + "".join(self.icon(r.choice([18, 22, 28, 36]), r.choice([None, self.ink, self.muted]))
                                                                                for _ in range(5)) + "</div>" for _ in range(3)]
        return (f'<div data-clip="1" style="width:{w}px;height:{h}px;padding:{pad}px;box-sizing:border-box;overflow:hidden;{paint}">{"".join(rows)}</div>')

    def page(self, width, height):
        cols = 4 if width > 1400 else 3 if width > 1000 else 1 if width < 500 else 2
        rows = max(1, round((height - 80) / 270))
        gap = 18
        w, h = (width - gap * (cols + 1)) // cols, (height - 64 - gap * (rows + 1)) // rows
        nav = "".join(f"<span>{self.words(1)}</span>" for _ in range(2 if cols == 1 else 5))
        head = (f'<div style="height:64px;background:{self.accent};color:#fff;display:flex;gap:26px;align-items:center;padding:0 24px;font-size:15px">'
                f'{self.icon(24, "#fff")}<b style="font-size:20px">{self.words(1)}</b>{nav}</div>')
        grid = "".join(self.block(w, h) for _ in range(rows * cols))
        return (f'<body style="margin:0;background:{self.back};color:{self.ink};width:{width}px;height:{height}px;overflow:hidden;'
                f'font-family:\'{self.body["family"]}\',\'Test Emoji\',sans-serif">{head}'
                f'<div style="display:grid;grid-template-columns:repeat({cols},{w}px);gap:{gap}px;padding:{gap}px">{grid}</div></body>')


SIZES = [(1536, 864), (1280, 800), (1920, 1080), (820, 1100), (390, 844)]


def soften(img):
    """A blurry copy: shrunk to 70%, enlarged again and saved as a poor JPEG."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * 0.7), int(h * 0.7)), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.imdecode(cv2.imencode(".jpg", big[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 50])[1], 1)[:, :, ::-1]


def draw(job):
    seeds, group, folder, icons, emoji, kind = job
    from playwright.sync_api import sync_playwright
    faces, photos = load(folder, group), [photo(n) for n in PHOTOS[group]]
    words, out = dictionary(held=True), []
    half = [w for i, w in enumerate(sorted(set(words))) if i % 2 == (group == "test")]     # dev and test words differ too
    if kind == "unlisted":
        half = unlisted(half)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        for seed in seeds:
            maker = Maker(f"{group}-{seed}", faces, icons, photos, half, kind == "unlisted")
            width, height = SIZES[seed % len(SIZES)]
            view = browser.new_page(viewport={"width": width, "height": height})
            css = face_css(folder, [maker.body, maker.head]) + emoji
            view.set_content(f"<style>{css}svg{{width:100%;height:100%}}</style>" + maker.page(width, height))
            view.evaluate("document.fonts.ready.then(() => true)")
            img = cv2.imdecode(np.frombuffer(view.screenshot(), np.uint8), 1)[:, :, ::-1].copy()
            out.append(dict(name=f"{group}-{seed:02}", image=img, words=view.evaluate(WORDS_JS), icons=view.evaluate(ICONS_JS)))
            view.close()
        browser.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["dev", "test"], default="dev")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--first", type=int, default=0, help="number of the first page, for pages nobody has seen yet")
    p.add_argument("--words", choices=["plain", "unlisted"], default="plain")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    out = a.out or Path("work/bench") / f"{a.group}.pkl"
    icons = icon_set("@tabler/icons", "icons/outline/")                       # MIT; training uses Lucide
    files, version, licence = package("twemoji-colr-font")                    # training uses Noto Color Emoji
    font = next(v for k, v in files.items() if k.endswith(".woff2"))
    emoji = f'@font-face{{font-family:"Test Emoji";src:url(data:font/woff2;base64,{base64.b64encode(font).decode()})}}'
    jobs = [(range(a.first + i, a.first + a.count, a.workers), a.group, a.fonts, icons, emoji, a.words) for i in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as pool:
        pages = sorted((x for part in pool.map(draw, jobs) for x in part), key=lambda x: x["name"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(pages))
    kinds = {}
    for x in pages:
        for w in x["words"]:
            kinds[w["kind"]] = kinds.get(w["kind"], 0) + 1
    print(json.dumps(dict(pages=len(pages), words=kinds, icons=sum(len(x["icons"]) for x in pages))))


if __name__ == "__main__":
    main()
