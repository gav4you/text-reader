"""Test pages that hold every emoji once, in the drawing style you choose.

    python -m emojireader.benchmark.pages twemoji --out work/bench/emojis-twemoji.pkl
    python -m emojireader.benchmark.pages folder/of/pictures --out work/bench/emojis-mine.pkl
    python -m benchmark.run work/bench/emojis-mine.pkl --readers ours
    python -m emojireader.benchmark.pages apple/ --group test --seed 300 --out work/bench/last.pkl    # for a last test only

A style is one of `STYLES`, one that `emojireader.training.styles` can load, a font file, or a folder of pictures named after
the emoji's number, such as 1f600.png. Some makers don't let their emojis be
passed on: measure on your own copy, and don't commit it or train on it.
Fonts and words are the ones for practice, or with `--group test` those kept for a last
test. Another `--seed` gives other pages: sizes, colours, order and neighbours.
"""
import argparse
import base64
import io
import json
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.pages import SIZES, WORDS_JS, Maker
from training.fonts import face_css, get, load, package
from training.words import dictionary

from ..reader import EMOJIS
from ..training import styles

OPENMOJI = "https://raw.githubusercontent.com/hfg-gmuend/openmoji/15.1.0/font/OpenMoji-color-glyf_colr_0/OpenMoji-color-glyf_colr_0.woff2"
STYLES = {                                             # those that can be fetched freely
    "twemoji": lambda: next(v for k, v in package("twemoji-colr-font")[0].items() if k.endswith(".woff2")),
    "openmoji": lambda: get(OPENMOJI),
    "noto": lambda: Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf").read_bytes(),
    "noto-outline": lambda: next(v for k, v in package("@fontsource/noto-emoji")[0].items() if k.endswith("noto-emoji-emoji-400-normal.woff2")),
}


def font_of(pictures, side=128):
    """A font that shows {emoji: PNG}, so that pictures can stand in a line of text as real emojis do."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import newTable
    from fontTools.ttLib.tables.sbixGlyph import Glyph
    from fontTools.ttLib.tables.sbixStrike import Strike
    names = {e: f"u{ord(e):x}" for e in pictures}
    f = FontBuilder(side, isTTF=True)
    every = [".notdef", *names.values()]
    f.setupGlyphOrder(every)
    f.setupCharacterMap({ord(e): n for e, n in names.items()})
    f.setupGlyf({n: TTGlyphPen(None).glyph() for n in every})
    f.setupHorizontalMetrics({n: (int(side * 1.2), int(side * 0.1)) for n in every})
    f.setupHorizontalHeader(ascent=int(side * 0.95), descent=-int(side * 0.25))
    f.setupNameTable({"familyName": "Test Emoji", "styleName": "Regular"})
    f.setupOS2()
    f.setupPost()
    table = f.font["sbix"] = newTable("sbix")
    table.version, table.flags, table.strikes = 1, 1, {side: Strike(ppem=side, resolution=72)}
    glyphs = table.strikes[side].glyphs
    glyphs[".notdef"] = Glyph(glyphName=".notdef")
    for e, n in names.items():
        glyphs[n] = Glyph(glyphName=n, graphicType="png ", imageData=pictures[e], originOffsetX=0, originOffsetY=-int(side * 0.12))
    out = io.BytesIO()
    f.font.save(out)
    return out.getvalue()


def png(data, side):
    """A picture file made square and `side` pixels wide."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img.ndim == 2 or img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA if img.ndim == 2 else cv2.COLOR_BGR2BGRA)
    h, w = img.shape[:2]
    n = max(h, w)
    img = cv2.copyMakeBorder(img, (n - h) // 2, (n - h + 1) // 2, (n - w) // 2, (n - w + 1) // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    return cv2.imencode(".png", cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if n > side else cv2.INTER_CUBIC))[1].tobytes()


def svgs(style, side=128):
    """The drawings of one of the styles in `emojireader.training.styles`, as {emoji: PNG}."""
    from playwright.sync_api import sync_playwright

    from ..training.train import sheet
    urls = styles.load((style,))[style]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        tiles = sheet(browser.new_page(viewport={"width": 1536, "height": 12 * side}),
                      [f'<img src="{u}" style="width:{side}px;height:{side}px;object-fit:contain">' for u in urls.values()], side, side)
        browser.close()
    return {e: cv2.imencode(".png", cv2.cvtColor(t, cv2.COLOR_RGBA2BGRA))[1].tobytes() for e, t in zip(urls, tiles)}


def style_font(style):
    """The font file for a style, and the emojis it holds."""
    from fontTools.ttLib import TTFont
    if style in STYLES:
        data = STYLES[style]()
    elif not Path(style).exists():
        data = font_of(svgs(style))
    elif Path(style).is_dir():
        files = {e: Path(style) / f"{ord(e):x}.png" for e in EMOJIS}
        data = font_of({e: png(f.read_bytes(), 128) for e, f in files.items() if f.exists()})
    else:
        data = Path(style).read_bytes()
    known = TTFont(io.BytesIO(data)).getBestCmap()
    return data, [e for e in EMOJIS if ord(e) in known]


def rows(maker, emojis):
    """Lines of text that hold these emojis, each once: before, between and after words, in pairs, alone, beside numbers."""
    r, out, left = maker.r, [], list(emojis)
    while left:
        e = left.pop()
        kind = r.random()
        if kind < 0.2 and left:
            other = left.pop()
            text = r.choice([f"{maker.words(2)} {e}{other}", f"{e} {other} {maker.words(1)}"])
        else:
            text = r.choice([f"{e} {maker.words(2)}", f"{e} {maker.words(2)}", f"{maker.words(1)} {e} {maker.words(1)}", f"{maker.words(2)} {e}",
                             f"{maker.words(2)} {e}", f"{e} {maker.fact()}", f"{maker.fact()} {e}", e])
        out.append(maker.text(text, r.choice([14, 16, 16, 18, 20, 24, 28]), weight=r.choice([400, 400, 700]), kind="emoji",
                              extra=f"margin:{r.randint(5, 11)}px 0;white-space:nowrap"))
    return out


def draw(job):
    parts, seed, group, folder, font = job
    from playwright.sync_api import sync_playwright
    faces, half = load(folder, group), [w for i, w in enumerate(sorted(set(dictionary(held=True)))) if i % 2 == (group == "test")]
    out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page()
        page.set_content(f'<style>@font-face{{font-family:"Test Emoji";src:url(data:font/ttf;base64,{base64.b64encode(font).decode()})}}</style>'
                         '<style id="face"></style><body></body>')
        for number, emojis in parts:
            maker = Maker(f"emojis-{seed}-{number}", faces, [""], [], half)
            width, height = SIZES[number % 2]
            page.set_viewport_size({"width": width, "height": height})
            page.evaluate("([css, style, body]) => { document.getElementById('face').textContent = css; "
                          "document.body.style.cssText = style; document.body.innerHTML = body; }",
                          [face_css(folder, [maker.body]),
                           f"margin:0;background:{maker.back};color:{maker.ink};font-family:'{maker.body['family']}','Test Emoji'",
                           f'<div style="height:{height}px;padding:10px 24px;box-sizing:border-box;display:flex;flex-flow:column wrap;'
                           f'align-content:space-between">{"".join(rows(maker, emojis))}</div>'])
            page.evaluate("document.body.offsetHeight, document.fonts.ready.then(() => true)")
            img = cv2.imdecode(np.frombuffer(page.screenshot(), np.uint8), 1)[:, :, ::-1].copy()
            out.append(dict(name=f"emojis-{number:02}", image=img, words=page.evaluate(WORDS_JS), icons=[]))
        browser.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("style")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--out", type=Path)
    p.add_argument("--group", choices=["dev", "test"], default="dev")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    font, have = style_font(a.style)
    random.Random(a.seed).shuffle(have)
    parts = list(enumerate(have[i:i + 50] for i in range(0, len(have), 50)))
    with ProcessPoolExecutor(a.workers) as pool:
        pages = [x for part in pool.map(draw, [(parts[i::a.workers], a.seed, a.group, a.fonts, font) for i in range(a.workers)]) for x in part]
    pages.sort(key=lambda x: x["name"])
    out = a.out or Path("work/bench") / f"emojis-{Path(a.style).stem}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(pages))
    seen = {c for x in pages for w in x["words"] for c in w["text"]} & set(have)
    print(json.dumps(dict(pages=len(pages), emojis=len(seen), of=len(have))))


if __name__ == "__main__":
    main()
