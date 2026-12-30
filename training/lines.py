"""Draws training lines in Chromium and saves them with their true text.

    python -m training.lines --pages 300 --out work/train --group train

Each page holds many lines in random fonts, sizes and colours. The true text
comes from the page itself, so no hand labels are needed. Some crops hold an
icon or a shape instead of text and are labelled empty: that teaches the
reader to stay silent on icons.
"""
import argparse
import base64
import html
import json
import os
import pickle
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from emojireader.training import styles as emoji_art

from .charset import EMOJI, LATIN
from .fonts import face_css, load, package
from .words import Text, dictionary

# Small letters are the hard ones once a picture is blurred, so there are more of them.
SIZES = [10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 16, 16, 17, 18, 20, 24, 30, 38]

BOXES = """() => [...document.querySelectorAll('.t')].map(e => {
  const g = document.createRange(); g.selectNodeContents(e);
  const b = (e.dataset.icon ? e : g).getBoundingClientRect(), p = e.closest('div').getBoundingClientRect();
  return [b.left, b.top, b.right, b.bottom, p.left, p.top, p.right, p.bottom];
})"""


def colours(rng):
    """A background and an ink that differ enough to be read. One in four may be as faint as dark red on black."""
    least = 55 if rng.random() < 0.75 else 26
    while True:
        a, b = ([rng.randrange(256) for _ in range(3)] for _ in range(2))
        if rng.random() < 0.55:
            a = [rng.choice([255, 255, 250, 245, 30, 20])] * 3
        if rng.random() < 0.45:
            b = [rng.randrange(170) if a[0] > 128 else 255 - rng.randrange(150)] * 3
        if abs(sum(x * w for x, w in zip(a, (0.3, 0.59, 0.11))) - sum(x * w for x, w in zip(b, (0.3, 0.59, 0.11)))) > least:
            return a, b


def css(c):
    return "rgb({},{},{})".format(*c)


REAL = ("astronaut.png", "hubble_deep_field.jpg", "gravel.png", "grass.png", "moon.png", "camera.png", "coins.png")


def samples(folder):
    """The real photos to draw on: those fetched by training.photos and some of scikit-image's. None is in the benchmark."""
    import skimage
    return [str(Path(skimage.__file__).parent / "data" / n) for n in REAL] + sorted(map(str, Path(folder).glob("*.jpg")))


def snapshot(rng, files=None, w=640, h=360):
    """A random piece of a real photo."""
    img = cv2.imread(rng.choice(files or samples("work/photos")))
    H, W = img.shape[:2]
    cw = rng.uniform(0.35, 1.0) * min(W, H * w / h)
    ch = cw * h / w
    x, y = int(rng.uniform(0, W - cw)), int(rng.uniform(0, H - ch))
    img = cv2.resize(img[y:y + int(ch), x:x + int(cw)], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = img * [[[rng.uniform(0.5, 1.15) for _ in range(3)]]]
    data = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8))[1]
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def texture(rng, w=640, h=360):
    """A made-up photo: soft blobs, hard shapes and grain, as a data URL."""
    r = np.random.default_rng(rng.randrange(2 ** 32))
    img = np.zeros((h, w, 3), np.float32)
    for cells, amount in ((3, 1.0), (8, 0.6), (30, 0.3), (110, 0.15)):
        small = r.random((max(2, cells * h // w), cells, 3), np.float32)
        img += amount * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    for _ in range(r.integers(0, 12)):
        at = (int(r.integers(w)), int(r.integers(h)))
        colour = tuple(int(v) for v in r.integers(0, 256, 3))
        if r.random() < 0.5:
            cv2.circle(img, at, int(r.integers(4, 60)), colour, int(r.choice([-1, 2, 5])), cv2.LINE_AA)
        else:
            cv2.line(img, at, (int(r.integers(w)), int(r.integers(h))), colour, int(r.integers(1, 9)), cv2.LINE_AA)
    img = img * r.uniform(0.35, 1) + r.uniform(0, 90) + r.normal(0, r.uniform(0, 9), img.shape)
    data = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8))[1]
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def scrap(rng, size, ink, icons, art):
    """A lone icon, a few in a row, or a slice of an icon or emoji: what a reader takes for a letter, such as an hourglass for an 8."""
    icon = lambda s: f'<span style="display:inline-block;flex:none;width:{s:.0f}px;height:{s:.0f}px;color:{css(ink)}">{rng.choice(icons)}</span>'     # noqa: E731
    kind, big = rng.random(), size * rng.uniform(0.9, 1.7)
    if kind < 0.45:
        return f'<span class="t" data-icon="1" style="display:inline-flex">{icon(big)}</span>'
    if kind < 0.6:
        return f'<span class="t" data-icon="1" style="display:inline-flex;gap:{rng.uniform(0, 0.6) * size:.0f}px">{icon(big)}{icon(big)}{icon(big) if rng.random() < 0.4 else ""}</span>'
    whole = icon(big) if rng.random() < 0.4 else f'<img src="{rng.choice(list(art[rng.choice(list(art))].values()))}" style="width:{big:.0f}px;height:{big:.0f}px;display:block">'
    part, x, y = rng.uniform(0.15, 0.5) * big, 0, 0                   # too little to tell which emoji it is
    wide, high = (part, big) if rng.random() < 0.65 else (big, part)
    if rng.random() < 0.6:
        x, y = wide - big, high - big
    return (f'<span class="t" data-icon="1" style="display:inline-block;overflow:hidden;width:{wide:.0f}px;height:{high:.0f}px">'
            f'<span style="display:block;transform:translate({x:.0f}px,{y:.0f}px)">{whole}</span></span>')


def beside(rng, emoji):
    """A short number, sign or letter next to an emoji, which has to stay what it is."""
    e, n = rng.choice(emoji), rng.choice([rng.randint(0, 9), rng.randint(0, 99), rng.randint(100, 9999)])
    short = rng.choice([str(n), str(n), str(n), f"{n}%", f"{n % 10}.{rng.randrange(10)}", f"+{n}", f"-{n}", f"x{n % 100}", f"{n}K", f"${n}", f"#{n}", f"({n})", rng.choice("OIAXSBVo+-–=?!*•→/&%"), rng.choice(["OK", "NO", "TO", "Hi", "I", "a"])])
    return rng.choice([f"{e} {short}", f"{e} {short}", f"{short} {e}", f"{short} {e}", f"{e} {short} {rng.choice(emoji)}", f"{e} {short} {rng.choice(emoji)} {rng.randint(0, 99)}"])


def page(rng, text, fonts, icons, art, lone, files, count=130, close=0.0, apart=0.0):
    """The page, its height and the true text of every marked place: "" for a lone icon, None for one beside words."""
    rows, truth, y = [], [], 4
    photos = [texture(rng)] + [snapshot(rng, files) for _ in range(7)]
    cols = 3
    ys = [4] * cols
    for _ in range(count):
        col = min(range(cols), key=ys.__getitem__)
        size = rng.choice(SIZES)
        bg, ink = colours(rng)
        paint = css(bg)
        if rng.random() < 0.15:
            paint = f"linear-gradient({rng.randrange(360)}deg,{css(bg)},{css([max(0, min(255, v + rng.randint(-40, 40))) for v in bg])})"
        elif rng.random() < 0.38:
            i, light = rng.randrange(len(photos)), rng.random() < 0.7
            ink = [255 - rng.randrange(30)] * 3 if light else [rng.randrange(40)] * 3
            veil = "rgba(0,0,0,{:.2f})" if light else "rgba(255,255,255,{:.2f})"
            veil = veil.format(rng.uniform(0.05, 0.55))
            paint = (f"linear-gradient({veil},{veil}),var(--p{i}) "
                     f"-{rng.randrange(20)}px -{rng.randrange(300)}px")
        height = int(size * 2.1) + 6
        if rng.random() < 0.03:                           # a bare piece of the background
            body = f'<span class="t" data-icon="1" style="display:inline-block;width:{size * rng.randint(1, 8)}px;height:{size}px"></span>'
            truth.append("")
        elif rng.random() < lone:
            body = scrap(rng, size, ink, icons, art)
            truth.append("")
        else:
            pill = rng.random() < 0.05                    # small bold letters on a coloured pill
            line = text.badge() if pill else beside(rng, text.emoji) if rng.random() < close else text.line()[:60]
            face = rng.choice(fonts)
            spacing = rng.choice([0, 0, 0, 0, -0.02, 0.03, 0.08]) * size
            gap = rng.uniform(-0.06, 0.25) * size if rng.random() < 0.25 else 0   # words closer or wider apart than usual
            if apart and rng.random() < apart:            # so far that they are cells of a table and no longer one line
                gap = rng.uniform(0.6, 2.5) * size
            label = line
            shown = html.escape(line)
            if rng.random() < 0.10 and " " in line:      # a bold label beside plain text
                head, tail = shown.split(" ", 1)
                shown = f"<b>{head}</b> {tail}"
            if apart and rng.random() < 0.2:             # raised numbers of footnotes, which stay apart from the word
                shown = " ".join(w + f'<sup style="font-size:.7em">{rng.choice(["{}", "[{}]"]).format(rng.randint(1, 99))}</sup>' if rng.random() < 0.3 else w
                                 for w in shown.split(" "))
            style = rng.choice([None, *art])
            if style:
                # Each line bends its emojis a little, so the shape is learned and not one exact drawing.
                look = (f"filter:saturate({rng.uniform(0.7, 1.5):.2f}) brightness({rng.uniform(0.85, 1.15):.2f}) contrast({rng.uniform(0.8, 1.3):.2f});"
                        f"transform:rotate({rng.uniform(-6, 6):.1f}deg) scale({rng.uniform(0.88, 1.08):.2f},{rng.uniform(0.88, 1.08):.2f});"
                        if rng.random() < 0.6 else "")
                shown = "".join(f'<img src="{art[style][c]}" style="height:1.15em;vertical-align:-0.2em;margin:0 .04em;{look}">' if c in art[style] else c
                                for c in shown)
            if pill:
                size = rng.choice([9, 10, 10, 11, 11, 12, 13])
                strong = [rng.randrange(150, 256), rng.randrange(90), rng.randrange(120)]
                rng.shuffle(strong)
                ink = [255] * 3
            body = (f'<span class="t" style="font:{rng.choice(["", "", "", "italic "])}{rng.choice(face["weights"])} '
                    f'{size}px \'{face["family"]}\',\'Noto Color Emoji\',sans-serif;letter-spacing:{spacing:.2f}px;word-spacing:{gap:.2f}px;color:{css(ink)}">{shown}</span>')
            if pill:
                body = (f'<span style="background:{css(strong)};border-radius:{rng.choice([3, 6, 99])}px;'
                        f'padding:{rng.uniform(0, 0.25) * size:.1f}px {rng.uniform(0.25, 0.7) * size:.1f}px">{body}</span>')
            if rng.random() < 0.12:                       # an icon beside the words is not a letter
                icon = (f'<span class="t" data-icon="2" style="flex:none;width:{size}px;height:{size}px;color:{css(ink)};'
                        f'margin:0 {rng.uniform(0.2, 0.6) * size:.0f}px">{rng.choice(icons)}</span>')
                if rng.random() < 0.7:
                    body = icon + body
                    truth += [None, label]
                else:
                    body += icon
                    truth += [label, None]
            else:
                truth.append(label)
        rows.append(f'<div style="position:absolute;left:{col * 640}px;top:{ys[col]}px;width:620px;height:{height}px;'
                    f'background:{paint};padding-left:14px;box-sizing:border-box;white-space:nowrap;overflow:hidden;'
                    f'display:flex;align-items:center">{body}</div>')
        ys[col] += height + 4
        y = max(ys)
    names = "".join(f"--p{i}:url({u});" for i, u in enumerate(photos))
    used = f"<style>:root{{{names}}}</style>" + "".join(rows)
    return used, truth, y


def draw(job):
    """Lines cut from drawn pages, or with `whole` the pages themselves with the place of every line."""
    seed, pages, group, folder, icons, art, whole, share, lone, files, marks, codes, close, apart = job
    from playwright.sync_api import sync_playwright
    rng = random.Random(seed)
    fonts = load(folder, group)
    text = Text(dictionary(held=group != "train"), LATIN, seed, EMOJI, share, marks, codes)
    out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        for scale in (1, 2):
            part = pages * 3 // 4 if scale == 1 else pages - pages * 3 // 4
            view = browser.new_page(viewport={"width": 1920, "height": 1000}, device_scale_factor=scale)
            for _ in range(part):
                some = rng.sample(fonts, min(8, len(fonts)))
                body, truth, height = page(rng, text, some, icons, art, lone, files, close=close, apart=apart)
                view.set_viewport_size({"width": 1920, "height": height + 10})
                view.set_content(f"<style>{face_css(folder, some)}body{{margin:0;background:#fff}}svg{{width:100%;height:100%}}</style>{body}")
                view.evaluate("Promise.all([document.fonts.ready, ...[...document.images].map(i => i.decode())]).then(() => true)")
                shot = cv2.imdecode(np.frombuffer(view.screenshot(), np.uint8), 1)[:, :, ::-1]
                if whole:
                    ok, data = cv2.imencode(".png", shot[:, :, ::-1])
                    rows = [(tuple(v * scale for v in (max(b[0], b[4]), max(b[1], b[5]), min(b[2], b[6]), min(b[3], b[7]))), label)
                            for label, b in zip(truth, view.evaluate(BOXES))]
                    out.append((data.tobytes(), rows))
                    continue
                for label, b in zip(truth, view.evaluate(BOXES)):
                    x0, y0, x1, y1, px0, py0, px1, py1 = (v * scale for v in b)
                    if label is None or x1 > px1 - 2 or x1 - x0 < 2:
                        continue                      # an icon beside words, cut off, or empty
                    h = y1 - y0
                    if y0 < py0 - 0.15 * h or y1 > py1 + 0.15 * h:
                        continue                      # part of the letters is cut away
                    m = 0.60 * h                      # room for the crop to move in training
                    X0, Y0 = int(max(px0, x0 - m)), int(max(py0, y0 - m))
                    X1, Y1 = int(min(px1, x1 + m)), int(min(py1, y1 + m))
                    crop = shot[Y0:Y1, X0:X1]
                    ok, data = cv2.imencode(".png", crop[:, :, ::-1])
                    out.append((data.tobytes(), (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0), label))
            view.close()
        browser.close()
    return out


# Icons that show letters, digits or a mark we do want read are left out.
LETTERED = re.compile(r"letter|number|numeric|roman|brand|type|abc|123|sql|png|svg|gif|ico\b|css|html|http|json|xml|pdf|txt|doc|csv|zip|jpg|"
                      r"bmp|hours|alpha|math|currency|3d|2fa|badge|copyright|registered|trademark|time-duration|rewind|forward|"
                      r"multiplier|wash|binary|rating|case|dollar|euro|pound|yen|bitcoin|coin|cent|text|heading|\b[a-z]\b|\d|"
                      r"arrow|chevron|caret|triangle|plus|minus|check|cross|equal|percent|hash|asterisk|star|circle-|square-|"
                      r"hexagon|octagon|pentagon|parking|help|question|info|alert|exclamation|quote|dots|bold|italic|underline|"
                      r"parentheses|braces|brackets|code|regex|slash|copyleft|creative|omega|sigma|pi\b|function|variable|infinity|"
                      r"command|option|space|ampersand|at-sign|radical|divide|vip|ad\b|api|sign|registry|crop|hd\b|cc\b|gps|sim|"
                      r"tex|ruble|rupee|lira|franc|ligature|spell|languages|whole|superscript|subscript|pilcrow|section|key")


def icon_set(name, keep):
    files, _, _ = package(name)
    found = sorted(k for k in files if k.endswith(".svg") and keep in k and not LETTERED.search(Path(k).stem))
    return [files[k].decode() for k in found]


def icon_sets():
    """Icons to stay silent on: Lucide (ISC), Phosphor and Bootstrap (MIT) and Material Design Icons (Apache-2.0).
    The benchmark uses another set."""
    out = icon_set("lucide-static", "icons/")
    for name in ("ph", "bi", "mdi"):
        files, _, _ = package(f"@iconify-json/{name}")
        d = json.loads(files["icons.json"])
        for k, v in d["icons"].items():
            if not LETTERED.search(k) and not v.get("hidden"):
                w, h = v.get("width", d.get("width", 16)), v.get("height", d.get("height", 16))
                out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{v["body"]}</svg>')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pages", type=int, default=300)
    p.add_argument("--group", default="train")
    p.add_argument("--fonts", default="work/fonts")
    p.add_argument("--photos", default="work/photos", help="photos from training.photos to draw on")
    p.add_argument("--out", type=Path, default=Path("work/train"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--emoji", type=float, default=0.35, help="the share of lines with an emoji among the words")
    p.add_argument("--icons", type=float, default=0.10, help="the share of lone icons and slices of icons and emojis, which are to be left unread")
    p.add_argument("--marks", type=float, default=0.02, help="the share of words with an apostrophe or a range of numbers")
    p.add_argument("--codes", type=float, default=0.03, help="the share of words that are codes, addresses, exact numbers or have accents")
    p.add_argument("--close", type=float, default=0, help="the share of lines that are only an emoji and a short number, sign or letter")
    p.add_argument("--apart", type=float, default=0.0, help="the share of lines with words as far apart as in a table, for the line finder")
    p.add_argument("--whole", action="store_true", help="save whole pages, to train the line finder")
    a = p.parse_args()
    t0 = time.time()
    icons = icon_sets()
    art = emoji_art.load()
    a.out.mkdir(parents=True, exist_ok=True)
    share = [a.pages // a.workers + (i < a.pages % a.workers) for i in range(a.workers)]
    jobs = [(a.seed * 1000 + i, n, a.group, a.fonts, icons, art, a.whole, a.emoji, a.icons, samples(a.photos), a.marks, a.codes, a.close, a.apart) for i, n in enumerate(share)]
    total = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, rows in enumerate(pool.map(draw, jobs)):
            (a.out / f"{a.seed}-{i}.pkl").write_bytes(pickle.dumps(rows))
            total += len(rows)
    print(f"{total} {'pages' if a.whole else 'lines'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
