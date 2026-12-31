"""Does the reader know text from emojis? Pages of look-alikes, and a count of the mix-ups both ways.

    python -m emojireader.benchmark.alike draw twemoji --out work/bench/alike.pkl          # --group test --seed 300 for a last test only
    python -m emojireader.benchmark.alike score work/bench/alike.pkl

Half of the lines are text that looks like emojis: signs such as a dash, a tick or an arrow, single letters and
digits, short numbers, and letters on coloured buttons and circles. The other half are emojis that look like text,
such as ➖, ❗, 🅰 and 🆗, and as many others, all beside words, numbers and signs. A few plain icons are neither. A
style is one that `emojireader.benchmark.pages` takes.
"""
import argparse
import html
import json
import os
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from benchmark.pages import Maker, soften
from benchmark.score import centre_in, clean, same_place

from ..reader import EMOJIS

TYPED = "- – — + × ÷ = ? ! ?! !! • · * / | ~ # @ & % ° © ® ™ ✓ ✗ ★ ☆ → ← ↑ ↓ ▶ ◀ ▲ ▼ ■ □ ● ○ ◆ ♪ … ( ) [ ] ^ _ < > : ;)".split()
LETTERS = "A B O P M V X x i o l S Z I 0 1 2 3 4 5 6 7 8 9".split()
LABELS = "OK NEW FREE COOL UP NG ID SOS VS ABC abc 123 1234 WC ATM TOP END BACK ON SOON P A B AB O M i 10 18 100 AI 24 7".split()
LIKE_TEXT = [e for e in "➕➖➗✖✔✅❌❎❓❔❕❗❣➰➿〰🟰💲💱🔤🔠🔡🔢🔣🅰🅱🆎🅾🅿🆑🆒🆓🆔🆕🆖🆗🆘🆙🆚🔙🔚🔛🔜🔝🔟🔞💯🏧🚾♿🚹🚺🚻⚪⚫🔴🔵⭕🔘🟠🟡🟢"
             "🟣🟤⬛⬜◼◻◾◽▪▫🔶🔷🔸🔹🔺🔻🔲🔳⭐🌟💤ℹⓂ♾♀♂⚕🎵🎶📶🕐🕒🕕🕘" if e in set(EMOJIS)]
OTHERS = [e for e in EMOJIS if e not in LIKE_TEXT]


def rows(maker, have):
    """Lines of one page as (kind, HTML)."""
    r = maker.r
    like, others = ([e for e in some if e in have] for some in (LIKE_TEXT, OTHERS))
    small = lambda: r.choice([14, 16, 16, 18, 20, 24, 28])      # noqa: E731

    def line(kind, text, extra=""):
        return kind, maker.text(text, small(), weight=r.choice([400, 400, 700]), kind=kind, extra="white-space:nowrap;" + extra)

    def spot(kind, text):
        """A short label on a coloured button or circle."""
        size, round_ = small(), len(text) < 3 and r.random() < 0.6
        shape = f"width:{size * 2}px;height:{size * 2}px;line-height:{size * 2}px;border-radius:50%;text-align:center" if round_ else \
            f"padding:{size // 4}px {size // 2}px;border-radius:{r.choice([0, 4, 6, 20])}px"
        fill = f"background:{r.choice(['#2563eb', '#0f9d76', '#d9480f', '#9333ea', '#be123c', '#e11d48', '#475569', '#16a34a'])};color:#fff" \
            if r.random() < 0.8 else f"border:1px solid {maker.muted}"
        return kind, (f'<div style="display:flex;gap:8px;align-items:center"><span data-kind="{kind}" style="display:inline-block;font-size:{size}px;'
                      f'font-weight:{r.choice([400, 700])};{shape};{fill}">{html.escape(text)}</span>'
                      f'{maker.text(maker.words(1), small(), kind="beside")}</div>')
    out = []
    for _ in range(22):
        sign, n = r.choice(TYPED), r.choice([str(r.randint(0, 12)), maker.fact()])
        out += [line("sign", r.choice([f"{maker.words(1)} {sign} {maker.words(1)}", f"{sign} {maker.words(2)}", f"{maker.words(1)} {sign}", sign])),
                line("sum", r.choice([f"{r.randint(0, 99)} {r.choice('+-–×÷=/')} {r.randint(0, 99)}", f"{r.choice('+-–')}{maker.fact()}",
                                      f"{maker.words(1)} {r.choice('+-–×=')} {n}"])),
                line("letter", r.choice([f"{r.choice(LETTERS)}", f"{r.choice(LETTERS)} {maker.words(1)}", f"{maker.words(1)} {r.choice(LETTERS)}",
                                         f"{r.choice(LETTERS)} {r.choice(LETTERS)}"])),
                spot("label", r.choice(LABELS + LETTERS))]
        if _ % 2:
            size = small()
            out.append(("icon", f'<div style="display:flex;gap:8px;align-items:center">{maker.icon(round(size * 1.3), r.choice([None, maker.ink, maker.muted]))}'
                                f'{maker.text(maker.words(1), size, kind="beside")}</div>'))
        for some, kind in ((like, "emoji like text"), (like, "emoji like text"), (others, "other emoji")):
            e, sign = r.choice(some), r.choice("! ? - : + % 1 5 A".split())
            out.append(line(kind, r.choice([f"{e} {maker.words(2)}", f"{maker.words(2)} {e}", f"{n} {e}", f"{e} {n}", f"{maker.words(1)} {e} {n}", f"{e} {sign}",
                                            f"{maker.words(1)}{r.choice('!?:')} {e}", e]), "font-family:var(--with)"))
    r.shuffle(out)
    return out


def draw_some(job):
    import base64

    import cv2
    import numpy as np
    from playwright.sync_api import sync_playwright

    from benchmark.pages import ICONS_JS, SIZES, WORDS_JS
    from training.fonts import face_css, load
    from training.words import dictionary
    numbers, seed, group, folder, font, have, icons = job
    faces, half, out = load(folder, group), [w for i, w in enumerate(sorted(set(dictionary(held=True)))) if i % 2 == (group == "test")], []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"))
        for n in numbers:
            maker = Maker(f"alike-{seed}-{n}", faces, icons, [], half)
            width, height = SIZES[n % 3]
            page = browser.new_page(viewport={"width": width, "height": height})
            family = maker.body["family"]
            page.set_content(f'<style>@font-face{{font-family:"Test Emoji";src:url(data:font/ttf;base64,{base64.b64encode(font).decode()})}}'
                             f'{face_css(folder, [maker.body])}body{{--with:"{family}","Test Emoji";margin:0;background:{maker.back};color:{maker.ink};'
                             f'font-family:"{family}",sans-serif}}svg{{width:100%;height:100%}}</style><div style="height:{height}px;padding:10px 24px;box-sizing:border-box;display:flex;'
                             f'flex-flow:column wrap;gap:12px;align-content:space-between">{"".join(h for _, h in rows(maker, have))}</div>')
            page.evaluate("document.fonts.ready.then(() => true)")
            out.append(dict(name=f"alike-{n:02}", image=cv2.imdecode(np.frombuffer(page.screenshot(), np.uint8), 1)[:, :, ::-1].copy(),
                            words=page.evaluate(WORDS_JS), icons=page.evaluate(ICONS_JS)))
            page.close()
        browser.close()
    return out


def draw(a):
    from training.lines import icon_set

    from .pages import style_font
    font, have = style_font(a.style)
    icons = icon_set("@tabler/icons", "icons/outline/")                # MIT; no training uses them
    with ProcessPoolExecutor(a.workers) as pool:
        pages = [x for some in pool.map(draw_some, [(range(i, a.count, a.workers), a.seed, a.group, a.fonts, font, set(have), icons) for i in range(a.workers)])
                 for x in some]
    pages.sort(key=lambda x: x["name"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(pickle.dumps(pages))
    print(len(pages), "pages", dict(Counter(w["kind"] for x in pages for w in x["words"])))


def mixed(page, words, known=frozenset(EMOJIS)):
    """What became of each thing on a page, as (kind, what it is, what was read there, verdict). `words` are (text, box) pairs."""
    words = [(clean(t), b) for t, b in words if clean(t)]
    out = []
    for true in page["words"]:
        want, there = clean(true["text"]), [t for t, b in words if same_place(b, true["box"])]
        emojis, read = [c for c in want if c in known], " ".join(there)
        rest = "".join(c if c not in known else " " for c in read).split()                      # a sign joined to the emoji beside it
        kind = "text" if true["kind"] == "beside" or "emoji" in true["kind"] and not emojis else true["kind"]
        if emojis and len(emojis) < len(want):
            continue                                                                            # an emoji glued to a word
        if emojis:
            for e in emojis:
                named = [c for c in read if c in known]
                out.append((kind, e, read, "right" if e in named else "another emoji" if named else "taken for text" if there else "not read"))
        else:
            out.append((kind, want, read, "right" if want in there or want in rest else "taken for an emoji" if any(c in known for c in read) else "read wrong" if there else "not read"))
    for box in dict.fromkeys(map(tuple, page["icons"])):                                         # the page lists each icon twice, as its frame and its drawing
        read = " ".join(t for t, b in words if centre_in(b, box, 0) and b[2] - b[0] < 2 * (box[2] - box[0]))
        out.append(("icon", "", read, "right" if not read else "taken for an emoji" if any(c in known for c in read) else "taken for text"))
    return out


def _read(image):
    global reader
    if "reader" not in globals():
        import cv2

        from textreader import TextReader
        cv2.setNumThreads(1)
        reader = TextReader(threads=1)
    return [(w.text, w.box) for w in reader.read(image)]


def score(a):
    pages = pickle.loads(a.pages.read_bytes())
    for how in ("clean", "blurred"):
        with ProcessPoolExecutor(a.workers, get_context("spawn")) as pool:               # a fork hangs once OpenCV has started its threads
            got = list(pool.map(_read, [x["image"] if how == "clean" else soften(x["image"]).copy() for x in pages]))
        every = [m for x, w in zip(pages, got) for m in mixed(x, w)]
        for kind in sorted({m[0] for m in every}):
            c = Counter(m[3] for m in every if m[0] == kind)
            print(f"{how:8} {kind:16} {sum(c.values()):5}", dict(c.most_common()))
        if a.show:
            print(json.dumps([m for m in every if m[3].startswith("taken")], ensure_ascii=False))
        if a.keep:
            Path(f"{a.keep}-{how}.pkl").write_bytes(pickle.dumps(got))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="do", required=True)
    d, s = sub.add_parser("draw"), sub.add_parser("score")
    d.add_argument("style")
    d.add_argument("--fonts", default="work/fonts")
    d.add_argument("--out", type=Path, default=Path("work/bench/alike.pkl"))
    d.add_argument("--group", choices=["dev", "test"], default="dev")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--count", type=int, default=6)
    s.add_argument("pages", type=Path)
    s.add_argument("--show", action="store_true", help="list the mix-ups")
    s.add_argument("--keep", help="where to keep what was read")
    for q in (d, s):
        q.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    draw(a) if a.do == "draw" else score(a)


if __name__ == "__main__":
    main()
