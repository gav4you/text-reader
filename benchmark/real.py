"""Pictures of real, openly licensed web pages, with the words their code holds.

Real names, numbers, fonts and layouts, unlike `benchmark.pages`. The pictures
are for measuring only: they are not in this repository and never trained on.

    python -m benchmark.real --group dev --out work/bench/real.pkl

A word counts when it can be seen and holds only characters the reader knows.
Text inside images has no known answer, so on these pages "wrong or extra
words" also counts words read correctly from a logo or a photo.
"""
import argparse
import json
import os
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from training.charset import LATIN
from training.fonts import package

# Text of the encyclopedia and travel pages: CC BY-SA. Text by US government offices: public domain. Templates (npm:package@version/file):
# MIT. The photos and logos on these pages can have other owners, so the pictures are measured on and never passed on.
PAGES = {
    "dev": ["https://en.wikipedia.org/wiki/Oslo", "https://en.wikipedia.org/wiki/FIFA_World_Cup", "https://en.wikipedia.org/wiki/Main_Page",
            "https://en.wikivoyage.org/wiki/Lisbon", "https://www.usa.gov/",
            "npm:startbootstrap-sb-admin@7.0.7/dist/index.html", "npm:startbootstrap-agency@7.0.12/dist/index.html", "npm:startbootstrap-sb-admin-2@4.1.4/index.html",
            "npm:startbootstrap-clean-blog@6.0.9/dist/index.html"],
    "test": ["https://en.wikipedia.org/wiki/Python_(programming_language)", "https://en.wikipedia.org/wiki/List_of_tallest_buildings",
             "https://en.wikipedia.org/wiki/Marie_Curie", "https://en.wikivoyage.org/wiki/Kyoto", "https://en.wikivoyage.org/wiki/Main_Page",
             "https://www.nasa.gov/",
             "https://www.weather.gov/", "https://www.nps.gov/yell/index.htm", "https://www.loc.gov/",
             "npm:startbootstrap-creative@7.0.7/dist/index.html",
             "npm:startbootstrap-modern-business@5.0.7/dist/index.html", "npm:startbootstrap-landing-page@6.0.6/dist/index.html",
             "npm:startbootstrap-freelancer@7.0.7/dist/index.html", "npm:material-dashboard@3.0.9/pages/dashboard.html"],
    # Many publishers, one or two pages each. Google's, Microsoft's, Mozilla's and Kubernetes' documentation is CC BY or CC BY-SA,
    # GOV.UK is under the Open Government Licence, swift.org is Apache-2.0, AdminLTE MIT. Apple's own sites forbid automatic visits, so they are not here.
    "wide": ["https://developers.google.com/maps/documentation/javascript/overview", "https://developer.android.com/guide/components/fundamentals",
             "https://web.dev/articles/vitals", "https://docs.cloud.google.com/storage/docs/introduction",
             "https://learn.microsoft.com/en-us/azure/virtual-machines/overview", "https://learn.microsoft.com/en-us/windows/apps/design/",
             "https://learn.microsoft.com/en-us/dotnet/csharp/tour-of-csharp/", "https://learn.microsoft.com/en-us/power-bi/fundamentals/power-bi-overview",
             "https://www.swift.org/", "https://www.swift.org/documentation/", "https://www.swift.org/blog/",
             "https://developer.mozilla.org/en-US/docs/Web/CSS/grid", "https://kubernetes.io/docs/concepts/overview/",
             "https://www.gov.uk/browse/tax", "https://www.gov.uk/bank-holidays", "https://docs.python.org/3/library/datetime.html",
             "https://de.wikipedia.org/wiki/Hamburg", "https://fr.wikipedia.org/wiki/Lyon", "https://es.wikipedia.org/wiki/Madrid",
             "https://pl.wikipedia.org/wiki/Krak%C3%B3w", "https://tr.wikipedia.org/wiki/%C4%B0stanbul",
             "npm:admin-lte@4.0.0/dist/index.html"],
}
SIZES = [(1536, 864), (1280, 800), (1920, 1080), (820, 1100), (390, 844)]

WORDS_JS = r"""() => {
  const pieces = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let broken = true;                                                    // whether a space came before this piece
  const shown = e => {
    for (let x = e; x; x = x.parentElement) { const s = getComputedStyle(x); if (+s.opacity < 0.6 || s.visibility === 'hidden') return false; }
    const s = getComputedStyle(e); return !/, 0\)$/.test(s.color) && s.webkitTextFillColor !== 'rgba(0, 0, 0, 0)';
  };
  // The part of the window in which an element's text shows, or nothing if part of it is cut to a shape.
  const window_of = e => {
    let [a, b, c, d] = [0, 0, innerWidth, innerHeight];
    for (let x = e; x && x !== document.body; x = x.parentElement) {
      const s = getComputedStyle(x), r = x.getBoundingClientRect();
      if (s.clipPath !== 'none' || (s.clip !== 'auto' && s.position === 'absolute')) return null;
      if (s.overflow !== 'visible' && s.display !== 'inline') [a, b, c, d] = [Math.max(a, r.left), Math.max(b, r.top), Math.min(c, r.right), Math.min(d, r.bottom)];
    }
    return [a, b, c, d];
  };
  // Text drawn by the style sheet, like the brackets of [edit], is not in the page's own text.
  const drawn = e => { for (let x = e, k = 0; x && k < 3; x = x.parentElement, k++) for (const p of ['::before', '::after']) {
    const c = getComputedStyle(x, p).content; if (/^"[^"]*[!-~][^"]*"$/.test(c)) return true; } return false; };
  const cased = (t, s) => s === 'uppercase' ? t.toUpperCase() : s === 'lowercase' ? t.toLowerCase()
    : s === 'capitalize' ? t.replace(/^([^\p{L}]*)(\p{L})/u, (m, a, b) => a + b.toUpperCase()) : t;
  for (let n; (n = walk.nextNode());) {
    const e = n.parentElement, text = n.textContent;
    if (['STYLE', 'SCRIPT', 'NOSCRIPT', 'TEXTAREA', 'OPTION'].includes(e.tagName)) continue;
    if (/^\s/.test(text)) broken = true;
    if (!text.trim()) { broken = broken || text.length > 0; continue; }
    const style = getComputedStyle(e), pane = window_of(e);
    const ok = shown(e) && pane && !drawn(e) && !/icons|symbols/i.test(style.fontFamily) && !/small-caps/.test(style.fontVariantCaps);
    const photo = (() => { for (let x = e; x; x = x.parentElement) { const s = getComputedStyle(x);
      if (/url\(/.test(s.backgroundImage) && x.getBoundingClientRect().height > 60) return true;
      if (!/, 0\)$/.test(s.backgroundColor) && s.backgroundColor !== 'transparent') return false; } return false; })();
    let first = true;
    for (const m of text.matchAll(/\S+/g)) {
      const r = document.createRange(); r.setStart(n, m.index); r.setEnd(n, m.index + m[0].length);
      const all = [...r.getClientRects()].filter(b => b.width > 0), b = r.getBoundingClientRect();
      const tops = all.map(b => b.top), one = b.height < 2.2 * parseFloat(style.fontSize) && all.length > 0 && Math.max(...tops) - Math.min(...tops) < 5;
      const at = document.elementFromPoint((b.left + b.right) / 2, (b.top + b.bottom) / 2);
      const ends = [b.left + 1, b.right - 1].every(x => { const t = document.elementFromPoint(x, (b.top + b.bottom) / 2); return t && (t === e || e.contains(t) || t.contains(e)); });
      const inside = pane && b.left >= pane[0] - 1 && b.top >= pane[1] - 3 && b.right <= pane[2] + 1 && b.bottom <= pane[3] + 3
        && b.left >= 0 && b.top >= 0 && b.right <= innerWidth && b.bottom <= innerHeight;
      pieces.push({text: cased(m[0], style.textTransform), box: [b.left, b.top, b.right, b.bottom], size: parseFloat(style.fontSize),
                   seen: ok && one && inside && ends && !!at, joined: first && !broken, kind: photo ? 'photo' : 'plain'});
      first = false;
    }
    broken = /\s$/.test(text);
  }
  const out = [];
  for (const p of pieces) {
    const q = out[out.length - 1];
    const near = q && Math.abs(p.box[0] - q.box[2]) < 0.4 * p.size && Math.min(p.box[3], q.box[3]) - Math.max(p.box[1], q.box[1]) > 2;
    if (p.joined && near) {
      q.seen = q.seen && p.seen && Math.abs(p.size - q.size) < 0.1 * q.size;            // a raised [1] leaves its word uncertain
      q.text += p.text; q.box = [q.box[0], Math.min(q.box[1], p.box[1]), p.box[2], Math.max(q.box[3], p.box[3])];
    } else out.push(p);
  }
  return out.filter(p => p.seen).map(p => ({text: p.text, box: p.box, kind: p.kind}));
}"""


def inked(img, box):
    """Whether anything is drawn there. Some pages keep hidden text that every test in the browser takes for shown."""
    a, b, c, d = (max(0, int(v)) for v in box)
    part = img[b:d, a:c]
    return part.size > 0 and int((part.max(axis=(0, 1)).astype(int) - part.min(axis=(0, 1))).max()) > 24


def address(page, folder):
    """Something the browser can open. A template is unpacked first."""
    if not page.startswith("npm:"):
        return page
    name, file = page[4:].split("/", 1)
    name, version = name.split("@")
    root = Path(folder) / name
    if not root.exists():
        files, _, licence = package(name, version)
        assert licence == "MIT", (name, licence)
        for k, v in files.items():
            target = (root / k).resolve()
            if target.is_relative_to(Path(folder).resolve()):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(v)
    return (root / file).as_uri()


def draw(job):
    pages, views = job
    from playwright.sync_api import sync_playwright
    known, out = set(LATIN), []
    with sync_playwright() as p, tempfile.TemporaryDirectory() as folder:
        proxy = os.environ.get("HTTPS_PROXY")
        browser = p.chromium.launch(args=["--disable-lcd-text"], executable_path=os.environ.get("CHROMIUM"),
                                    proxy={"server": proxy} if proxy else None)
        for i, page in pages:
            width, height = SIZES[i % len(SIZES)]
            template = page.startswith("npm:")           # nothing in it is run, and it gets nothing from the network
            tab = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce", java_script_enabled=not template)
            if template:
                tab.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort())
            try:
                if not template:
                    tab.wait_for_timeout(5000)           # sites turn away a visitor in a hurry
                answer = tab.goto(address(page, folder), wait_until="load", timeout=45000)
                if answer and answer.status >= 400:      # an error page, which may also show this computer's address
                    raise RuntimeError(f"answered {answer.status}")
            except Exception as e:                       # one page that is down should not lose the rest
                print("left out", page, str(e).splitlines()[0])
                continue
            for view in range(views):
                tab.evaluate("y => scrollTo(0, y)", int(view * height * 1.5))
                tab.wait_for_timeout(1500)
                words = tab.evaluate(WORDS_JS)
                img = cv2.imdecode(np.frombuffer(tab.screenshot(animations="disabled"), np.uint8), 1)[:, :, ::-1].copy()
                words = [w for w in words if all(c in known for c in w["text"]) and inked(img, w["box"])]
                if len(words) > 15:
                    out.append(dict(name=f"{page}#{view}", image=img, words=words, icons=[]))
            tab.close()
        browser.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=list(PAGES), default="dev")
    p.add_argument("--views", type=int, default=2, help="pictures of each page, at different heights")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    out = a.out or Path("work/bench") / f"real-{a.group}.pkl"
    todo = list(enumerate(PAGES[a.group]))
    with ProcessPoolExecutor(a.workers) as pool:
        pages = sorted((x for part in pool.map(draw, [(todo[i::a.workers], a.views) for i in range(a.workers)]) for x in part), key=lambda x: x["name"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(pages))
    print(json.dumps({x["name"]: len(x["words"]) for x in pages}, indent=1))


if __name__ == "__main__":
    main()
