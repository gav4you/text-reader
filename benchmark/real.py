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

# Encyclopedia and travel pages: CC BY-SA. US government: public domain. Templates (npm:package/file): MIT.
PAGES = {
    "dev": ["https://en.wikipedia.org/wiki/Oslo", "https://en.wikipedia.org/wiki/FIFA_World_Cup", "https://en.wikipedia.org/wiki/Main_Page",
            "https://en.wikivoyage.org/wiki/Lisbon", "https://www.nih.gov/about-nih", "https://www.usa.gov/",
            "npm:startbootstrap-sb-admin/dist/index.html", "npm:startbootstrap-agency/dist/index.html", "npm:startbootstrap-sb-admin-2/index.html",
            "npm:startbootstrap-clean-blog/dist/index.html"],
    "test": ["https://en.wikipedia.org/wiki/Python_(programming_language)", "https://en.wikipedia.org/wiki/List_of_tallest_buildings",
             "https://en.wikipedia.org/wiki/Marie_Curie", "https://en.wikivoyage.org/wiki/Kyoto", "https://en.wikivoyage.org/wiki/Main_Page",
             "https://www.nasa.gov/",
             "https://www.weather.gov/", "https://www.nps.gov/yell/index.htm", "https://www.loc.gov/",
             "npm:startbootstrap-creative/dist/index.html",
             "npm:startbootstrap-modern-business/dist/index.html", "npm:startbootstrap-landing-page/dist/index.html",
             "npm:startbootstrap-freelancer/dist/index.html", "npm:material-dashboard/pages/dashboard.html"],
}
SIZES = [(1536, 864), (1280, 800), (1920, 1080), (820, 1100), (390, 844)]

WORDS_JS = r"""() => {
  const pieces = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let broken = true;                                                    // whether a space came before this piece
  const shown = e => {
    for (let x = e; x; x = x.parentElement) { const s = getComputedStyle(x); if (+s.opacity < 0.6 || s.visibility === 'hidden') return false; }
    const s = getComputedStyle(e); return !/, 0\)$/.test(s.color) && s.webkitTextFillColor !== 'rgba(0, 0, 0, 0)';
  };
  const cased = (t, s) => s === 'uppercase' ? t.toUpperCase() : s === 'lowercase' ? t.toLowerCase()
    : s === 'capitalize' ? t.replace(/^([^\p{L}]*)(\p{L})/u, (m, a, b) => a + b.toUpperCase()) : t;
  for (let n; (n = walk.nextNode());) {
    const e = n.parentElement, text = n.textContent;
    if (['STYLE', 'SCRIPT', 'NOSCRIPT', 'TEXTAREA', 'OPTION'].includes(e.tagName)) continue;
    if (/^\s/.test(text)) broken = true;
    if (!text.trim()) { broken = broken || text.length > 0; continue; }
    const style = getComputedStyle(e), ok = shown(e);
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
      const inside = b.left >= 0 && b.top >= 0 && b.right <= innerWidth && b.bottom <= innerHeight;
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


def address(page, folder):
    """Something the browser can open. A template is unpacked first."""
    if not page.startswith("npm:"):
        return page
    name, file = page[4:].split("/", 1)
    root = Path(folder) / name
    if not root.exists():
        files, _, licence = package(name)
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
            tab = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
            try:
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
                words = [w for w in words if all(c in known for c in w["text"])]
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
    p.add_argument("--workers", type=int, default=2)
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
