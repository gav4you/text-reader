"""Fetches the open fonts used to draw training and test lines.

    python -m training.fonts --out work/fonts

Fonts come from the Fontsource npm packages (https://fontsource.org). Each
package holds its own licence, which is saved beside the files. No font is
stored in this repository. The three groups never share a family.
"""
import argparse
import io
import json
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GROUPS = {
    "train": """roboto open-sans montserrat poppins source-sans-3 nunito raleway work-sans rubik mulish
        dm-sans manrope karla fira-sans ibm-plex-sans noto-sans public-sans plus-jakarta-sans outfit
        figtree lexend urbanist cabin barlow quicksand archivo merriweather playfair-display lora
        pt-serif source-serif-4 crimson-text eb-garamond libre-baskerville roboto-slab bitter
        fira-code source-code-pro ibm-plex-mono roboto-mono oswald roboto-condensed ubuntu
        afacad akatab alegreya alegreya-sans aleo amiri andada-pro andika anek-latin anonymous-pro
        archivo-narrow arimo arsenal arvo assistant atkinson-hyperlegible atkinson-hyperlegible-mono azeret-mono b612
        b612-mono bai-jamjuree barlow-condensed barlow-semi-condensed baskervville be-vietnam-pro besley blinker
        bodoni-moda brawler bricolage-grotesque brygada-1918 cabin-condensed cairo cantarell cardo carlito cascadia-code
        castoro catamaran chakra-petch charis-sil chivo chivo-mono commissioner cormorant-garamond courier-prime cousine
        crimson-pro cuprum darker-grotesque david-libre domine economica encode-sans encode-sans-condensed epilogue
        familjen-grotesk faustina finlandica fira-mono fira-sans-condensed frank-ruhl-libre fraunces fredoka funnel-sans
        gantari geist geist-mono gelasio gentium-book-plus geologica golos-text google-sans-code gothic-a1 gudea halant
        hanken-grotesk hepta-slab host-grotesk ibm-plex-sans-condensed ibm-plex-serif inria-sans inria-serif
        instrument-sans intel-one-mono inter inter-tight istok-web jetbrains-mono josefin-sans josefin-slab jost judson
        kameron kanit khand kode-mono kreon krub lato league-spartan lekton libre-bodoni libre-caslon-text lilex literata
        livvic lusitana m-plus-1 m-plus-1-code m-plus-rounded-1c magra maitree manuale martel martian-mono maven-pro
        merriweather-sans mitr monda mukta neuton news-cycle newsreader niramit nobile noticia-text nunito-sans
        old-standard-tt onest oxygen palanquin pathway-extreme petrona philosopher piazzolla play playfair pontano-sans
        prompt proza-libre pt-sans pt-sans-caption pt-sans-narrow puritan quattrocento quattrocento-sans radio-canada
        rajdhani rasa readex-pro recursive reddit-mono reddit-sans rethink-sans roboto-serif rokkitt rosario ruda saira
        saira-condensed sarabun sarala scada schibsted-grotesk sen share signika sintony sofia-sans
        sofia-sans-condensed sometype-mono sono spline-sans spline-sans-mono stix-two-text syne tajawal taviraj tinos
        tomorrow trispace ubuntu-mono ubuntu-sans vazirmatn victor-mono volkhov vollkorn wix-madefor-text
        yantramanav yrsa ysabeau zalando-sans""",
    # The development pages choose settings; the test pages are scored once at the end.
    "dev": "asap heebo titillium-web noto-serif space-mono kumbh-sans",
    "test": """hind red-hat-display sora spectral zilla-slab inconsolata exo-2 albert-sans overpass
        libre-franklin""",
}
REGISTRY = "https://registry.npmjs.org/"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def package(name, version="latest"):
    """The files of an npm package as {path: bytes}, with its version and licence."""
    info = json.loads(get(f"{REGISTRY}{name}/{version}"))
    with tarfile.open(fileobj=io.BytesIO(get(info["dist"]["tarball"]))) as t:
        files = {m.name.removeprefix("package/"): t.extractfile(m).read()
                 for m in t.getmembers() if m.isfile()}
    return files, info["version"], info.get("license")


def fetch(family, group, out):
    files, version, licence = package(f"@fontsource/{family}")
    folder = out / group / family
    folder.mkdir(parents=True, exist_ok=True)
    weights = []
    for weight in (400, 500, 600, 700):
        name = f"files/{family}-latin-{weight}-normal.woff2"
        ext = f"files/{family}-latin-ext-{weight}-normal.woff2"
        if name in files:
            (folder / f"{weight}.woff2").write_bytes(files[name])
            if ext in files:
                (folder / f"{weight}-ext.woff2").write_bytes(files[ext])
            weights.append(weight)
    (folder / "LICENSE").write_bytes(files.get("LICENSE", b""))
    return dict(family=family, group=group, version=version, license=licence, weights=weights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("work/fonts"))
    a = p.parse_args()
    jobs = [(f, g) for g, names in GROUPS.items() for f in names.split()]
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(lambda j: fetch(*j, a.out), jobs))
    (a.out / "index.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["group"], r["family"], r["version"], r["license"], r["weights"])


def load(folder, group):
    rows = json.loads((Path(folder) / "index.json").read_text())
    return [r for r in rows if r["group"] == group and r["weights"]]


def face_css(folder, rows):
    """@font-face rules with the font files embedded, so a page needs no network."""
    import base64
    out = []
    for r in rows:
        for w in r["weights"]:
            base = Path(folder) / r["group"] / r["family"]
            for path, span in ((base / f"{w}.woff2", "U+0000-00FF,U+2000-206F,U+20AC,U+2122"),
                               (base / f"{w}-ext.woff2", "U+0100-02FF,U+1E00-1EFF")):
                if path.exists():
                    data = base64.b64encode(path.read_bytes()).decode()
                    out.append(f'@font-face{{font-family:"{r["family"]}";font-weight:{w};'
                               f'src:url(data:font/woff2;base64,{data});unicode-range:{span}}}')
    return "".join(out)


if __name__ == "__main__":
    main()
