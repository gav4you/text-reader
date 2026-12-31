"""Emoji drawings in many styles, so the reader learns the picture and not one maker's drawing.

Styles used for training, with their licences:
Noto, Noto of 2020 and Noto v1 (Apache-2.0), Blobmoji (Apache-2.0), Fluent Emoji
flat, coloured, 3D and "modern" (MIT), FxEmoji (Apache-2.0), EmojiOne 2 and its successor
EmojiTwo, Streamline and Xero Emoji (CC BY 4.0), Twemoji (CC BY 4.0). Sensa Emoji
(MIT) has only 160, but these are the faces and hands that people use most. Three With
Icons sets and Iconito (MIT) are coloured icons, used where one has an emoji's name.
In black and white: Fluent Emoji's high contrast (MIT), EmojiOne's (CC BY 4.0) and
Noto Emoji (OFL 1.1).
OpenMoji and Toss Face are kept for the benchmark and never trained on, and neither are
the drawings of Apple, Samsung, WhatsApp, Facebook and Messenger, which belong to them.
"""
import base64
import io
import json
import re
import tarfile
import unicodedata
import zipfile

from training.fonts import get, package

from ..reader import EMOJIS as EMOJI

STYLES = ("fluent-emoji-flat", "fluent-emoji", "noto-v1", "fxemoji", "emojione")          # what the recogniser learns from
MORE = ("noto", "streamline-emojis", "blob", "noto-2020", "fluent-modern", "emojitwo",      # and the namer as well
        "xero-emoji", "withicons-anime", "withicons-soft3d", "withicons-kawaii", "iconito", "twemoji", "sensa")
MONO = ("fluent-emoji-high-contrast", "emojione-monotone", "noto-outline")                  # in the colour of the text
SENSA = "https://codeload.github.com/sensadesign/sensaemoji/tar.gz/refs/heads/main"
UNLIKE = {"cat": "🐱", "dog": "🐶", "monkey": "🐵", "gaspar": "👑", "heart": "❤", "kiwi": "🥝", "mailbox": "📫", "ok": "🆗",        # where Sensa's
          "palm": "🌴", "beach": "🏝", "pinchhand": "🤏", "dissapointedface": "😞", "expressiolessface": "😑",       # own names mislead
          "sleepface": "😴", "vomitingface": "🤮", "xmastree": "🎄", "moneymouthface$": "🤑", "checkmark": None}
EMOJITWO = "https://codeload.github.com/EmojiTwo/emojitwo/tar.gz/refs/heads/master"


def data_url(data, kind="svg+xml"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def by_code(files, pattern):
    """{emoji: data URL} for files named after the emoji's number."""
    out = {}
    for path, data in files.items():
        m = re.fullmatch(pattern, path, re.I)
        if m and chr(int(m[1], 16)) in EMOJI:
            out[chr(int(m[1], 16))] = data_url(data, "webp" if path.endswith("webp") else "svg+xml")
    return out


def numbered(style):
    if style == "emojitwo":
        with tarfile.open(fileobj=io.BytesIO(get(EMOJITWO))) as t:
            files = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t if m.isfile() and "/svg/" in m.name}
        return by_code(files, r"svg/([0-9a-f]+)(?:-fe0f)?\.svg")
    name, version, pattern = {"blob": ("@svgmoji/blob", "2.0.0", r"svg/([0-9a-f]+)(?:-fe0f)?\.svg"),
                              "noto-2020": ("@svgmoji/noto", "2.0.0", r"svg/([0-9a-f]+)(?:-fe0f)?\.svg"),
                              "fluent-3d": ("@lobehub/fluent-emoji-3d", "1.1.0", r"assets/([0-9a-f]+)(?:-fe0f)?\.webp"),
                              "fluent-modern": ("@lobehub/fluent-emoji-modern", "1.0.0", r"assets/([0-9a-f]+)(?:-fe0f)?\.svg")}[style]
    return by_code(package(name, version)[0], pattern)


def sensa(names):
    """Sensa Emoji, whose files are named in words."""
    by_name = {re.sub("[^a-z]", "", name): e for e, name in names.items()}
    by_name.update({re.sub("[^a-z]", "", unicodedata.name(e, "").lower()): e for e in EMOJI})
    out = {}
    with tarfile.open(fileobj=io.BytesIO(get(SENSA))) as t:
        inner = next(t.extractfile(m).read() for m in t if m.name.endswith(".zip"))
    with zipfile.ZipFile(io.BytesIO(inner)) as z:
        for path in z.namelist():
            name = re.sub("[^a-z0-9$-]", "", path.rsplit("/", 1)[-1].removesuffix(".svg").lower())
            if not path.endswith(".svg") or path.startswith("__MACOSX") or "skin" in name or re.search("-1$", name):
                continue
            plain = name if name in UNLIKE else name.replace("-", "")
            e = UNLIKE[plain] if plain in UNLIKE else by_name.get(plain)
            if e:
                out[e] = data_url(z.read(path))
    return out


def outline():
    """Noto Emoji's black outlines, from its font."""
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.ttLib import TTFont
    data = next(v for k, v in package("@fontsource/noto-emoji")[0].items() if k.endswith("noto-emoji-emoji-400-normal.woff2"))
    font = TTFont(io.BytesIO(data))
    glyphs, names, out = font.getGlyphSet(), font.getBestCmap(), {}
    top, bottom = font["hhea"].ascent, font["hhea"].descent
    for e in EMOJI:
        if ord(e) in names:
            pen = SVGPathPen(glyphs)
            glyphs[names[ord(e)]].draw(pen)
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-top} {glyphs[names[ord(e)]].width} {top - bottom}">'
                   f'<path transform="scale(1 -1)" d="{pen.getCommands()}"/></svg>')
            out[e] = data_url(svg.encode())
    return out


def load(styles=STYLES):
    """{style: {emoji: data URL}}"""
    names, out = {}, {}
    for style in styles:
        if style in ("blob", "noto-2020", "fluent-modern", "fluent-3d", "emojitwo"):
            out[style] = numbered(style)
            continue
        if style == "noto-outline":
            out[style] = outline()
            continue
        if not names:
            chars = json.loads(package("@iconify-json/noto")[0]["chars.json"])
            names = {e: chars[f"{ord(e):x}"] for e in EMOJI if f"{ord(e):x}" in chars}
        if style == "sensa":
            out[style] = sensa(names)
            continue
        files, _, _ = package(f"@iconify-json/{style}")
        icons = json.loads(files["icons.json"])
        side = icons.get("width", 32), icons.get("height", 32)
        out[style] = {}
        for e, name in names.items():
            name = name if name in icons["icons"] else icons.get("aliases", {}).get(name, {}).get("parent", name)
            icon = icons["icons"].get(name) or icons["icons"].get(name.replace("-", ""))
            if icon:
                w, h = icon.get("width", side[0]), icon.get("height", side[1])
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}">{icon["body"]}</svg>'
                out[style][e] = data_url(svg.encode())
    return out
