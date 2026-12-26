"""Emoji drawings in many styles, so the reader learns the picture and not one maker's drawing.

Styles used for training, with their licences:
Noto, Noto of 2020 and Noto v1 (Apache-2.0), Blobmoji (Apache-2.0), Fluent Emoji
flat, coloured, 3D and "modern" (MIT), FxEmoji (Apache-2.0), EmojiOne 2 and its successor
EmojiTwo, Streamline and Xero Emoji (CC BY 4.0). Three With Icons sets and
Iconito (MIT) are coloured icons, used where one has an emoji's name.
Twemoji, OpenMoji and Toss Face are kept for the benchmark and never trained on.
"""
import base64
import io
import json
import re
import tarfile

from training.fonts import get, package

from ..reader import EMOJIS as EMOJI

STYLES = ("fluent-emoji-flat", "fluent-emoji", "noto-v1", "fxemoji", "emojione")          # what the recogniser learns from
MORE = ("noto", "streamline-emojis", "blob", "noto-2020", "fluent-modern", "emojitwo",      # and the namer as well
        "xero-emoji", "withicons-anime", "withicons-soft3d", "withicons-kawaii", "iconito", "fluent-3d")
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


def load(styles=STYLES):
    """{style: {emoji: data URL}}"""
    names, out = {}, {}
    for style in styles:
        if style in ("blob", "noto-2020", "fluent-modern", "fluent-3d", "emojitwo"):
            out[style] = numbered(style)
            continue
        files, _, _ = package(f"@iconify-json/{style}")
        icons = json.loads(files["icons.json"])
        if not names:
            chars = json.loads(package("@iconify-json/noto")[0]["chars.json"])
            names = {e: chars[f"{ord(e):x}"] for e in EMOJI if f"{ord(e):x}" in chars}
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
