"""Emoji drawings in several styles, so the reader learns the picture and not one maker's drawing.

Styles used for training: Noto (the installed font), Fluent Emoji flat and 3D
(MIT), Noto v1 (Apache-2.0), FxEmoji (Apache-2.0) and EmojiOne 2 (CC BY 4.0, https://github.com/joypixels/emojione).
Twemoji is kept for the benchmark.
"""
import base64
import json

from .charset import EMOJI
from .fonts import package

STYLES = ("fluent-emoji-flat", "fluent-emoji", "noto-v1", "fxemoji", "emojione")


def load(styles=STYLES):
    """{style: {emoji: data URL}}"""
    names, out = {}, {}
    for style in styles:
        files, _, _ = package(f"@iconify-json/{style}")
        icons = json.loads(files["icons.json"])
        if not names:
            chars = json.loads(files["chars.json"])
            names = {e: chars[f"{ord(e):x}"] for e in EMOJI if f"{ord(e):x}" in chars}
        side = icons.get("width", 32), icons.get("height", 32)
        out[style] = {}
        for e, name in names.items():
            name = name if name in icons["icons"] else icons.get("aliases", {}).get(name, {}).get("parent", name)
            icon = icons["icons"].get(name) or icons["icons"].get(name.replace("-", ""))
            if icon:
                w, h = icon.get("width", side[0]), icon.get("height", side[1])
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}">{icon["body"]}</svg>'
                out[style][e] = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return out
