"""Drawn app windows, whose buttons, swatches, app icons and folders are no emojis, and pages with large emojis.

A round or a square of one colour can be an emoji. What tells is where it stands: three rounds at the corner of a
window are its buttons, a row of squares is a palette. So these are drawn with all that is around them, and with real
emojis in the text beside them. Ticked boxes and rows of stars are left out: ☑ and ⭐ say what they say.
"""
import html

from training.lines import css

LIGHTS = (("#ff5f57", "#febc2e", "#28c840"), ("#ec6a5e", "#f4bf4f", "#61c554"), ("#ed6b60", "#f5c150", "#62c655"))
HUES = ("#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#1abc9c", "#3498db", "#2563eb", "#9b59b6", "#e84393", "#795548", "#111", "#fff", "#95a5a6", "#c0392b", "#145a32")


def svg(body, w, h=24, wide=24):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {h}" style="width:{w:.1f}px;height:{w * h / wide:.1f}px;vertical-align:middle;flex:none">{body}</svg>'


def shade(rng, c, by=40):
    return css([max(0, min(255, int(c[i:i + 2], 16) + rng.randint(-by, by))) for i in (1, 3, 5)])


def hue(rng):
    c = rng.choice(HUES)
    return c if len(c) == 7 else "#" + "".join(v * 2 for v in c[1:])


def lights(rng, size, dark):
    """The three round buttons of a window, all in colour, some or none."""
    three, dull = rng.choice(LIGHTS), "#5a5a5a" if dark else rng.choice(["#cecece", "#dcdcdc", "#bdbdbd"])
    kind = rng.choice(["all", "all", "all", "ends", "off", "first"])
    three = [c if kind == "all" or kind == "ends" and i != 1 or kind == "first" and i == 0 else dull for i, c in enumerate(three)]
    edge = f"border:{rng.uniform(.5, 1):.1f}px solid rgba(0,0,0,.15);" if rng.random() < 0.6 else ""
    gap = size * rng.uniform(0.55, 0.8)
    return f'<span style="display:flex;gap:{gap:.1f}px;flex:none">' + "".join(
        f'<span style="width:{size:.1f}px;height:{size:.1f}px;border-radius:50%;box-sizing:border-box;background:{c};{edge}"></span>' for c in three) + "</span>"


def folder(rng, size):
    """A folder or a paper as file lists show it."""
    a = rng.choice(["#5ac8fa", "#4aa8e0", "#ffd04c", "#f8c146", "#9aa0a6", "#6cb8f0", "#e8a33d"])
    top, light = shade(rng, a, 30), shade(rng, a, 20)
    r = rng.choice([1, 2, 3])
    if rng.random() < 0.7:
        body = (f'<path d="M2 6a{r} {r} 0 01{r}-{r}h5l2 3h9a{r} {r} 0 01{r} {r}v3H2z" fill="{top}"/>'
                f'<rect x="2" y="{rng.choice([8, 9])}" width="20" height="12" rx="{r}" fill="{light}"/>')
        if rng.random() < 0.3:
            body += f'<rect x="8" y="11" width="8" height="5" fill="{hue(rng)}" opacity=".6"/>'
    else:
        ink = rng.choice(["#aaa", hue(rng)])
        body = ('<path d="M5 2h10l4 4v16H5z" fill="#fff" stroke="#999" stroke-width=".8"/><path d="M15 2v4h4" fill="#ddd" stroke="#999" stroke-width=".8"/>'
                + "".join(f'<rect x="7.5" y="{y}" width="{rng.randint(5, 9)}" height="1.2" fill="{ink}"/>' for y in (9, 12, 15, 18)))
    return svg(body, size)


def app(rng, size, icons, plain):
    """The icon of an app: a brand's, or a drawing on a tile."""
    if rng.random() < 0.4:
        return f'<img data-no="1" src="{rng.choice(plain)}" style="width:{size:.0f}px;height:{size:.0f}px;object-fit:contain">'
    a, b = hue(rng), hue(rng)
    ink = rng.choice(["#fff", "#fff", hue(rng)])
    inside = (f'<span style="width:62%;height:62%;color:{ink}">{rng.choice(icons)}</span>' if rng.random() < 0.7 else
              f'<b style="color:{ink};font-size:{size * .6:.0f}px">{rng.choice("ABCDEFGHKLMNPRSTWXZ")}</b>')
    return (f'<span style="width:{size:.0f}px;height:{size:.0f}px;border-radius:{rng.choice([0, 12, 22, 24, 50])}%;background:linear-gradient({rng.randint(0, 360)}deg,{a},{rng.choice([a, b])});'
            f'display:flex;align-items:center;justify-content:center;flex:none;overflow:hidden">{inside}</span>')


def swatches(rng, size):
    """A palette, or lone tags of one colour."""
    round_, edge = rng.choice([0, 0, 0, 3, 50]), rng.choice(["", "", "border:1px solid #888;", "box-shadow:1px 2px 3px rgba(0,0,0,.4);"])
    return f'<span style="display:flex;gap:{rng.choice([0, 1, 3, 6, 14])}px;flex:none">' + "".join(
        f'<span style="width:{size:.0f}px;height:{size:.0f}px;border-radius:{round_}%;background:{shade(rng, hue(rng), 25)};{edge}"></span>' for _ in range(rng.randint(3, 10))) + "</span>"


def drawing(rng, size, icons, ink):
    """An icon of a toolbar, now and then in two colours."""
    colour = rng.choice([ink, ink, "#888", hue(rng)])
    spot = f'<i style="position:absolute;right:0;bottom:0;width:45%;height:45%;background:{hue(rng)};border-radius:{rng.choice([0, 50])}%;opacity:.8"></i>' if rng.random() < 0.15 else ""
    frame = f"border:1px solid #9996;border-radius:{rng.choice([3, 6, 50])}px;padding:{size * .3:.0f}px;" if rng.random() < 0.2 else ""
    return f'<span style="position:relative;display:inline-block;width:{size:.0f}px;height:{size:.0f}px;color:{colour};{frame}flex:none">{rng.choice(icons)}{spot}</span>'


def thing(rng, kind, size, icons, plain, ink):
    return folder(rng, size) if kind == "folder" else app(rng, size, icons, plain) if kind == "app" else drawing(rng, size, icons, ink)


def words(rng, text, most=30, emojis=()):
    return html.escape("".join(c for c in text.line()[:most] if c not in emojis))


def emoji(rng, art, many=1):
    style = art[rng.choice(list(art))]
    return "".join(f'<img src="{style[e]}" style="height:{rng.uniform(1, 1.25):.2f}em;vertical-align:-.2em;margin:0 .04em">' for e in rng.choices(list(style), k=many))


def window(rng, text, icons, art, plain, photos, known, w, h):
    dark = rng.random() < 0.4
    ground, ink, side = (("#1e1e1e", "#e6e6e6", "#2a2a2c") if dark else ("#ffffff", "#222222", "#f0f0f2"))
    ground, side = shade(rng, ground, 12), shade(rng, side, 14)
    size, mac = rng.choice([11, 12, 13, 13, 14, 15]), rng.random() < 0.6

    def say(most=24):
        return words(rng, text, most, known)
    tool = size * rng.uniform(1.1, 2.2)
    row = "display:flex;align-items:center;"
    title = f'<span style="flex:1;text-align:{rng.choice(["left", "center"])};overflow:hidden">{say(30)}</span>'
    ends = "" if mac else f'<span style="{row}gap:{size * 1.6:.0f}px">' + "".join(
        svg(f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="2"/>', size * .8) for d in ("M3 12h18", "M4 4h16v16H4z", "M4 4l16 16M20 4L4 20")) + "</span>"
    begin = lights(rng, size * rng.uniform(.85, 1.1), dark) if mac else app(rng, size * 1.3, icons, plain)
    bar = f'<div style="{row}gap:14px;padding:{rng.randint(6, 14)}px 12px;background:{side}">{begin}{title}{ends}</div>'
    pieces = []
    for _ in range(rng.randint(5, max(6, w // 70))):
        d = rng.choices([drawing(rng, tool, icons, ink), folder(rng, tool), app(rng, tool, icons, plain), swatches(rng, tool * .8)], [10, 1, 1, .7])[0]
        pieces.append(f'<span style="display:flex;flex-direction:column;align-items:center;font-size:{size * .8:.0f}px">{d}{say(9)}</span>' if rng.random() < 0.3 else d)
    tools = f'<div style="{row}gap:{rng.randint(6, 26)}px;padding:8px 12px;background:{side};border-bottom:1px solid #8884">{"".join(pieces)}</div>'
    look = rng.choice(["folder", "folder", "icon", "app", "mix"])
    left = "".join(f'<div style="{row}gap:8px;padding:{rng.randint(3, 6)}px 10px">' +
                   thing(rng, look if look != "mix" else rng.choice(["folder", "icon", "app"]), size * 1.35, icons, plain, ink) + f"{say(16)}</div>" for _ in range(rng.randint(5, 16)))
    lines = []
    for _ in range(40):
        kind = rng.choice(["text", "text", "said", "said", "said", "list", "tag", "photos", "swatch", "tiles", "gap"])
        if kind == "said":                                  # what people write does hold emojis
            many = rng.choice([1, 1, 1, 2, 3])
            body = rng.choice([f"{emoji(rng, art, many)} {say(30)}", f"{say(30)} {emoji(rng, art, many)}", f"{say(12)} {emoji(rng, art, many)} {say(12)}", emoji(rng, art, many)])
        elif kind == "list":
            body = f'<span style="{row}gap:8px">{folder(rng, size * 1.4)}{say(24)}{drawing(rng, size, icons, "#888")}</span>'
        elif kind == "tag":
            body = f'<span style="{row}gap:7px"><i style="width:{size * .8:.0f}px;height:{size * .8:.0f}px;border-radius:{rng.choice([50, 50, 20])}%;background:{hue(rng)}"></i>{say(20)}</span>'
        elif kind == "photos":
            s = rng.randint(20, 90)
            body = f'<span style="{row}gap:6px">' + "".join(f'<img data-no="1" src="{rng.choice(photos)}" style="width:{s}px;height:{s}px;object-fit:cover">' for _ in range(rng.randint(1, 6))) + "</span>"
        elif kind == "swatch":
            body = swatches(rng, rng.randint(9, 34))
        elif kind == "tiles":
            s = rng.randint(24, 90)
            what = rng.choice(["app", "folder", "icon"])
            body = f'<span style="{row}gap:{s // 3}px">' + "".join(
                f'<span style="display:flex;flex-direction:column;align-items:center">{thing(rng, what, s, icons, plain, ink)}<small>{say(10)}</small></span>' for _ in range(rng.randint(2, 7))) + "</span>"
        else:
            body = say(50) if kind == "text" else "&nbsp;"
        lines.append(f'<div style="padding:{rng.randint(2, 7)}px 12px;white-space:nowrap">{body}</div>')
    return (f'<div style="width:{w}px;height:{h}px;overflow:hidden;background:{ground};color:{ink};font-size:{size}px;line-height:1.45;border-radius:{rng.choice([0, 6, 10])}px;'
            f'box-shadow:0 4px 18px #0006;display:flex;flex-direction:column">{bar}{tools if rng.random() < .85 else ""}<div style="display:flex;flex:1;min-height:0">'
            f'<div style="width:{rng.randint(130, 210)}px;flex:none;background:{side};overflow:hidden;white-space:nowrap">{left}</div>'
            f'<div style="flex:1;overflow:hidden">{"".join(lines)}</div></div></div>')


def desk(rng, text, fonts, icons, art, files, plain, photos, known, w=1920, h=1000):
    """A screen with windows on it, and at its foot the bar with the apps. Drawn larger, as sharp screens are."""
    zoom = rng.choice([1, 1, 1.25, 1.5, 2, 2, 2.3])
    W, H, face = w / zoom, h / zoom, rng.choice(fonts)
    ground = rng.choice([shade(rng, hue(rng), 50), "#1b1b1f", "#dfe5ec", f"url({rng.choice(files)}) center/cover"])
    size, some = rng.uniform(16, 40), []
    many = rng.choice([1, 2]) if W > 1100 else 1
    for i in range(many):
        ww = int(W / many - 16)
        some.append(f'<div style="position:absolute;left:{8 + i * W / many:.0f}px;top:{rng.randint(0, 22)}px">{window(rng, text, icons, art, plain, photos, known, ww, int(H - size * 1.7 - 24))}</div>')
    foot = "".join(app(rng, size, icons, plain) for _ in range(rng.randint(5, 14)))
    bar = (f'<div style="position:absolute;left:0;bottom:0;width:{W:.0f}px;height:{size * 1.5:.0f}px;background:{rng.choice(["#101820", "#e8ecf4", "#2b2b2bcc", "#ffffff88"])};'
           f'display:flex;align-items:center;justify-content:{rng.choice(["center", "flex-start"])};gap:{size * rng.uniform(.25, .8):.0f}px;padding:0 10px;box-sizing:border-box">{foot}</div>')
    return (f'<style>body{{height:{h}px;overflow:hidden}}</style><div style="position:relative;zoom:{zoom};width:{W:.0f}px;height:{H:.0f}px;overflow:hidden;background:{ground};'
            f"font:{rng.choice(face['weights'])} 13px '{face['family']}',sans-serif\">{''.join(some)}{bar}</div>"), h


def large(rng, text, fonts, icons, art, files, plain, photos, known, w=1920, h=1000):
    """Emojis of 36 to 150 pixels in cards, rows and headlines, with captions, and as large things that are none."""
    face, light = rng.choice(fonts), rng.random() < 0.65
    ground, ink = (css([rng.randint(235, 255) for _ in range(3)]), "#222") if light else (css([rng.randint(8, 50) for _ in range(3)]), "#eee")
    size = rng.choice([36, 40, 44, 48, 56, 64, 72, 84, 96, 110, 128, 150])
    card = rng.random() < 0.6
    out, used = [], 0
    room = size * rng.uniform(1.15, 2.4) + 8
    style = art[rng.choice(list(art))]
    while used < 1.02 * w * h / 1.1 and len(out) < 260:
        s = size * rng.uniform(.8, 1.2)
        if rng.random() < 0.15:
            style = art[rng.choice(list(art))]
        kind = "emoji" if rng.random() < 0.7 else rng.choice(["icon", "app", "folder", "photo", "word"])
        if kind == "emoji":
            what = f'<img src="{style[rng.choice(list(style))]}" style="height:{s:.0f}px;display:block">'
        elif kind == "photo":
            what = f'<img data-no="1" src="{rng.choice(photos)}" style="width:{s:.0f}px;height:{s:.0f}px;object-fit:cover;border-radius:{rng.choice([0, 8, 50])}%">'
        elif kind == "word":
            what = f'<b style="font-size:{s:.0f}px;line-height:1">{words(rng, text, 5, known)}</b>'
        else:
            what = thing(rng, kind, s, icons, plain, ink)
        caption = f'<span style="font-size:{rng.randint(11, 22)}px;white-space:nowrap;max-width:{room:.0f}px;overflow:hidden">{words(rng, text, 12, known)}</span>' if rng.random() < 0.6 else ""
        back = f"background:{rng.choice(['#8882', '#fff', hue(rng) + '55'])};border-radius:12px;" if card and rng.random() < 0.7 else ""
        tall = max(room, s + (34 if caption else 6))
        out.append(f'<div style="width:{room:.0f}px;height:{tall:.0f}px;margin:{rng.choice([2, 6, 10])}px;display:flex;flex-direction:{rng.choice(["column", "column", "column", "column-reverse"])};'
                   f'align-items:center;justify-content:center;overflow:hidden;{back}">{what}{caption}</div>')
        used += (room + 12) * (tall + 12)
    return (f'<style>body{{background:{ground}!important;height:{h}px;overflow:hidden}}</style><div style="display:flex;flex-wrap:wrap;height:{h}px;overflow:hidden;color:{ink};'
            f"font-family:'{face['family']}',sans-serif\">{''.join(out)}</div>"), h
