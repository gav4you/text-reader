"""Small coloured things that are no emojis: logos, flags, file icons, buttons, pins and little photos.

Licences: Logos and Cryptocurrency icons (CC0-1.0), Flag Icons, Circle Flags,
VSCode Icons, Devicon and Skill Icons (MIT). The logos are the marks of their owners. They are
used to train on, never included here.
"""
import json

from training.fonts import package

from .styles import data_url

SETS = ("logos", "flag", "circle-flags", "vscode-icons", "cryptocurrency-color", "devicon", "skill-icons")
BLUES = ("#2563eb", "#3366cc", "#0d6efd", "#0f9d76", "#d9480f", "#9333ea", "#be123c", "#0e7490", "#ca8a04", "#444", "#888", "#e5383b", "#2b9348")


def coloured(rng, most=700):
    """Up to `most` drawings from each set, as data URLs."""
    out = []
    for name in SETS:
        d = json.loads(package(f"@iconify-json/{name}")[0]["icons.json"])
        keep = sorted(k for k, v in d["icons"].items() if not v.get("hidden"))
        for v in (d["icons"][k] for k in rng.sample(keep, min(most, len(keep)))):
            w, h = v.get("width", d.get("width", 16)), v.get("height", d.get("height", 16))
            if w < 2.2 * h:                               # not whole names
                out.append(data_url((f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                                     f'viewBox="0 0 {w} {h}">{v["body"]}</svg>').encode()))
    return out


def widget(rng, size):
    """Something small that pages are made of, `size` pixels high: SVG that shows as it stands."""
    a, b, ink = rng.choice(BLUES), rng.choice(BLUES), rng.choice(["#fff", "#fff", "#f8f9fa", "#111"])
    n, thick = rng.randint(1, 99), rng.uniform(1.5, 4)
    kind = rng.choice(["radio", "radio", "check", "toggle", "chevron", "chevron", "round", "broken", "pin", "badge", "dash", "slider", "bars", "ring",
                       "image", "dots", "tag", "card"])
    wide = 24
    if kind == "radio":
        r = rng.uniform(2.5, 6)
        body = rng.choice([f'<circle cx="12" cy="12" r="10" fill="{a}"/><circle cx="12" cy="12" r="{r}" fill="{ink}"/>',
                           f'<circle cx="12" cy="12" r="10" fill="{ink}" stroke="{a}" stroke-width="{thick}"/><circle cx="12" cy="12" r="{r}" fill="{a}"/>',
                           f'<circle cx="12" cy="12" r="10" fill="none" stroke="{a}" stroke-width="{thick}"/>'])
    elif kind == "check":
        body = f'<rect x="2" y="2" width="20" height="20" rx="{rng.randint(0, 6)}" fill="none" stroke="{a}" stroke-width="{thick}"/>'
        if rng.random() < 0.3:
            body += f'<rect x="7" y="7" width="10" height="10" fill="{a}"/>'
    elif kind == "toggle":
        wide, x = 44, rng.choice([12, 32])
        body = (f'<rect width="44" height="24" rx="{rng.choice([12, 12, 4, 0])}" fill="{rng.choice([a, "#ccc", "#555"])}"/>' +
                rng.choice([f'<circle cx="{x}" cy="12" r="9.5" fill="{ink}"/>', f'<rect x="{x - 10}" y="2" width="20" height="20" rx="3" fill="{ink}"/>']))
    elif kind in ("chevron", "round"):
        turn = rng.choice([0, 90, 180, 270])
        line = f'<path d="M5 8.5l7 7 7-7" transform="rotate({turn} 12 12)" fill="none" stroke="{a if kind == "chevron" else ink}" stroke-width="{thick}"/>'
        body = line if kind == "chevron" else f'<circle cx="12" cy="12" r="12" fill="{a}"/><g transform="translate(5 5) scale(.58)">{line}</g>'
    elif kind == "broken":
        body = ('<path d="M3 2h13l5 5v15H3z" fill="#c4dcf5" stroke="#999"/><path d="M16 2v5h5" fill="#fff" stroke="#999"/>'
                '<path d="M3 22v-4l5-6 5 5 3-3 5 5v3z" fill="#4caf50"/><circle cx="9" cy="8" r="2" fill="#fff"/>')
    elif kind == "pin":
        inside = rng.choice([f'<circle cx="12" cy="9" r="3.5" fill="{ink}"/>', f'<text x="12" y="13" font-size="9" text-anchor="middle" font-family="sans-serif" fill="{ink}">{n % 10}</text>'])
        body = f'<path d="M12 23C6 15 4 12 4 9a8 8 0 0116 0c0 3-2 6-8 14z" fill="{a}"/>{inside}'
    elif kind in ("badge", "tag", "card"):
        wide = rng.randint(24, 46)
        text = {"badge": str(n) + rng.choice(["", "", "+"]), "tag": rng.choice(["NEW", "PRO", "A", "B", "HD", "%", "?", "i"]), "card": ""}[kind]
        body = (f'<rect width="{wide}" height="24" rx="{rng.choice([3, 6, 12])}" fill="{a}"/>' + (f'<rect y="5" width="{wide}" height="5" fill="{b}"/>' if kind == "card" else
                f'<text x="{wide / 2}" y="17" font-size="{rng.randint(12, 16)}" font-weight="700" text-anchor="middle" font-family="sans-serif" fill="{ink}">{text}</text>'))
    elif kind == "dash":
        body = f'<rect x="{rng.uniform(1, 6)}" y="{12 - thick / 2}" width="{rng.uniform(10, 17)}" height="{thick}" fill="{rng.choice(["#222", "#666", "#aaa", a])}"/>'
    elif kind == "slider":
        wide = 60
        body = (f'<rect y="{12 - thick / 2}" width="60" height="{thick}" rx="2" fill="#ccc"/><rect y="{12 - thick / 2}" width="30" height="{thick}" rx="2" fill="{a}"/>'
                f'<circle cx="30" cy="12" r="{rng.uniform(5, 9)}" fill="{rng.choice([a, "#fff"])}" stroke="{a}"/>')
    elif kind == "bars":
        body = "".join(f'<rect x="{i * 5 + 1}" y="{24 - h}" width="3.5" height="{h}" fill="{rng.choice([a, b])}"/>' for i, h in enumerate(rng.choices(range(5, 24), k=5)))
    elif kind == "ring":
        body = (f'<circle cx="12" cy="12" r="9" fill="none" stroke="#ccc" stroke-width="{thick}"/>'
                f'<circle cx="12" cy="12" r="9" fill="none" stroke="{a}" stroke-width="{thick}" stroke-dasharray="{rng.randint(8, 48)} 60"/>')
    elif kind == "dots":
        body = "".join(f'<circle cx="{x}" cy="12" r="2.4" fill="{a}"/>' for x in (4, 12, 20))
    else:
        body = f'<rect width="24" height="24" fill="#ddd"/><path d="M2 20l6-8 5 5 4-4 5 7z" fill="{rng.choice(["#aaa", "#888", a])}"/><circle cx="17" cy="7" r="2.5" fill="#aaa"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} 24" style="width:{size * wide / 24:.1f}px;height:{size:.1f}px;'
            f'vertical-align:-0.2em">{body}</svg>')


def picture(photo, size, rng):
    """A photo as small as an avatar or a thumbnail."""
    return (f'<img data-no="1" src="{photo}" style="width:{size * rng.choice([1, 1, 1.4]):.0f}px;height:{size:.0f}px;object-fit:cover;'
            f'border-radius:{rng.choice(["50%", "50%", "4px", "0"])};vertical-align:-0.2em">')

