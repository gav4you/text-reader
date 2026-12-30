"""The result of TXT-002, added up from what each reader got right in each picture.

    python3 table.py

It can't read the pictures again: most of them aren't ours to publish, and each was read once. It adds up the
counts, one line for each picture in first-reading.json, and says whether the prediction was right. It fails when
the README gives another number."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
READERS = {"ours": "This reader", "then": "26 December", "ppocr": "PP-OCRv6 small", "tesseract": "Tesseract"}
EXPECTED = {   # words right in per cent, from the prediction, and the name of the row
    "sroie": (88, 92, "Scanned receipts"), "cord": (89, 94, "Photographed receipts"), "cord-blur": (87, 93, "The same, blurred"),
    "signs": (40, 48, "Signs and labels in photos"), "mac": (98.5, 99.9, "Mac screens"), "windows": (95.5, 98.5, "Windows screens"),
    "slides": (98, 99.5, "Slides"), "codes": (98, 99, "Drawn names, prices, codes, addresses"), "codes-blur": (89.5, 92.5, "The same, blurred"),
    "pages": (99.5, 100, "Made-up web pages, plain words"), "pages-blur": (98.5, 99.6, "The same, blurred")}


def spread(pictures: list) -> tuple[float, float]:
    """What other pictures of the same kind might give: 95 of 100 random draws from these lie between the two."""
    draw = random.Random(2026)
    shares = sorted(100 * sum(p[2] for p in some) / sum(p[1] for p in some)
                    for some in (draw.choices(pictures, k=len(pictures)) for _ in range(4000)))
    return shares[100], shares[-101]


def main() -> int:
    sets, readme, wrong = json.loads((HERE / "first-reading.json").read_text()), (HERE / "README.md").read_text(), 0
    print("| | Pictures | Words |", " | ".join(READERS.values()), "| Other pictures might give | Expected |")
    print("|---|---|---|" + "---|" * (len(READERS) + 2))
    for name, (low, high, title) in EXPECTED.items():
        pictures = sets[name]["pictures"]                      # each: its name, its words, and how many each reader got right
        words = sum(p[1] for p in pictures)
        right = [100 * sum(p[2 + i] for p in pictures) / words for i in range(len(READERS))]
        missed = words - sum(p[2] for p in pictures)
        a, b = spread(pictures)
        verdict = "yes" if low <= round(right[0], 1) <= high else "**more**" if right[0] > high else "**less**"
        row = (f"| {title} | {len(pictures)} | {words:,} | **{right[0]:.1f}%** | "
               + " | ".join(f"{r:.1f}%" for r in right[1:]) + f" | {a:.1f} to {b:.1f}% | {low} to {high}%: {verdict} |")
        print(row)
        if row not in readme:
            wrong += 1
            print("  this row isn't in the README", file=sys.stderr)
        if max(right[1:]) > right[0]:
            wrong += 1
            print("  another reader is ahead here", file=sys.stderr)
        if sum(sets[name]["misses"].values()) != missed:
            print(f"  {missed} words missed, {sum(sets[name]['misses'].values())} have a cause", file=sys.stderr)
    for name in ("pages", "pages-blur"):
        icons = sets[name]["icons"]
        print(f"{EXPECTED[name][2]}: of {icons['icons']} icons read as something:", ", ".join(f"{t} {icons[q]}" for q, t in READERS.items()))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
