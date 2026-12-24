"""The characters the reader knows. A new language adds its characters here."""
import string
from pathlib import Path

SYMBOLS = "–—‘’“”„…·•©®™°±×÷€£¥¢§¶←→↑↓›‹«»✓✕★☆⌘⇧▲▼▶½¼¾²³ªº¿¡µ−≤≥≈∞†‡"
ACCENTED = "".join(c for c in map(chr, range(0xC0, 0x180)) if c.isalpha() and c not in "ŉĿŀſĲĳ")
EMOJI = (Path(__file__).parent / "emoji.txt").read_text(encoding="utf-8").strip()
LATIN = list(dict.fromkeys(string.printable[:94] + SYMBOLS + ACCENTED + EMOJI + " "))
