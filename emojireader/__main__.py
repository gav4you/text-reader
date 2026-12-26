"""python -m emojireader PICTURE [--box LEFT TOP RIGHT BOTTOM]..."""
import argparse

from PIL import Image

from . import EmojiReader

p = argparse.ArgumentParser(prog="emojireader")
p.add_argument("picture")
p.add_argument("--box", type=float, nargs=4, action="append", help="where an emoji is; without it the whole picture is one emoji")
a = p.parse_args()
for text, sure in EmojiReader().name(Image.open(a.picture).convert("RGB"), a.box):
    print(f"{sure:.2f}  {text or 'not an emoji'}")
