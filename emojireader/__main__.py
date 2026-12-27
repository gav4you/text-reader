"""python -m emojireader PICTURE [--box LEFT TOP RIGHT BOTTOM]..."""
import argparse

import numpy as np
from PIL import Image

from . import EmojiReader

p = argparse.ArgumentParser(prog="emojireader")
p.add_argument("picture")
p.add_argument("--box", type=float, nargs=4, action="append", help="where an emoji is; without it the reader looks for them itself")
a = p.parse_args()
page, reader = np.asarray(Image.open(a.picture).convert("RGB")), EmojiReader()
for e in reader.name(page, a.box) if a.box else reader.read(page):
    print(f"{e.confidence:.2f}  {e.text or 'not an emoji'}  {' '.join(str(round(v)) for v in e.box)}")
