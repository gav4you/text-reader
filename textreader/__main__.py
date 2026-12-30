"""python -m textreader PICTURE [--json]"""
import argparse
import json
import sys
from dataclasses import asdict

from PIL import Image

from . import TextReader
from .checks import hard_to_read

p = argparse.ArgumentParser(prog="textreader")
p.add_argument("picture")
p.add_argument("--json", action="store_true", help="words with boxes and confidence")
p.add_argument("--tesseract", action="store_true", help="also ask Tesseract, when it is installed")
p.add_argument("--unsure", action="store_true", help="also give the words it would drop, and mark every unsure one with a ?")
a = p.parse_args()
words = TextReader(tesseract=a.tesseract).read(Image.open(a.picture), a.unsure)
if a.unsure and hard_to_read(words):
    print("Hard to read: at least a third of the words are unsure. A sharper picture would help.", file=sys.stderr)
if a.json:
    print(json.dumps([{**asdict(w), "unsure": w.unsure} for w in words], ensure_ascii=False, indent=1))
else:
    for w in words:
        print(f"{w.confidence:.2f}{'?' if a.unsure and w.unsure else ' '} {w.text}")
