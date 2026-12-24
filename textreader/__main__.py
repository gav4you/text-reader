"""python -m textreader PICTURE [--json]"""
import argparse
import json
from dataclasses import asdict

from PIL import Image

from . import TextReader

p = argparse.ArgumentParser(prog="textreader")
p.add_argument("picture")
p.add_argument("--json", action="store_true", help="words with boxes and confidence")
p.add_argument("--tesseract", action="store_true", help="also ask Tesseract, when it is installed")
a = p.parse_args()
words = TextReader(tesseract=a.tesseract).read(Image.open(a.picture))
if a.json:
    print(json.dumps([asdict(w) for w in words], ensure_ascii=False, indent=1))
else:
    for w in words:
        print(f"{w.confidence:.2f}  {w.text}")
