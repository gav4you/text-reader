# text-reader

Reads the words in screenshots and page designs, and says where each one is.
It starts from open-source readers and is trained further on lines drawn for
the purpose, so it can keep learning: new fonts, new symbols, new languages.

It reads English and other Latin-letter text, numbers, symbols and, so far
weakly, emojis. It does not read Hebrew or other scripts yet.

## Use it

```
pip install -e .
python -m textreader page.png            # words with confidence
python -m textreader page.png --json     # with boxes
```

```python
from PIL import Image
from textreader import TextReader

reader = TextReader()
for word in reader.read(Image.open("page.png")):
    print(word.text, word.box, word.confidence)
```

A picture is read at its own size and at double size, and the two are joined.
`TextReader(scales=(1,))` reads once and takes about a third of the time.
`TextReader(tesseract=True)`, or `--tesseract`, also asks
[Tesseract](https://github.com/tesseract-ocr/tesseract) if it is installed.

## How well it reads

Scored once, on 20 made-up pages whose fonts, words, icons, photos and emoji
drawings were kept out of training and out of every choice made along the way.
"Blurred" is the same page shrunk to 70%, enlarged again and saved as a poor
JPEG. A word counts only if every character is right.

| Picture | Reader | Words right | Words on photos | Emojis | Icons misread as words | Seconds a page |
|---|---|---|---|---|---|---|
| clean | **this reader** | 99.9% | 99.5% | 33.9% | 6 of 904 | 20 |
| clean | this reader, one size | 99.9% | 99.5% | 36.5% | 8 of 904 | 6 |
| clean | PP-OCRv6 small | 97.7% | 98.6% | 0.5% | 170 of 904 | 7 |
| clean | PP-OCRv6 at two sizes + Tesseract | 98.6% | 100% | 0.5% | 92 of 904 | 26 |
| clean | Tesseract | 96.4% | 75.8% | 0% | 338 of 904 | 2 |
| blurred | **this reader** | 96.3% | 92.9% | 24.3% | 8 of 904 | 19 |
| blurred | this reader, one size | 96.1% | 92.9% | 23.3% | 8 of 904 | 6 |
| blurred | PP-OCRv6 small | 92.3% | 94.2% | 0% | 110 of 904 | 7 |
| blurred | PP-OCRv6 at two sizes + Tesseract | 92.0% | 92.0% | 0% | 92 of 904 | 24 |
| blurred | Tesseract | 74.2% | 36.3% | 0% | 326 of 904 | 2 |

There are 3,254 plain words, 364 on photos and 189 with an emoji. Times are on
one processor core. Every number is in `benchmark/results/test.json`.

What the table does not show:

- **On ordinary clean text there is little to win.** PP-OCRv6 missed 76 plain
  words, but 53 of them share a line with an emoji and about ten are short
  numbers it turned upside down. The real gains are blurred text, icons taken
  for words, and lines with emojis.
- **Emojis are weak.** About two in three are missed or named wrongly, mostly
  because the line finder, which is not trained here, does not see them.
- **Words on blurred photos** are no better than PP-OCRv6's.
- **The pages are made up.** They are drawn by a browser, like the training
  lines, so real pictures can be harder.
- **Tesseract corrected nothing** as a helper, so it is off by default. It may
  earn its place with languages this model has not learned.

## Train it

You need Chromium and Debian's `wamerican` word list. No graphics card is
needed: the model here took three rounds, about three hours in all, on four
processor cores.

```
pip install -e .[train]
playwright install chromium                                   # or set CHROMIUM to one you have
python -m training.fonts                                      # downloads the fonts
python -m training.lines --pages 480 --seed 1                 # draws lines into work/train
python -m training.lines --pages 12 --seed 900 --group dev --out work/dev
python -m training.train --minutes 60                         # downloads the starting model, writes work/model.pt
python -m training.export work/model.pt                       # writes the model the reader uses
```

`--start work/model.pt` goes on from an earlier round. `training.blend`
averages a trained model with its donor, which can win back something the
training lost. Watch the memory: on Linux, running the training with jemalloc
(`LD_PRELOAD=libjemalloc.so.2`) keeps it near 3 GB.

Then compare it. Make choices on the `dev` pages only, and keep the `test`
pages for one final score:

```
python -m benchmark.pages --group dev
python -m benchmark.run work/bench/dev.pkl --readers ours tesseract ppocr merged
```

## Add a language

1. Add its letters to `training/charset.py`. `training/donor.py` keeps what the
   model knows and adds room for them.
2. Add fonts that have those letters to `training/fonts.py`, some for training
   and different ones for `dev` and `test`.
3. Give `training/words.py` a word list for it.
4. Draw lines, train with `--start`, and compare as above.

For a right-to-left language such as Hebrew, the lines must also be labelled in
the order they are seen, and turned back into reading order after recognition.
That part is not written yet.

## Where it comes from

`DONORS.md` lists every project this builds on, with licences. The code and the
model are under Apache-2.0; see `LICENSE` and `NOTICE`.
