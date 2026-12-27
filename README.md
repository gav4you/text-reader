# text-reader

Reads the words in screenshots and page designs, and says where each one is.
It starts from open-source readers and is trained further on lines drawn for
the purpose, so it can keep learning: new fonts, new symbols, new languages.

It reads English and other Latin-letter text, numbers, symbols and most
emojis. It does not read Hebrew or other scripts yet.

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

Scored once, on 40 made-up pages whose fonts, words, icons, photos and emoji
drawings were kept out of training and out of every choice made along the way.
It was scored with version 0.2, before the word list and the larger recogniser
(both below) were added, so it is without them.
"Blurred" is the same page shrunk to 70%, enlarged again and saved as a poor
JPEG. A word counts only if every character is right.

| Picture | Reader | Words right | Words on photos | Emojis | Wrong or extra words | Icons misread as words | Seconds a page |
|---|---|---|---|---|---|---|---|
| clean | **this reader** | 99.9% | 99.9% | 65.6% | 187 | 10 of 1484 | 17 |
| clean | this reader, one size | 99.8% | 99.3% | 67.5% | 172 | 10 of 1484 | 5 |
| clean | its first version | 99.9% | 99.8% | 35.7% | 238 | 16 of 1484 | 15 |
| clean | PP-OCRv6 small | 96.1% | 98.6% | 0% | 488 | 222 of 1484 | 6 |
| clean | PP-OCRv6 at two sizes + Tesseract | 97.2% | 98.6% | 0% | 381 | 110 of 1484 | 21 |
| clean | Tesseract | 94.4% | 60.4% | 0% | 2012 | 512 of 1484 | 2 |
| blurred | **this reader** | 97.7% | 94.1% | 50.9% | 335 | 8 of 1484 | 15 |
| blurred | this reader, one size | 97.4% | 93.2% | 49.2% | 355 | 10 of 1484 | 5 |
| blurred | its first version | 97.0% | 92.7% | 25.3% | 359 | 6 of 1484 | 15 |
| blurred | PP-OCRv6 small | 92.0% | 92.4% | 0% | 592 | 184 of 1484 | 6 |
| blurred | PP-OCRv6 at two sizes + Tesseract | 91.8% | 91.1% | 0% | 500 | 116 of 1484 | 19 |
| blurred | Tesseract | 79.3% | 29.8% | 0% | 2520 | 422 of 1484 | 2 |

There are 6,030 plain words, 1,176 on photos and 585 with an emoji. Times are on
one processor core. Every number is in `benchmark/results/test.json`.

What the table does not show:

- **On ordinary clean text there is little to win.** Most of the clean words
  PP-OCRv6 misses share a line with an emoji, and some are short numbers it
  turns upside down. The real gains are blurred text, icons taken for words,
  and lines with emojis.
- **Emojis have got better since, but are far from done.** The emoji reader (below) was
  replaced after that test, and now finds emojis by itself. How well it does depends on who
  drew them. On pages that hold every emoji once it names these shares right:

  | Drawn by | Clean | Blurred |
  |---|---|---|
  | Microsoft and Google, which it learned from | 98.5% to 99.3% | 93.6% to 95.8% |
  | Samsung | 92.7% | 77.6% |
  | Twemoji (X, Discord) | 89.5% | 79.8% |
  | Apple | 87.6% | 71.8% |
  | WhatsApp, Facebook, Messenger | 84.2% to 85.9% | 68.4% to 72.3% |

  It is weaker on Toss Face and OpenMoji, and reads hardly any emoji drawn as a black
  outline. [Its own page](emojireader/README.md#how-well-it-reads) has every style, what these
  numbers leave out and what it still gets wrong.
- **The pages are made up,** and real ones are harder. On 18 practice pictures
  of real web pages (4,039 words) this version reads 99.8% when clean, against
  PP-OCRv6's 98.9%, and 99.3% against 97.8% when blurred. These pictures were
  looked at while improving the reader, so expect a little less on pages of
  your own. It also reports more wrong or extra words there (344 against 294
  when clean), though more than half of those that only it reports are arrows
  and dots between links, which are there but not in the answers, or round
  buttons read as an emoji. `python -m benchmark.real` draws such pages.
- **Codes, addresses and foreign names are harder than ordinary words.** On nine
  practice pages of only those (2,303 words) it reads 97.0% when clean and 87.7%
  when blurred. The version before had 94.2% and 81.2%. Foreign names with
  accents are the worst: when blurred, one in three is wrong. Those pages were drawn from
  the same made-up kinds of words as the training lines and used to choose the settings, so
  expect less elsewhere. `training.lines --codes` draws lines of such words.
- **It is slow:** about 25 seconds on one processor core for such a page, against
  5 for PP-OCRv6. `scales=(1,)` and `second=None` each make it faster.
- **Tesseract corrected nothing** as a helper on the practice pages, so it is off by default. It may
  earn its place with languages this model has not learned.

## How it works

Before anything else it finds out [which way up the picture is](textreader/turn.py). A page
photographed on its side was read as nothing at all. The way up was right for 139 of 144
turned practice pictures, and none of 172 upright practice pages was turned. It takes about
two seconds. `TextReader(turn=False)` does without it.

Five networks and a word list, all run on the processor:

1. **The line finder** marks where lines are. Both finders started as PP-OCRv6's own.
   The one that leads works at double size. It was trained to still see lines that a
   camera has blurred, and otherwise to answer as PP-OCRv6's does. The other was
   trained to notice emojis, works at the picture's own size and fills in.
   On photos of random letters taken out of focus on purpose (six practice photos for
   each step), letters read right went from 61% to 86% at one step of blur and from none
   to 50% at the next, where 5% were read wrong. Two steps on, nearly nothing is read.
   On twenty ordinary practice pages the score stayed about the same: 5,110 of 5,136 words
   before and after when clean, and 9,846 and 9,847 of 10,272 over two kinds of blur.
2. **The recogniser** reads each line, letters and emojis alike.
3. **The larger recogniser** reads a line again when the first one is unsure of a
   letter, or saw an apostrophe, curly quotes, a dash or a hyphen between two
   numbers. That is a quarter to a third of the lines on real pages.
   The surer reading of each word wins, and a listed word is preferred to one
   that isn't. `TextReader(second=None)` does without it.
   Where the up to four readings of a word (two sizes, two recognisers) still
   differ, the larger recogniser also reads the lines it hasn't seen yet. Each
   reading is then tried on every strip the word was read from, and the one that
   fits them all best wins ([evidence.py](textreader/evidence.py)).
4. **The emoji reader** looks for emojis on the whole page, in colour, and says which
   they are. What it finds takes its place among the words. It also has a second look at
   emojis that only the recogniser saw, to name them or leave an icon unread. It is an
   engine of its own, with its own folder, two networks, tests and training:
   [emojireader/](emojireader/README.md).
5. **The word list** settles letters the recogniser is unsure of: a doubtful
   "canvoys" becomes "convoys" if the picture allows it. It is English; use
   `TextReader(language=None)` to read letters only. It leaves alone words
   with an apostrophe or hyphen, mixed capitals ("iPhone") and short words in
   capitals ("API").

[checks.py](textreader/checks.py) can go over the words afterwards. `check(words)` adds up a
receipt and tries the check digits of card, book and bank account numbers. It confirms the
numbers that agree and points at those that may be misread. It never changes one.

`reader.read(picture, unsure=True)`, or `--unsure`, also gives the words that are otherwise
dropped, and `word.unsure` tells which ones a person should look at. Without it a word below 0.5 is
left out without a sign. Words must reach 0.95 to count as sure and numbers 0.98. On 40 practice photos of random letters, up to
badly out of focus (steps 5 to 8), 1 of the 24 words called sure was wrong, against 75 of 116 of the others. A missing
full stop is the mistake that still passes as sure most often: "2.5" read as "25". `hard_to_read(words)` in checks.py
tells when a third or more are unsure, so that a sharper picture can be asked for.

Some look-alikes are settled by their neighbours:

- A small l among capitals is read as I ("VIl", "FlFA"), except in formulae
  such as "HCl", and so is one that stands alone ("l already").
- A lone "|" before a small letter, and the l of "Al tools", become I only if the
  recogniser gave I some chance. In many fonts the two look the same, so the
  first name Al now and then turns into "AI".
- An a becomes "@" in what looks like an address ("teamasite.org"), if "@" had
  some chance.
- A minus between two years becomes a dash, "#" before an amount of money "$",
  and the last mark of 59°54'48"N a double quote.
- A hyphen between two numbers ("9-17") becomes a dash if the recogniser gave the
  dash some chance, but not in "555-1234" or "90210-1234". In typewriter fonts with
  long hyphens other numbers can get a dash by mistake.
- In "they'11" the two ones become letters, and in "Ox1ABE" the O a zero.
- An apostrophe inside a word is typeset ("it’s") or plain ("it's"), and the two
  look much alike. When a page has five or more, they decide together, and the fewer there
  are, the surer they must be. On 16 practice pages full of them the reader gets 988 of
  993 typeset words and 992 of 994 plain ones right, and 913 and 962 when blurred. A page that mixes both kinds comes
  out with one, and on a page with only a few, typeset ones are often read as plain.
- "942 PM" becomes "9:42 PM", because a blur often takes the colon. So "Room 215
  PM session" comes out wrong.
- A number that stands clearly apart from the word before it is parted from it.
- A space in a number or an address ("SKU-67 152", "http: //t.co") goes out when the
  recogniser was unsure of it and it is hardly wider than the widest gap between two
  letters of that line. In "Dec 26 2026" a real space can be just as narrow, so a
  row of numbers may still run together, above all a blurred one or one full of 1s and 7s.
- "Ialready" becomes "I already" when the I stands apart and the rest is a listed word.
  Names like Ireland and Iran are on a short list of exceptions; one that isn't there could
  be parted. "Richarď's" becomes "Richard's", and so would a real "Loď's" lose its accent.

With the first models, on 60 practice pages, the word list cut the missed blurred words from 177 to 126
of 9,026, and on photos from 152 to 86 of 1,787. Two warnings. Nearly every word
on those pages is in the list, so real pages will gain less. And a name can be
turned into the word it resembles: on small blurred lines of 153 names, brands
and abbreviations picked after the settings were fixed, it broke 5 words that
had been read right ("Quito" became "Quite") and repaired 14, out of 4,059. On 12 practice pages
full of such words it changed one miss of 1,967.

## Train it

You need Chromium and Debian's `wamerican` word list. No graphics card is
needed: everything here was trained on four processor cores.

```
pip install -e .[train]
playwright install chromium                                   # or set CHROMIUM to one you have
python -m training.fonts                                      # downloads the fonts
python -m training.photos                                     # and photos to draw on
```

The recogniser, about four hours over four rounds:

```
python -m training.lines --pages 480 --seed 1                 # draws lines into work/train
python -m training.lines --pages 12 --seed 900 --group dev --out work/dev
python -m training.train --minutes 60                         # downloads the starting model, writes work/model.pt
python -m training.export work/model.pt                       # writes the model the reader uses
```

`--start work/model.pt` goes on from an earlier round. `training.blend`
averages a trained model with its donor or with an earlier round, which can win
back something the training lost; both models here
are such averages. Watch the memory: on Linux, running the training with jemalloc
(`LD_PRELOAD=libjemalloc.so.2`) keeps it near 3 GB.

The larger recogniser is trained the same way from a larger donor, on the same
lines, in rounds of one to two hours. Its numbers are saved with 16 bits, which
halves the file. The last round was on lines drawn with
`training.lines --marks 0.2`, which have more typeset apostrophes and dashes,
because it read nearly all of those as plain ones:

```
python -m training.train --donor work/medium --emoji 0.1 --rate 4e-4 --minutes 105 --out work/large.pt
python -m training.blend work/large.pt --with work/earlier.pt --donor work/medium --out work/larger.pt
python -m training.export work/larger.pt --half --donor work/medium --out textreader/models/latin-large.onnx
```

Both were then trained for another round or two on lines with many codes, addresses and
foreign names, which they read worst. The recogniser forgets whatever such lines
lack: a round with few emojis halved the mistakes in codes and lost a quarter of the
emojis that had been right. So give it both kinds, and score every kind of page after
each round:

```
python -m training.lines --pages 420 --seed 97 --codes 0.18 --marks 0.07 --emoji 0.04 --icons 0.06 --out work/codes
python -m training.lines --pages 300 --seed 98 --codes 0.10 --marks 0.05 --emoji 0.40 --icons 0.10 --out work/emojis
python -m training.train --start work/model.pt --data work/codes work/emojis --rate 3e-4 --minutes 100 --out work/next.pt
```

The line finder, about an hour:

```
python -m training.lines --whole --pages 200 --out work/pages
python -m training.lines --whole --pages 8 --seed 900 --group dev --out work/pages-dev
python -m training.finder train --minutes 60 && python -m training.finder export
```

The one that leads, about two hours. The commands are at the top of `training/finder.py`. The words
of some lines are drawn far apart, or it learns to join the cells of a table when they are blurred.

The emoji reader is trained separately: see [emojireader/README.md](emojireader/README.md).

Then compare. Make choices on the `dev` pages only, and draw new `test` pages
with `--first` for one final score, because pages 0 to 59 have been used:

```
python -m benchmark.pages --group dev
python -m benchmark.run work/bench/dev.pkl --readers ours tesseract ppocr merged
python -m benchmark.pages --group test --first 60 --count 40
```

`--words unlisted` draws pages of names, invented words, "we'll", "sign-up",
"PayBridge", "API" and addresses instead, which a word list can't help with.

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

---

## Sponsors

If this project saves you time, consider [sponsoring my work on GitHub](https://github.com/sponsors/gav4you) to help keep it actively maintained.

<p align="center">
  <a href="https://github.com/sponsors/gav4you">
    <img src="https://raw.githubusercontent.com/gav4you/sponsors/main/sponsors.svg" alt="Sponsors" />
  </a>
</p>
