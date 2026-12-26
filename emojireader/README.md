# Emoji reader

Says which emoji a picture shows, whoever drew it, or that it is an icon and no
emoji. It knows 1,306 emojis ([emojis.txt](emojis.txt)), all that are a single
character. Skin tones are read as the plain emoji. Flags of countries, families
and other emojis made of several characters are not read yet.

The text reader uses it for the emojis on a line. It also works alone:

```python
from emojireader import EmojiReader

reader = EmojiReader()
reader.name(picture)                             # an RGB picture of one emoji
reader.name(page, [(40, 18, 64, 42)])            # or places on a page: left, top, right, bottom
# [Emoji(text='🚗', confidence=0.97)]            text is None for an icon, a word or nothing
```

```
python -m emojireader picture.png --box 40 18 64 42
```

This folder needs only numpy, OpenCV and ONNX Runtime to read. To train it or
draw test pages it borrows fonts, words and icons from `training/` and
`benchmark/` next to it.

| | |
|---|---|
| `reader.py` | The reader |
| `model.onnx` | What it learned |
| `emojis.txt` | The emojis it can name |
| `training/styles.py` | The drawing styles it learns from, with their licences |
| `training/train.py` | How it learns |
| `benchmark/pages.py` | Test pages that hold every emoji once, in any style |
| `tests/` | Its tests |

## How it works

One network looks at a square of colour picture and gives a chance to each emoji
and to "not an emoji". It starts from the picture half of OpenCLIP, which had
learned from web pictures what a tiger or a trumpet looks like, however it is
drawn. The text reader weighs in its own opinion before it decides
([namer.py](../textreader/namer.py)).

## Test it on a style

```
python -m emojireader.benchmark.pages twemoji --out work/bench/emojis.pkl
python -m benchmark.run work/bench/emojis.pkl --readers ours
```

Instead of `twemoji`, `openmoji` or another style it can fetch, give a font file
or a folder of pictures named after the emoji's number, such as `1f600.png`.
That is how to test emojis whose makers don't let others pass them on, such as
Apple's: use your own copy, and neither commit it nor train on it.

## Train it

About four hours on four processor cores. The commands are at the top of
[training/train.py](training/train.py). Two things mattered most: starting from
a network that already knew pictures, and moving the trained one part of the way
back to where it started, which cost nothing on known drawing styles and won
some on new ones.
