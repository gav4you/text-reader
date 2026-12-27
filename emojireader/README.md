# Emoji reader

Finds the emojis in a picture and says which they are, whoever drew them. It knows 1,306 emojis ([emojis.txt](emojis.txt)), all that are a single
character. Skin tones are read as the plain emoji. Flags of countries, families
and other emojis made of several characters are not read yet.

The text reader uses it for every emoji. It also works alone:

```python
from emojireader import EmojiReader

reader = EmojiReader()
reader.read(page)                                # every emoji in an RGB picture, with its place
reader.name(picture)                             # a picture of one emoji
reader.name(page, [(40, 18, 64, 42)])            # or places you know: left, top, right, bottom
# [Emoji(text='🚗', confidence=0.97, box=(40, 18, 64, 42))]
# name() gives the text None for an icon, a word or nothing
```

```
python -m emojireader page.png
python -m emojireader page.png --box 40 18 64 42
```

This folder needs only numpy, OpenCV and ONNX Runtime to read. To train it or
draw test pages it borrows fonts, words and icons from `training/` and
`benchmark/` next to it.

| | |
|---|---|
| `reader.py` | The reader |
| `finder.onnx` | What it learned about finding emojis |
| `model.onnx` | What it learned about naming them |
| `emojis.txt` | The emojis it can name |
| `training/styles.py` | The drawing styles it learns from, with their licences |
| `training/others.py` | Small things that are no emojis: logos, flags, buttons, pins |
| `training/finder.py` | How it learns to find them |
| `training/train.py` | How it learns to name them |
| `benchmark/pages.py` | Test pages that hold every emoji once, in any style |
| `tests/` | Its tests |

## How it works

1. **The finder** marks the middle and the size of every emoji on the page. It
   is small, about half a second for a page on one processor core, and started from a
   network that knew everyday pictures.
2. **The namer** looks at each place in colour and gives a chance to each emoji
   and to "not an emoji". It takes about 0.14 seconds an emoji. It starts from the
   picture half of OpenCLIP, which had learned from web pictures what a tiger or a
   trumpet looks like, however it is drawn. An emoji it is less than 35% sure of
   isn't reported.

The text reader puts what this finds among the words
([emojis.py](../textreader/emojis.py)). An emoji that only the line's reading
has is named here too ([namer.py](../textreader/namer.py)).

## How well it reads

SCORES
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

The namer takes about four hours on four processor cores, the finder about
three. The commands are at the top of [training/train.py](training/train.py)
and [training/finder.py](training/finder.py). What mattered most:

- Starting the namer from a network that already knew pictures, and moving the
  trained one part of the way back to where it started, which cost nothing on
  known drawing styles and won some on new ones.
- Giving the finder pages with much room on them. Trained on crowded pages only,
  it found 80% of the emojis on sparse ones, and 98% after.
- Showing the finder logos, flags, buttons and small photos that are no emojis.
  Without them it marked many on real web pages.
- What brought nothing: a third round for the namer, also with those logos and
  buttons, and averaging its answers over shifted views.
