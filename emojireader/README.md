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
# [Emoji(text='🚗', confidence=0.97, box=(40, 18, 64, 42), faint=False)]
# faint: the finder hardly noticed it, so where anything else was read clearly, that is right
# name() gives the text None for an icon, a word or nothing
```

```
python -m emojireader page.png
python -m emojireader page.png --box 40 18 64 42
```

This folder needs only numpy, OpenCV and ONNX Runtime to read, and Pillow for the
command. To train it or draw test pages it borrows fonts, words and icons from
`training/` and `benchmark/` next to it, and needs what [the main page](../README.md)
says to install for training.

| | |
|---|---|
| `reader.py` | The reader |
| `finder.onnx` | What it learned about finding emojis |
| `model.onnx`, `model-1.data`, `model-2.data` | What it learned about naming them, in parts because GitHub takes no file over 100 MB. They must lie in one folder |
| `emojis.txt` | The emojis it can name |
| `training/styles.py` | The drawing styles it learns from, with their licences |
| `training/others.py` | Small things that are no emojis: logos, flags, buttons, pins |
| `training/empty.py` | Fetches photos and receipts without emojis, for the finder |
| `training/finder.py` | How it learns to find them |
| `training/train.py` | How it learns to name them |
| `benchmark/pages.py` | Test pages that hold every emoji once, in any style |
| `benchmark/alike.py` | Test pages of text that looks like emojis and emojis that look like text, and a count of the mix-ups |
| `tests/` | Its tests |

## How it works

1. **The finder** marks the middle and the size of every emoji on the page. It
   is small, about a second for a page on one processor core, and started from a
   network that knew everyday pictures.
2. **The namer** looks at each place in colour and gives a chance to each emoji
   and to "not an emoji". It is two networks, a smaller and a larger one, whose
   answers are averaged: together they know more than either alone. That takes
   about 0.3 seconds an emoji on one processor core, 0.14 on four. Both start from
   the picture half of OpenCLIP, which had learned from web pictures what a tiger
   or a trumpet looks like, however it is drawn. An emoji they are less than 35%
   sure of isn't reported, and where the finder hardly noticed something, one
   they are less than 80% sure of.

The text reader puts what this finds among the words
([emojis.py](../textreader/emojis.py)). An emoji that only the line's reading
has is named here too ([namer.py](../textreader/namer.py)).

## How well it reads

Each page set holds every emoji that the style has a drawing of once (726 for
Messenger, 1,270 to 1,306 for the others), among ordinary words, some alone, some
two together. "Named" counts the emojis reported as the right one in the right
place. "Exact" also asks that two emojis are one word when nothing is between
them and two words when a space is. Blurred is shrunk to 70% and saved as a
poor JPEG. Measured through the text reader, 27 December 2026.

| Style | Named, clean | Named, blurred | Exact, clean | Exact, blurred | Learned from it? |
|---|---|---|---|---|---|
| Fluent, 3D (Microsoft) | 99.2% | 95.0% | 94.3% | 91.7% | Yes |
| Fluent, flat (Microsoft) | 99.1% | 93.9% | 93.6% | 90.6% | Yes |
| Noto (Google, Android) | 99.2% | 96.6% | 94.1% | 90.8% | Yes |
| Samsung | 94.5% | 79.8% | 92.1% | 76.5% | No |
| Twemoji (X, Discord) | 92.3% | 82.2% | 80.7% | 70.7% | No |
| Apple | 90.6% | 74.3% | 88.8% | 71.3% | No |
| WhatsApp | 90.2% | 72.9% | 87.9% | 70.2% | No |
| Facebook | 89.2% | 74.7% | 86.9% | 72.3% | No |
| Messenger (726 emojis) | 87.6% | 74.0% | 85.2% | 70.3% | No |
| Toss Face | 81.3% | 68.9% | 77.5% | 64.8% | No |
| OpenMoji | 70.9% | 55.0% | 65.8% | 50.7% | No |
| Noto Emoji, black outlines (Google) | 25.0% | 28.1% | 22.9% | 25.3% | No |

Before, with one network for naming, it got about 2 to 6 points less in the styles
it never learned from, such as 87.6% and 71.8% for Apple's.

What to know about these numbers:

- **A clearly read number, $ or % stays,** even where an emoji such as 💯 looks
  likely, so 💯, 🔟 and 🔞 are often read as their number. A clearly read word stays unless the emoji is at least 95% sure, or
  90% if the word is what is written on it, such as "SOON" on 🔜.
  On a plain shape such as 🔴 a number stays however unsurely it was read. Now and
  then a scrap of an emoji is read as a number: 39 times on these pages when
  clean, among 15,000 emojis.
- **❓ and ❗ look like typed signs.** Beside another emoji they are taken for
  typed ones unless they were found with a sure name. Elsewhere about one in five
  is still read wrongly.
- **An empty round or square button** that only the line's reading takes for an
  emoji is left out, which also loses a few real ⚪, ⭕ and 🔲.
- **These pages were looked at along the way.** The limits for finding and
  reporting were tried on Apple's and Twemoji's, the networks were chosen on those,
  Samsung's and Toss Face, and the space between emojis was set on nine
  of these styles. Expect a little less on a style of your own.
- **Styles it learned from are easy for it.** The other rows say how it does on
  a drawing it was never shown. The namer's donors learned from pictures found on
  the web, so nobody can rule out that it had seen some of them.
- **Most of what is missed is naming:** one of two near twins (🔹 and 🔷, 😄 and
  😀, 👨 and 👱, 🌆 and 🌇), or an emoji it was too unsure of to report. Some
  can't be told apart from the picture alone.
- **Two emojis with a space between them** are often taken for one word in
  styles that fill their whole space, such as Twemoji, and the other way round
  in styles with room around the drawing. One limit has to fit all.
- **It still sees some that aren't there:** 16 on 80 photos and scans without
  emojis, and one or two on a real web page, for a thumbnail or a tick. No word was
  lost to that there. On 30 blurred practice pages 245 words are wrong or extra, many of
  them wrong emojis.
- Not tested: the emojis of Windows 10, which come only with Windows, and
  JoyPixels, whose licence covers personal use only.

Apple's, Samsung's, WhatsApp's, Facebook's and Messenger's drawings belong to
those companies. They were used only to measure, not to train, and are not in
this repository.

## Test it on a style

```
python -m emojireader.benchmark.pages twemoji --out work/bench/emojis.pkl
python -m benchmark.run work/bench/emojis.pkl --readers ours
```

Instead of `twemoji`, `openmoji` or another style it can fetch, give a font file
or a folder of pictures named after the emoji's number, such as `1f600.png`.
That is how to test emojis whose makers don't let others pass them on, such as
Apple's: use your own copy, and neither commit it nor train on it.

How well it tells text from emojis, in any of these styles:

```
python -m emojireader.benchmark.alike draw twemoji --out work/bench/alike.pkl
python -m emojireader.benchmark.alike score work/bench/alike.pkl --show
```

## Train it

On four processor cores the first namer takes about four hours, the larger one
six, and the finder about four. The commands are at the top of [training/train.py](training/train.py)
and [training/finder.py](training/finder.py). What mattered most:

- Starting the namer from a network that already knew pictures, and moving the
  trained one part of the way back to where it started, which cost nothing on
  known drawing styles and won some on new ones.
- Giving the finder pages with much room on them. Trained on crowded pages only,
  it found 80% of the emojis on sparse ones, and 98% after.
- Showing the finder logos, flags, buttons and small photos that are no emojis.
  Without them it marked many on real web pages.
- Showing it real photos and scanned receipts without emojis. On 80 of those kept
  for practice it saw 81 emojis that aren't there, 16 after, and 9 with the present networks.
- Asking a second, larger network too. It names 2 to 3 more emojis in a hundred
  right on clean pages in styles they never saw. Its big layers are kept in 4 bits
  a number, which lost nothing we could measure.
- Showing both networks typed signs, single letters and digits, and letters on
  coloured buttons, as "not an emoji". On practice pages of look-alikes that and the rule for words
  written on emojis cut the text taken for emojis from 36 to 15 on clean pages, and changed nothing on blurred ones.
- What brought nothing: a third round for either namer, averaging answers over
  shifted views or over namers with the same start, and teaching the small
  network what both know.
