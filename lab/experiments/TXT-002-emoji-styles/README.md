# TXT-002 Does the new emoji reader name more emojis, in styles it learned from and in others, and does it mix up fewer of them with text?

| | |
|---|---|
| **Question** | Does the new emoji reader name more emojis than the one before, in styles it learned from and in others, and does it mix up fewer of them with text? |
| **Answer** | Open |
| **Evidence** | Level 0: not run yet |
| **Decision** | Open |
| **Repeat it** | `go run .` on Linux, Windows and Mac. It only counts the recorded answers again. Reading the pages again is under Test |
| **Date** | 30 December 2026 |
| **Next** | Q-09 and Q-13 |

## Prediction

Written after the last change to the networks and rules, and before either reader had read any of these pages.

Both naming networks were trained further with Twemoji, Google's black outlines and more small and blurred pictures, and with signs,
letters and labels that are no emojis. The finder was trained further with black-and-white emojis and such signs. On practice pages
that helped most with black outlines and blur. We expect these shares of emojis to be named right:

| Style | Learned from it? | Clean | Blurred |
|---|---|---|---|
| Noto, both kinds of Fluent | Yes | 98 to 100% | 93 to 98% |
| Twemoji | Yes, now | 97 to 100% | 91 to 97% |
| Noto Emoji, black outlines | Yes, now | 84 to 90% | 74 to 81% |
| Samsung | No | 93 to 97% | 80 to 86% |
| Apple | No | 90 to 94% | 77 to 83% |
| WhatsApp, Facebook, Messenger | No | 88 to 94% | 75 to 82% |
| Toss Face | No | 80 to 85% | 69 to 74% |
| OpenMoji | No | 73 to 78% | 59 to 64% |
| Noto 3D, never tested before | No | 88 to 96% | 75 to 88% |
| Mona, never tested before | No | 60 to 85% | 45 to 75% |

The styles of the last two rows are new to us, so those two are guesses.

On pages of look-alikes we count three mix-ups. On practice pages in seven styles, text was taken for an emoji 36 times before and 15
times now when clean, but 45 and 46 times when blurred. An emoji was taken for text 117 and 98 times when clean, 92 and 82 when blurred. For icons
hardly anything changed. So here we expect clearly fewer texts taken for emojis on clean pages, somewhat fewer emojis taken for text, and about
the same for the rest.

**What would change our mind:** we don't ship the new reader as it is if it names fewer emojis in any style, clean or blurred, by more than one in a hundred, or if
it takes more text for emojis on clean pages. The program fails already when it names one fewer in any style, or mixes up one more in any of the three ways, so that nobody
overlooks it.

## Test

Two kinds of pages, drawn once with typefaces, words and icons of the group "test", which no training used:

- **Every emoji once** in 14 styles, among ordinary words, some alone, some two together, some beside numbers.
- **Look-alikes** in six styles: signs, single letters and digits, sums, and letters on coloured buttons and circles. Between them are emojis that look like text, such as ➖,
  🔜 and 🅰, as many others, and plain icons.

Each page is read clean, and blurred: shrunk to 70%, enlarged again and saved as a poor JPEG. The whole text reader reads it, once with the new emoji reader and once
with the one before ([23a2625](https://github.com/gav4you/text-reader/tree/23a2625)). An emoji counts only if the right one is reported in its place. What the
page was drawn from decides what is right. We know of no other open reader that names emojis on a whole page, so there is only ours to compare with.

[read.py](read.py) reads and writes down what was read, in `answers.json` and `mixed.json`. The program in Go counts it, and compares it with the tables here.

**What has to fail:** each right answer changed into another emoji, all answers moved on by one place, each text turned into an emoji and each emoji and icon
into letters. The count has to notice every one.

To read again takes about nine hours on four processor cores:

```
python -m emojireader.benchmark.pages twemoji --group test --seed 300 --out twemoji.pkl
python -m emojireader.benchmark.alike draw twemoji --group test --seed 300 --out alike-twemoji.pkl
python lab/experiments/TXT-002-emoji-styles/read.py answers.json new twemoji.pkl
python lab/experiments/TXT-002-emoji-styles/read.py mixed.json new alike-twemoji.pkl --alike
```

and the same with `before` and `--reader` for a checkout of the earlier commit. The drawings of Samsung, Apple, WhatsApp, Facebook, Messenger, Noto 3D and Mona aren't ours to
pass on. Whoever has them can give a folder of pictures instead of a name.

## Result

Not run yet.

## What this doesn't show

- **Real screenshots and photos.** All pages are drawn by us, with Chromium.
- **Styles nobody tried,** such as the emojis of Windows 10 and JoyPixels.
