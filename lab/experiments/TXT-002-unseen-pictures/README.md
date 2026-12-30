# TXT-002 How many words does it read right on pictures that nobody tuned it on?

| | |
|---|---|
| **Question** | How many words does the reader get right on pictures that nobody tuned it on, category by category, and is it better than Tesseract and PP-OCRv6? |
| **Answer** | Open |
| **Repeat it** | `python3 table.py` on Linux |
| **Date** | 30 December 2026 |

## Prediction

Written before anybody has read one of these pictures. All choices so far were made on the practice half of each set, so we expect a little less here.

| Words right | On the practice half | Expected on the unseen half |
|---|---|---|
| Scanned receipts (SROIE) | 91.3% | 88 to 92% |
| Photographed receipts (CORD) | 93.4% | 89 to 94% |
| The same, blurred | 92.5% | 87 to 93% |
| Signs and labels in photos (TextOCR) | 47.2% | 40 to 48% |
| Mac screens | 99.8% | 98.5 to 99.9% |
| Windows screens | 97.8% | 95.5 to 98.5% |
| Slides | 99.0% | 98 to 99.5% |
| Drawn pages of names, prices, codes and addresses | 98.7% | 98 to 99% |
| The same, blurred | 91.4% | 89.5 to 92.5% |
| Made-up web pages with icons and emojis, only their plain words | 100% (26 December) | 99.5 to 100% |
| The same, blurred | 99.3% (26 December) | 98.5 to 99.6% |

No category will reach 100%. We expect it to be ahead of Tesseract and PP-OCRv6 in every row. Of the numbers that it gives at 95% or more on
receipts, about 1 in 100 had a wrong digit on the practice half, and we expect up to 2 in 100 here. We expect none among the plain amounts of the clean drawn pages.

**What would change our mind:** if Tesseract or PP-OCRv6 reads more words right in a row, the README has to say that people should use
that one there. If a row is more than 3 points under its practice half, the practice pictures have misled us, and we find new ones before the
next change.

## Test

Each set was split into halves before any reader saw it, and the second half was never read. The pictures are 30 scanned receipts, 30 photos with signs, 30 Mac screens,
30 Windows screens and 30 slides, and 66 photographed receipts: rows 20 to 99 of CORD's test part without the 14 whose photo is also in the part that the
recogniser learned from. The drawn pages are 16 new ones, seeds 216 to 231, and the made-up web pages are
numbers 140 to 159 of the [group "test"](../../../benchmark/pages.py). Neither kind had been drawn before.

Four readers get every picture once: this one as it is on `main`, the version of 26 December
([209c5d1](https://github.com/gav4you/text-reader/tree/209c5d1)), Tesseract 5.3.4, and PP-OCRv6 small as RapidOCR ships it. Nothing in the reader changes between the first picture and the last.
New emoji models come to `main` a day later. Their training ended before this reading, so the same pictures are read a second time with them, and both results are
given. Nothing may be chosen or changed because of the first one.

A word is right when it stands in its place with every letter, digit and mark. Mac, Windows and slides have answers that come from the
program or file behind the picture, with hidden words among them. There a word counts only if at least one of the four readers found it,
so words that all four miss don't show. Every missed word gets one cause: only a space or a mark, only a capital or an accent, a wrong letter, a
wrong digit, a wrong mark inside a number, or nothing read.

**What has to fail:** the same readings with one planted mistake each, a digit changed, a letter changed or a word taken out. The score has to notice every one of them.

## What this doesn't show

- **Emojis.** They have their own test. Here we only count emojis that the reader sees where there are none, and icons that it reads as something.
  The emojis on the made-up web pages are Twemoji, which the emoji models have learned.
- **Other languages.** The words are nearly all English, Indonesian or Malay, in Latin letters.
- **Right answers everywhere.** The keys of the photos have mistakes of their own, and a word that is read right counts as wrong there.
