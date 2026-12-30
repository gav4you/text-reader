# TXT-002 How many words does it read right on pictures that nobody tuned it on?

| | |
|---|---|
| **Question** | How many words does the reader get right on pictures that nobody tuned it on, category by category, and is it better than Tesseract and PP-OCRv6? |
| **Answer** | Ahead of both in all eleven rows, but 100% only on clean made-up web pages. On real pictures it's 99% on Mac screens and slides, 98% on Windows screens, 92 to 93% on receipts and 45% on signs |
| **Evidence** | Level 2: 252 pictures, 102 of them also blurred, read by each reader on one computer with Linux |
| **Decision** | This reader stays the one to use. Three things come first: amounts whose decimal point the scan has lost, icons that are read as digits, and signs. For a round that uses these pictures again, new ones have to be found |
| **Repeat it** | `python3 table.py` on Linux |
| **Date** | 30 December 2026 |
| **Next** | Q-12 and Q-13 |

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

## Result

**First reading, 30 December 2026**, with `main` at [23a2625](https://github.com/gav4you/text-reader/tree/23a2625). Words right:

| | Pictures | Words | This reader | 26 December | PP-OCRv6 small | Tesseract | Other pictures might give | Expected |
|---|---|---|---|---|---|---|---|---|
| Scanned receipts | 30 | 3,036 | **91.9%** | 87.0% | 82.2% | 70.4% | 90.2 to 93.6% | 88 to 92%: yes |
| Photographed receipts | 66 | 1,620 | **92.7%** | 80.2% | 81.1% | 42.5% | 90.3 to 94.9% | 89 to 94%: yes |
| The same, blurred | 66 | 1,620 | **91.2%** | 79.4% | 78.8% | 37.8% | 87.8 to 94.3% | 87 to 93%: yes |
| Signs and labels in photos | 30 | 454 | **45.4%** | 33.3% | 38.1% | 7.0% | 37.1 to 53.8% | 40 to 48%: yes |
| Mac screens | 30 | 1,443 | **98.8%** | 98.1% | 97.0% | 82.1% | 97.6 to 99.8% | 98.5 to 99.9%: yes |
| Windows screens | 30 | 364 | **98.1%** | 97.5% | 94.0% | 86.5% | 96.7 to 99.4% | 95.5 to 98.5%: yes |
| Slides | 29 | 1,694 | **98.6%** | 97.7% | 97.0% | 88.3% | 97.4 to 99.5% | 98 to 99.5%: yes |
| Drawn names, prices, codes, addresses | 16 | 3,175 | **98.5%** | 98.1% | 90.3% | 72.3% | 97.6 to 99.2% | 98 to 99%: yes |
| The same, blurred | 16 | 3,175 | **94.4%** | 92.9% | 85.0% | 55.3% | 91.7 to 96.9% | 89.5 to 92.5%: **more** |
| Made-up web pages, plain words | 20 | 3,117 | **100.0%** | 100.0% | 97.2% | 94.6% | 100.0 to 100.0% | 99.5 to 100%: yes |
| The same, blurred | 20 | 3,117 | **99.5%** | 99.5% | 94.1% | 78.3% | 99.1 to 99.8% | 98.5 to 99.6%: yes |

What each reader got right in each picture is in [first-reading.json](first-reading.json), and [table.py](table.py) adds it up. "Other pictures might give"
is what 95 of 100 random draws from the same pictures give. One of the 30 slides has no word that counts.

**The prediction** held in ten of eleven rows. It was wrong in two points: the drawn pages did better when blurred than we expected, and
one row did reach 100%, the plain words of the clean made-up web pages. Neither Tesseract nor PP-OCRv6 is ahead in a row, and no row is
more than 3 points under its practice half.

**What it misses:**

| | Scanned receipts | Photographed receipts | Signs |
|---|---|---|---|
| Letters and digits right, but another space or mark | 150 | 48 | 30 |
| A number without its point or comma | 21 | 1 | 0 |
| Another point, comma or dash inside a number | 23 | 14 | 1 |
| A wrong digit | 10 | 10 | 2 |
| A wrong letter | 32 | 15 | 30 |
| Only a capital or an accent | 0 | 4 | 4 |
| Nothing, or nothing like it | 9 | 26 | 181 |

**Numbers that are wrong although it's 95% sure or more**, each looked at in its picture:

- 14 of 968 on scanned receipts. In seven of them the scan has lost the decimal point, and only a gap is left. The reader closes the gap, so 7.74
  becomes "774" and 10.00 becomes "1000", all seven at 99.8% or more. Being sure doesn't warn anybody here.
- 7 of 692 on photographed receipts, mostly where a digit is covered or faded.
- None of the 304 on clean made-up pages, and 3 of 284 on blurred ones, such as "4177" for 4377.
- No plain amount on the clean drawn pages. On the blurred ones, four have a point where a comma stands.

**What got worse since 26 December:**

- **Icons read as something.** On the clean made-up pages it's 54 of 848, and it was 20. On the blurred ones it's 52, and it was 16. Many of them come out as a digit,
  mostly 0. PP-OCRv6 has 150 and 106, Tesseract 276 and 256.
- **Time.** It takes about twice as long: 20 to 114 seconds for a picture on one core. PP-OCRv6 takes 2 to 9.

**The planted mistakes:** 2,943 of 2,944 were noticed. The one that wasn't is on a slide: an "A" turned into a "b", and the slide has a "b" somewhere else
that the reader had missed. For screens and slides the score doesn't look at where a word stands, so a mistake like that can hide there.

**Failed runs:** the version of 26 December ran out of memory on the large receipt photos three times, while two or three others were running beside it, and read them alone afterwards.
A few of its other readings were stopped by a time limit or by us, and began again. No reading of the other three failed or was repeated.

## What this doesn't show

- **The real web.** The made-up web pages come from the program that also draws our practice pages. 100% there isn't 100% on real ones, which were last
  read on 26 December.
- **What a reader looks like after this.** These pictures are seen now, and can't prove a later change.
- **Emojis.** They have their own test. Here we only count emojis that the reader sees where there are none, and icons that it reads as something.
  The emojis on the made-up web pages are Twemoji, which the emoji models have learned.
- **Other languages.** The words are nearly all English, Indonesian or Malay, in Latin letters.
- **Right answers everywhere.** The keys of the photos have mistakes of their own, and a word that is read right counts as wrong there.
