# text-reader

Reads the words in screenshots and page designs, and says where each one is.
It starts from open-source readers and is trained further, on lines drawn for
the purpose and lines cut from photographs, so it can keep learning: new fonts,
new symbols, new languages.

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
A picture above 3 megapixels is only doubled if it holds letters small enough
to gain from it. A 12-megapixel photo of a receipt takes 2.5 to 3 GB of memory in all.
`TextReader(scales=(1,))` leaves the double size out and takes about half the time.
`TextReader(tesseract=True)`, or `--tesseract`, also asks
[Tesseract](https://github.com/tesseract-ocr/tesseract) if it is installed.

## How well it reads

Scored once, on pages nobody had looked at, with every model and setting already fixed.
The last rule for spaces in addresses, the present emoji reader, the line finder for blurred lines and both
present recognisers (all below) came later and aren't in these numbers. The new emoji reader names more emojis.
What the new small recogniser changed is [further down](#photographs-of-print).
Version 0.2 had no word list and no larger recogniser.
"Blurred" is the same page shrunk to 70%, enlarged again and saved as a poor JPEG. A
word counts only if every character is right.

| Pages | Reader | Words, clean | Words, blurred | On photos, clean | On photos, blurred | Emojis, clean | Emojis, blurred |
|---|---|---|---|---|---|---|---|
| Made-up pages | **this reader** | 100% | 99.3% | 100% | 98.5% | 83.4% | 71.8% |
| Made-up pages | its version 0.2 | 99.9% | 97.4% | 99.9% | 92.8% | 64.9% | 49.0% |
| Made-up pages | PP-OCRv6 small | 96.6% | 92.1% | 99.8% | 90.9% | 0% | 0% |
| Made-up pages | Tesseract | 95.9% | 77.9% | 44.1% | 19.4% | 0% | 0% |
| Real web pages | **this reader** | 99.4% | 98.7% | 97.3% | 74.1% | – | – |
| Real web pages | its version 0.2 | 97.8% | 97.1% | 96.5% | 63.3% | – | – |
| Real web pages | PP-OCRv6 small | 97.9% | 97.3% | 97.3% | 69.1% | – | – |
| Real web pages | Tesseract | 96.5% | 81.1% | 83.8% | 38.6% | – | – |
| Names, brands, invented words | **this reader** | 99.6% | 95.8% | 99.8% | 94.4% | 82.1% | 70.1% |
| Names, brands, invented words | its version 0.2 | 99.1% | 91.1% | 99.4% | 86.9% | 63.2% | 48.3% |
| Names, brands, invented words | PP-OCRv6 small | 96.1% | 87.0% | 97.0% | 80.4% | 0% | 0% |
| Names, brands, invented words | Tesseract | 93.0% | 65.7% | 54.2% | 26.2% | 0% | 0% |
| Codes, addresses, foreign names | **this reader** | 98.2% | 93.7% | – | – | – | – |
| Codes, addresses, foreign names | its version 0.2 | 88.7% | 79.8% | – | – | – | – |
| Codes, addresses, foreign names | PP-OCRv6 small | 88.8% | 85.6% | – | – | – | – |
| Codes, addresses, foreign names | Tesseract | 71.0% | 56.7% | – | – | – | – |

- **Made-up pages** (40) have fonts, words, icons, photos and emoji drawings that were kept
  out of training: 5,768 plain words, 1,106 on photos and 482 with an emoji.
- **Real web pages** are 24 pictures from Wikipedia, Wikivoyage, US government sites and
  website templates, with 3,835 plain words and 259 on photos or maps.
- **Names, brands, invented words** (20 pages) hold only words that a word list doesn't know:
  3,005 plain ones, 496 on photos and 201 with an emoji.
- **Codes, addresses, foreign names** (16 pages, 2,759 words) are new pages, but drawn by the
  same rules as the practice pages this version was tuned on, so expect less elsewhere.

False words matter too. On clean real pages this reader has slightly more of them than PP-OCRv6:

| Pages | Reader | Wrong or extra words, clean | Blurred | Icons misread as words, clean | Blurred | Seconds a page |
|---|---|---|---|---|---|---|
| Made-up pages | **this reader** | 178 | 246 | 30 of 1708 | 28 of 1708 | 22 |
| Made-up pages | its version 0.2 | 180 | 357 | 24 of 1708 | 20 of 1708 | – |
| Made-up pages | PP-OCRv6 small | 458 | 642 | 256 of 1708 | 218 of 1708 | 5 |
| Made-up pages | Tesseract | 2151 | 2640 | 584 of 1708 | 470 of 1708 | 1 |
| Real web pages | **this reader** | 831 | 798 | – | – | 19 |
| Real web pages | its version 0.2 | 947 | 792 | – | – | – |
| Real web pages | PP-OCRv6 small | 807 | 864 | – | – | 5 |
| Real web pages | Tesseract | 1559 | 1715 | – | – | 1 |
| Names, brands, invented words | **this reader** | 111 | 223 | 14 of 1094 | 12 of 1094 | 25 |
| Names, brands, invented words | its version 0.2 | 123 | 321 | 6 of 1094 | 4 of 1094 | – |
| Names, brands, invented words | PP-OCRv6 small | 335 | 529 | 196 of 1094 | 112 of 1094 | 6 |
| Names, brands, invented words | Tesseract | 1162 | 1845 | 366 of 1094 | 318 of 1094 | 2 |

The tables are from before the third reading (below) was added. Times are on one processor core with four pages read at once. Every number is in
`benchmark/results/test.json`.

What the tables do not show:

- **On ordinary clean text there is little to win.** Most of the clean words
  PP-OCRv6 misses share a line with an emoji, and some are short numbers it
  turns upside down. The real gains are blurred text, icons taken for words,
  and lines with emojis.
- **Emojis have got better since, but are far from done.** The emoji reader (below) was
  replaced after that test, and now finds emojis by itself. How well it does depends on who
  drew them. On pages that nobody had looked at, with every emoji once, it names these shares right:

  | Drawn by | Clean | Blurred |
  |---|---|---|
  | **Learned from:** Microsoft and Google, in colour | 99.0% to 99.5% | 95.8% to 98.0% |
  | Twemoji (X, Discord) | 98.5% | 95.1% |
  | Google, black outlines | 88.3% | 78.4% |
  | **Never learned from:** Google's newest, Noto 3D | 98.8% | 93.0% |
  | Samsung | 95.2% | 84.5% |
  | Apple | 92.0% | 78.7% |
  | WhatsApp, Facebook, Messenger | 88.6% to 91.2% | 74.1% to 77.7% |
  | Toss Face | 83.7% | 73.5% |
  | Mona | 81.7% | 78.0% |
  | OpenMoji | 77.8% | 63.4% |

  The made-up pages above draw Twemoji. The emoji reader had never seen that style when they were scored, but has
  learned from it since, so a new emoji score on such pages says nothing about unseen styles.
  Now and then it also takes signs and icons for emojis, such as ◆ or an outlined music note.
  [Its own page](emojireader/README.md#how-well-it-reads) has what these
  numbers leave out and what it still gets wrong.
- **What is still missed on real pages.** Of the 22 plain words missed when clean, more than
  half are only cut in another place than the answer has them, such as "ago[2]" or "[edit]".
  True misreadings are "Tĥermal", "weeke" for "weekend", a lost comma, a missed heading and a missed "1". When blurred,
  63 of the 67 words missed on pictures are the tiny labels of one weather map.
- **Extra words on real pages** are partly links' arrows and dots, icons, and letters inside
  pictures, which are there but not in the answers. `python -m benchmark.real` draws such pages.
- **Codes, addresses and foreign names are harder than ordinary words.** About half of the 50
  missed when clean have a false space in them ("http: //arxiv.org"). The others are look-alikes
  (l, I and 1, or rn read as m), a lost colon ("https//nrk.ly") and lost accents. When blurred, words with
  accents are the worst: 92 of 508 are missed, which is half of all misses there. In made-up words
  such as "iIsms", I and l can't be told apart in many fonts. `python -m benchmark.codes` draws such pages.
- **It is slow:** 20 to 40 seconds on one processor core for such a page before it learned to read blurred
  photographs, against 5 for PP-OCRv6, and about half as long again since. Six small drawn pages of tables and forms
  went from 10.4 to 15.9 seconds each on one core, and from 3.9 to 6.0 on four. Every emoji adds about a second. The third reading and the closer look at large, turned and missed
  lines took about a third of the time before that. `scales=(1,)`, `second=None` and `keen=None` each make it faster.
- **Tesseract corrected nothing** as a helper on the practice pages, so it is off by default. It may
  earn its place with languages this model has not learned.

### Photographs of print

The small recogniser, which reads every line first, has since learned from photographs too: receipts,
signs and packaging, and the blur of a camera. These are practice lines, cut out where the answers say
they are and read by it alone. It learned from none of them, but choices were made on them. A line
counts only if every character is right.

| Practice lines | PP-OCRv6 small, where it started | Before | Now |
|---|---|---|---|
| Photographed receipts (CORD, 497) | 93.6% | 84.3% | 96.8% |
| Signs and packaging (TextOCR, 2,112) | 78.7% | 64.4% | 76.6% |
| Drawn receipt print (1,200) | 76.3% | 75.1% | 81.9% |
| Drawn web page lines, clean (1,600) | 53.8% | 89.9% | 90.6% |
| The same, blurred | 45.9% | 78.7% | 79.3% |
| The same, out of focus or shaken | 22.0% | 39.4% | 57.9% |

- **On whole photographs the gain is smaller,** because lines must be found first, and the larger recogniser
  already mended many of these. Words right with the whole reader, on practice photos it didn't learn from. "Now"
  is from before its last rounds, on [numbers](#numbers-formulas-and-codes):

  | Photographs | Before | Now |
  |---|---|---|
  | Photographed receipts (CORD, 425 words) | 88.7% | 92.0% |
  | The same, blurred | 85.6% | 89.6% |
  | Scanned receipts (SROIE, 3,118 words) | 87.8% | 89.0% |
  | Signs (TextOCR, 339 words) | 43.7% | 45.4% |

- **Signs are still read slightly worse** than by the model it started from, which knows more unusual lettering.
  That one reads few of the icons and symbols on web pages.
- **Lines with a doubtful answer were left out**, about one in four of the signs and a few of the
  receipts, because many of those answers are wrong. Hard lines went with them, so expect less.
- **Whole pages with ordinary text change little.** Of 14,049 plain words the whole reader misses 11 clean
  and 100 blurred, against 12 and 103 before all this.
- **More icons are read as text**, often as a number: 56 of 1,577 on clean pages instead of 44, and 68
  instead of 44 when blurred.
- **On receipts and bad print, check the numbers.** On faint or coarse dot-matrix print a 9 or a 6 can come out as 0. On 4,000
  drawn lines of such print, in a typeface with slashed zeros that it hadn't seen, digits were swapped in 535, and it was sure of itself in 26 of those.

### Numbers, formulas and codes

The last four rounds of the small recogniser were about numbers: prices side by side, formulas, and codes with a zero.
[An experiment](lab/experiments/TXT-001-numbers-and-formulas) draws 3,000 clean lines in ten typefaces that it hadn't seen, gives them to
three recognisers, and can be repeated by anyone. It runs every week. Codes such as the last row's were added to the
training after this test had found them weak, and the test chose the model, so expect less elsewhere. Lines read wrong:

| Lines | PP-OCRv6 small | Before these rounds | Now |
|---|---|---|---|
| Amounts, one to three side by side (2,000) | 115 | 167 | 31 |
| Formulas and the like, such as "Fe2O3" (600) | 257 | 354 | 82 |
| Codes with a zero, such as "T01" (400) | 128 | 77 | 38 |

With the whole reader, on practice pictures:

| Words missed | Before these rounds | Now |
|---|---|---|
| Codes, addresses, foreign names, clean (of 3,699) | 88 | 66 |
| The same, blurred | 375 | 351 |

- **On photographed and scanned receipts it mended 24 numbers and broke 11.** Six of the 11 differ only in a space. The others are "BP0.5" read as
  "BPO.5", "60.000" as "60,000", "24,000" as "24.000" in a clean and a blurred copy of one photo, and a lost "3/4\"". That was
  measured with an earlier version of [the joined readings](https://github.com/gav4you/text-reader/pull/17) that the reader has now.
- **It can lose or move a space, and once a sign, and be sure of itself.** A review drew 1,832 lines with prices, codes and sums and read
  each one clean and blurred. 34 that were right before broke and 109 were mended, not counting what the changed rules mend. Of the 34, 17 are spaces or a lost sign, such as "x2 + 2x + 1 = 0" read as "x2 +2x 1 = 0" and "M1 1AE"
  as "M11AE". No price, date, time, dosage or phone number broke.
- **One formula in seven and one code with a zero in ten are still read wrong,** nearly always an O for a zero or the other way round. In some
  typefaces the two look the same. The larger recogniser, which reads unsure lines again, prefers the zero.
- **The accents of foreign names didn't get better in every word:** "pão" came out as "pāo", and "não" as "nāo".
- **Signs lost a little:** 160 of 339 words instead of 162.

## How it works

Before anything else it finds out [which way up the picture is](textreader/turn.py). A page
photographed on its side was read as nothing at all. The way up was right for 135 of 144
practice pictures, among them all 36 that were upright. One in which it finds fewer than 40 letters is left as it is. It takes about
two seconds on one processor core. `TextReader(turn=False)` does without it.

Eleven networks and a word list, all run on the processor:

1. **The line finder** marks where lines are, at double size. PP-OCRv6's own leads, because it
   parts the cells of a table best. A copy trained to still see lines that a camera has
   blurred adds what it leaves out. Another copy, trained to notice emojis, works at the
   picture's own size and fills in. Large letters
   are also looked for at the picture's own, half and quarter size, and a line
   that runs up or down is turned before it is read. Large pictures go through
   in pieces ([finder.py](textreader/finder.py)).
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
4. **The third reading** is by two donors as they come: PP-OCRv6's medium line
   finder and its small recogniser, at the picture's own size. They know logos,
   labels and poor print better, which our training on drawn lines partly
   drove out. This reading fills gaps and has a say where the others differ, but
   not about emojis. `TextReader(keen=None)` does without it.
5. **The emoji reader** looks for emojis on the whole page, in colour, and says which
   they are. What it finds takes its place among the words. It also has a second look at
   emojis that only the recogniser saw, to name them or leave an icon unread. It is an
   engine of its own, with its own folder, three networks, tests and training:
   [emojireader/](emojireader/README.md).
6. **The word list** settles letters the recogniser is unsure of: a doubtful
   "canvoys" becomes "convoys" if the picture allows it. It is English; use
   `TextReader(language=None)` to read letters only. It leaves alone words
   with an apostrophe or hyphen, mixed capitals ("iPhone") and short words in
   capitals ("API").
7. **The icon check** looks at the place of every word of one or two letters or digits and says how likely an icon
   stands there. From 50% on the word becomes unsure. If the reader was unsure of it anyway, only one of the readings has it and
   the check is more than 90% sure, the word goes. On practice pages 28 of 143 icons that were read as text go and 25 become unsure, and no right word
   of 10,129 goes. On tables of single digits, most of them blurred or shrunk, 2 of 3,934 did; `unsure=True` gives them back
   ([icons.py](textreader/icons.py), [how it was tested](lab/experiments/TXT-005-icon-or-letter)).
   `TextReader(icons=False)` does without it.

[checks.py](textreader/checks.py) can go over the words afterwards. `check(words)` adds up a
receipt and tries the check digits of card, book and bank account numbers. It confirms the
numbers that agree and points at those that may be misread, also at a price with a letter in it, such as
"114.0C". It never changes one.

`reader.read(picture, unsure=True)`, or `--unsure`, also gives the words that are otherwise
dropped, and `word.unsure` tells which ones a person should look at. Without it a word below 0.5 is
left out without a sign, and so is one that the icon check takes out. Words must reach 0.95 to count as sure and numbers 0.98. A missing
full stop is a mistake that can still pass as sure: "2.5" read as "25". `hard_to_read(words)` in checks.py
tells when a third or more are unsure, so that a sharper picture can be asked for. With several photos
of one page, `best_of(readings)` picks the one that was read best. On six practice pages, each blurred
in three ways, that gave 96.0% of the words against 91.6% for one photo.

Some look-alikes are settled by their neighbours:

- A small l among capitals is read as I ("VIl", "FlFA"), except in formulae
  such as "HCl", and so is one that stands alone ("l already").
- A lone "|" before a small letter, and the l of "Al tools", become I only if the
  recogniser gave I some chance. In many fonts the two look the same, so the
  first name Al now and then turns into "AI".
- Letters set far apart, as in "M E N U", are joined if the gaps are even and they
  make a word of the word list. Numbers never are.
- A turned number that reads both ways up, as 600 and 009, goes by the page's other
  turned lines. Without any it is left out.
- On a page without any sure accents, an unsure one goes: poor print makes
  "TEBRÁU" of "TEBRAU".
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
  are, the surer they must be. On 16 practice pages full of them, each drawn with
  either kind, the reader gets all 277 words with typeset and 256 of 277 with plain ones right, and 255 and 241 when blurred. A page that mixes both kinds comes
  out with one, and on a page with only a few, typeset ones are often read as plain.
- "942 PM" becomes "9:42 PM", because a blur often takes the colon. So "Room 215
  PM session" comes out wrong.
- A number that stands clearly apart from the word before it is parted from it, but not in "819x301" or an e-mail address.
- A gap as wide as the line is high, and four times as wide as the line's other gaps, parts two columns, whatever stands beside it.
- Where a gap is too narrow to tell, PP-OCRv6's own recogniser parts lone letters ("A B C D" in the boxes of a form), but never two digits.
  It also cuts codes: "SW1A2AA" set in wide boxes may come back as "SW 1A 2AA" or letter by letter. The letters are right, the word isn't.
- A letter that touches the end of its strip and stands a column away from the others is only a guess: it is mostly a sliver of the next
  column's first letter.
- A space in a number or an address ("SKU-67 152", "kim @mit.io") goes out when the
  recogniser was unsure of it and it is hardly wider than the widest gap between two
  letters of that line. In "http: //" and in "www.mit. edu" the width alone decides. In "Dec 26 2026" a real space can be just as narrow, so a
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

## Photos out of focus

The [Helsinki Deblur Challenge 2021](https://doi.org/10.5281/zenodo.4916176) photographed random letters and
digits, so nothing can be guessed, a little further out of focus at each step. Half of its photos were kept for
practice. This is the other half, read with everything fixed: ten photos a step, about 290 letters, and from step
10 on six photos, about 175. "With unsure words" also counts those of `unsure=True`.

| Step of blur | PP-OCRv6 small: right | Before: right | Now: right | wrong | With unsure words: right | wrong |
|---|---|---|---|---|---|---|
| 0 to 3 | 99.3% to 100% | 99.3% to 100% | 99.3% to 100% | at most 0.7% | the same | the same |
| 4 | 99.0% | 99.3% | 99.7% | 0.3% | 99.7% | 0.3% |
| 5 | 88% | 78% | 90% | 3% | 96% | 3% |
| 6 | 30% | 10% | 69% | 4% | 89% | 8% |
| 7 | 0% | 0% | 55% | 7% | 81% | 16% |
| 8 | 0% | 0% | 60% | 5% | 84% | 13% |
| 9 | 0% | 0% | 30% | 4% | 69% | 22% |
| 10 | 0% | 0% | 0% | 0% | 48% | 38% |
| 11 | 0% | 0% | 0% | 0% | 20% | 50% |
| 12 | 0% | 0% | 0% | 0% | 9% | 29% |
| 13 and 14 | 0% | 0% | 0% | 0% | 1% | 5% |

What is neither right nor wrong wasn't read.

- **It is not 100%, and no reader can bring back every letter here.** From step 6 on a person should check what it says.
- **Trust only the words that aren't `unsure`.** Over steps 5 to 9 none of the 20 sure words was wrong, against 96 of
  the 161 unsure ones. On the practice half none of 28 was. That is few words, so it is no promise. One sure word was
  wrong at step 4, of 24. From step 6 on hardly any word is sure.
- **Without looking at `unsure`, one letter in nine that it gives at step 7 is wrong.**
- **Before the look we expected up to 5 points less than on the practice half.** Steps 7 and 9 came out 8 points
  lower, the others level or better. An earlier version had been scored on these photos once; nobody opened
  those results or changed anything because of them before this look.

Photographed pages, also kept apart until the end: 105 photos of printed pages lying at an angle
([SmartDoc 2015, challenge 2](https://zenodo.org/records/2572929)), put upright first. Words found, in any order:

| Photos | PP-OCRv6 small | Before | Now |
|---|---|---|---|
| Sharp (35 photos, 17,417 words) | 96.4% | 97.6% | 98.9% |
| Soft (70 photos, 34,834 words) | 94.0% | 98.2% | 98.8% |

- **Nearly all of the gain over "before" is one page**, photographed twice: 311 and 224 of its 379 words are found, against 81 and 60. Without it
  the sharp photos have 99.3% against 99.2%, the soft ones 99.3% against 99.1%.
- **It is slow on such photos:** 65 to 70 seconds each with three or four read at once, against 43 to 50 before and 7 for PP-OCRv6.
- **The first run of the soft photos failed** for lack of memory, with four read at once on a computer with 15 GB. It gave no score.
  The second, with three, is the one in the table.

These photos say nothing about a shaken camera, coloured print, handwriting or the prices on a blurred receipt.

Ordinary pages change little. On 20 practice pages, 5,121 instead of 5,120
of 5,136 words are right when clean, and 9,995 instead of 9,970 of 10,272 over two kinds of blur. Codes and
addresses win. Real web pages lose 16 of 6,156 words, all of them blurred; in an earlier run most were a plain apostrophe taken for a typeset one.
More icons are read as text: 20 instead of 14 of 426 when clean, 34 instead of 20 of 852 when blurred. On 27 drawn pages of
tables, forms and prices, 2,645 instead of 2,641 of 2,793 words are right when clean and 2,601 instead of 2,591 when blurred.
Lone letters side by side can come out as one word there, such as the sizes "S M L" as "SML", and one blurred "5th" was read as "Sth".

On practice receipts 2,156 instead of 2,113 of 3,332 words are right when scanned, and 399 instead of 395 of 431
when photographed. Among them are 1,225 numbers, of which 1,077 instead of 1,045 are right: 39 were mended and 7 broke. Of the 7,
three lost or moved a space. The others are "60.000" read as "60,000", "24,000" as "24.000", "(@0%)" as "(80%)" and "BP0.5" as "BPO.5".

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

The larger one then had three more rounds with `--camera 0.4` to `0.5`, which blurs that share of the lines
as a camera does, and with lines cut from real photos of receipts and signs. That made it far too ready to
see typeset apostrophes in blurred pages, so a page now needs more of them to count as typeset.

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

Four more rounds of the recogniser, about seven hours in all, added lines cut from real photographs
(receipts, signs and packaging), drawn lines worn as thermal and dot-matrix print is, and the
blur of a camera. Before them it read photographed receipts worse than the model it started from.
Each round went on from the one before. Here `work/before.pt` is the model from before all four, and
`work/last.pt` the one the round goes on from:

```
python -m training.photographs                                # downloads 3.5 GB, writes work/photographs
python -m training.print --lines 40000 --prices 0.15 --out work/print/lines.pkl
python -m training.train --start work/last.pt --rate 2e-4 --minutes 110 --camera 0.4 --out work/next.pt \
    --data work/codes work/emojis work/print work/photographs/signs work/photographs/receipts work/photographs/receipts
python -m training.blend work/next.pt --with work/before.pt --share 0.8 --out work/better.pt
```

The receipts stand there twice because there are few of them. `work/photographs/dev` holds lines
from other photos, for practice only. Averaging with the model from before these rounds
keeps ordinary lines as good as they were.

The last four rounds, under two hours each, are about numbers. The first added lines of real Egyptian receipts,
because numbers drawn as print hadn't made real ones safer. The others added drawn amounts, dates and codes. Many
typefaces give every digit the same width, which leaves a wide gap beside a 1. After the first of these rounds
the reader took some of those for a space, and ran prices that stand side by side together. It also took the O of
"H2O" for a zero, so the third added formulas. Then it took the zero of "F06" for an O, so the last one added such codes,
too. These are the commands for the last. `work/before.pt` is the same model as above:

```
python -m training.slips --out work/slips                      # downloads 180 MB
python -m training.print --lines 40000 --prices 0.15 --codes 0.3 --out work/print2/lines.pkl
python -m training.amounts --lines 60000 --out work/amounts/lines.pkl
python -m training.train --start work/last.pt --rate 2e-4 --minutes 105 --camera 0.4 --out work/next.pt \
    --data work/codes work/emojis work/print2 work/photographs/signs work/photographs/receipts work/photographs/receipts \
    work/slips/slips work/slips/slips work/slips/slips work/amounts work/amounts
python -m training.blend work/next.last.pt --with work/before.pt --share 0.8 --out work/better.pt
```

The weights from the end of the round, `work/next.last.pt`, read slightly more of the practice amounts, codes and receipt lines right
than those that the training itself had picked. `work/slips/dev` holds lines of other receipts, for practice only.

CORD has some photos in more than one of its splits. They are skipped now, but the published model
learned from some of them in its first rounds. So don't test it on photos 25, 28, 29, 31, 33, 44, 50, 67,
69, 75, 79, 80, 86 and 95 of CORD's test split (counted from 0), nor on its validation split.

The line finder, about an hour:

```
python -m training.lines --whole --pages 200 --out work/pages
python -m training.lines --whole --pages 8 --seed 900 --group dev --out work/pages-dev
python -m training.finder train --minutes 60 && python -m training.finder export
```

The one for blurred lines, about two hours. The commands are at the top of `training/finder.py`. The words
of some lines are drawn far apart, or it learns to join the cells of a table when they are blurred.

The network that tells icons from letters, about two and a half hours. The one in the repository had five rounds, the first four with earlier versions of
this program: 135,000 places for eight passes, 144,000 for five, 120,000 for five and 280,000 for six and four, the last three with `--start` and `--rate 1e-3`:

```
python -m training.icons draw --out work/icons --photos work/photographs/receipts/lines.pkl work/photographs/signs/lines.pkl
python -m training.icons train --data work/icons --passes 13
python -m training.icons export --out textreader/models/icons.onnx
```

The emoji reader is trained separately: see [emojireader/README.md](emojireader/README.md).

Then compare. Make choices on the `dev` pages only, and draw new `test` pages
with `--first` for one final score, because pages 0 to 99 have been used:

```
python -m benchmark.pages --group dev
python -m benchmark.run work/bench/dev.pkl --readers ours tesseract ppocr merged
python -m benchmark.pages --group test --first 100 --count 40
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
