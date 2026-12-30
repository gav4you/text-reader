# TXT-002 Does the next recogniser keep the spaces, signs and letters O between short numbers?

| | |
|---|---|
| **Question** | Does the next recogniser keep the spaces, signs and letters O between short numbers? |
| **Answer** | No. Three retrained recognisers read far more of these lines right than the one before, but each got worse by a few sums without spaces, and by numbers, codes, signs or slides that the whole reader read right before |
| **Evidence** | Level 2: five runs on Linux with 3,000 lines each, and practice pictures of receipts, signs, slides and codes read by the whole reader |
| **Decision** | None of the three is kept, and this kind of training stops. A rule that drops one or two unsure letters isn't kept either |
| **Repeat it** | `go run .` on Linux. It needs Python 3.11 or newer |
| **Date** | 30 December 2026 |
| **Next** | Q-03 and Q-12 |

## Prediction

Written while the retrained recogniser was still learning, and before any of the three had read these lines. It learns
from drawn sums, measures, postcodes and blood groups, because on practice lines the one from before joined "3 + 4 = 7", read
"10 l" as "10I" and "TO 5" as "T0 5". It isn't known whether the gap around a sign is wide enough to see.

| Lines read wrong | Before | Retrained | PP-OCRv6 small |
|---|---|---|---|
| Sums and signs with spaces, "3 + 4 = 7" | 60 to 90% | less than 15% | 40 to 70% |
| The same without spaces, "3+4=7" | less than 10% | less than 10% | less than 10% |
| Litres, "10 l" | 30 to 60% | less than 15% | 50 to 80% |
| A lone one, "10 1" | less than 10% | less than 10% | less than 10% |
| A letter O before a number or sign, "TO 5", "O+" | 20 to 50% | less than 15% | 20 to 50% |
| Postcodes and "No. 5" | 5 to 15% | less than 5% | 10 to 25% |
| Points, commas, colons and fractions, "1.47" | less than 3% | less than 3% | less than 5% |

The first training round for this ended after 12 minutes, because it ran out of memory, before anything was tested. The round that replaced it
also learns to leave icons and slices of emojis unread, with real numbers right beside emojis. On the practice pages, which
earlier choices have already used, the whole reader took 30 of 1,102 emojis and 74 of 1,978 icons for letters or digits when clean, and 19 and 125 when blurred.
We expect less than 20 and 50 when clean, and less than 15 and 90 when blurred. It can't reach zero there: about a quarter of those
icons really show letters, such as "SOS". No number beside an emoji may be lost that was read before.

**What would change our mind:** we keep the recogniser from before if the retrained one is worse in any row here or in
[TXT-001](../TXT-001-numbers-and-formulas), or if it breaks more numbers than it mends on real receipts.

## Test

[test.py](test.py) draws 3,000 lines in the ten typefaces that no training used, as TXT-001 does, and gives them to the
recogniser from before ([c815004](https://github.com/gav4you/text-reader/blob/c815004/textreader/models/latin.onnx)), the
retrained one and the small one of PP-OCRv6 that RapidOCR 3.10.1 brings along, which isn't ours. A line is right if every letter and every space is.

**What has to fail:** the same answers with one planted mistake each: a space or a mark gone, an O turned into a zero, a one
into an l and an l into a one. The score has to notice every one of them. Two rows are there to catch a recogniser that has learned too much: sums
without spaces, and a lone one that isn't a litre.

## Result

**First run, 30 December 2026: this recogniser isn't kept,** because it got worse in two rows. Lines read wrong, all of the [output](first-run.txt):

| Lines read wrong | Before | Retrained | PP-OCRv6 small |
|---|---|---|---|
| Sums and signs with spaces (500) | 356 | 71 | 274 |
| The same without spaces (300) | 5 | **11** | 6 |
| Litres (300) | 286 | 104 | 292 |
| A lone one (300) | 179 | 145 | 176 |
| A letter O before a number or sign (400) | 172 | 88 | 107 |
| Postcodes and "No. 5" (400) | 29 | 15 | 65 |
| Points, commas, colons and fractions (800) | 97 | 11 | 43 |

The score noticed all 3,000 planted mistakes. In TXT-001, with 3,000 new lines, wrong amounts went from 22 to 18 of 2,000 and wrong formulas from
81 to 56 of 600, but wrong codes with a zero from 35 to **41** of 400, such as "T0" read as "TO" ([output](first-run-txt-001.txt)).

**The prediction failed in three rows:** litres (35%, expected less than 15%), lone ones (48%, less than 10%) and letters O (22%, less than 15%).
We were also wrong about the one before: it misread 95% of the litres and 60% of the lone ones, not at most 60% and 10%, and 12% of the points and commas, not less than 3%. PP-OCRv6 did worse
than expected with litres (97%, not at most 80%), lone ones (59%, not less than 10%) and marks (5.4%, not less than 5%). The
gap before a lone one is as wide as the gap that equal-width digits leave, so "13 1" and "131" look nearly the same.

This one was chosen from five mixes of the old and the new weights by practice lines in other typefaces, before these lines were read.

**Second and third run, 30 December 2026,** with the model of one more round, which saw more litres, lone ones, codes such as "T0" and sums without
spaces. It was mixed with the weights from before, and practice lines in other typefaces decided how. The second run has 3,000 new lines
([output](second-run.txt)), the third the lines of the first run again ([output](third-run.txt)):

| Lines read wrong | Before, 2nd | Retrained again, 2nd | PP-OCRv6 small, 2nd | Before, 3rd | Retrained again, 3rd |
|---|---|---|---|---|---|
| Sums and signs with spaces (500) | 356 | 77 | 273 | 356 | 83 |
| The same without spaces (300) | 1 | **2** | 3 | 5 | **7** |
| Litres (300) | 282 | 133 | 291 | 286 | 126 |
| A lone one (300) | 187 | 107 | 191 | 179 | 104 |
| A letter O before a number or sign (400) | 176 | 71 | 107 | 172 | 89 |
| Postcodes and "No. 5" (400) | 25 | 17 | 62 | 29 | 21 |
| Points, commas, colons and fractions (800) | 100 | 12 | 43 | 97 | 16 |

**By the rule written above it fails again, by one and by two lines.** So few lines can't tell the two apart. In 3,000 more sums without
spaces the one before misread 39 and this one 41, with 13 mended and 15 broken. The rule and the program were left as they were, so the program ends with a failure.

In TXT-001, with 3,000 new lines, it is better in every row ([output](second-run-txt-001.txt)): wrong amounts went from 27 to 26 of 2,000, formulas from 94 to 55 of 600 and codes with a zero from 35 to
20 of 400.

**The prediction fails in five rows:** signs (15 and 17%), litres (44 and 42%), lone ones (36 and 35%), letters O (18 and 22%) and, in the third run, postcodes (5.2%).

**Fourth and fifth run, 30 December 2026,** with a third round, which also saw codes, dates, versions and sums that have no space in them. The fourth run has 3,000 new lines
([output](fourth-run.txt)), the fifth the lines of the first run again ([output](fifth-run.txt)):

| Lines read wrong | Before, 4th | Third round, 4th | PP-OCRv6 small, 4th | Before, 5th | Third round, 5th |
|---|---|---|---|---|---|
| Sums and signs with spaces (500) | 358 | 71 | 284 | 356 | 73 |
| The same without spaces (300) | 2 | **4** | 4 | 5 | **6** |
| Litres (300) | 287 | 142 | 293 | 286 | 126 |
| A lone one (300) | 187 | 122 | 177 | 179 | 122 |
| A letter O before a number or sign (400) | 165 | 51 | 102 | 172 | 68 |
| Postcodes and "No. 5" (400) | 21 | 11 | 60 | 29 | 18 |
| Points, commas, colons and fractions (800) | 92 | 22 | 59 | 97 | 15 |

It fails the rule a third time. In 3,000 more sums without spaces it is level, with 38 wrong instead of 39, and in 3,000 more codes with a zero it is level or a little worse, with 255
instead of 242. In TXT-001, with new lines, it misread 25 amounts, 43 formulas and 35 codes with a zero ([output](fourth-run-txt-001.txt)). The one before misread 28, 80 and 30 of the same lines.
**The prediction fails in three rows:** litres, lone ones and letters O.

**In the whole reader all three fail, too.** It read practice pictures with each of them: scanned and photographed receipts and signs, which are real, and drawn pages full of codes. The third also read real slides, and the second real screens. Numbers on
receipts that it mended and broke, and what got worse elsewhere:

| Round | Mended | Broken | Worst | Elsewhere |
|---|---|---|---|---|
| First | 8 | **12** | "000181747712" read as "000101747712", 87% sure, and "1.47" as "147", 98% sure | 10 fewer words right on scanned receipts, 1 on signs and 7 on code pages, 2 of those clean dates |
| Second | 8 | 6 | The same "000101747712", 82% sure | 4 fewer words right on signs, 6 on code pages, cut in two as in "v1 .22.4", more than 98% sure, 3 on Mac screens and 1 on blurred receipts |
| Third | 4 | **10** | The same "000101747712", 81% sure | 9 fewer words right on scanned receipts, 4 on signs, 7 on slides and 1 on code pages |

So drawn lines don't show whether a recogniser gets safer on real print. That is why it isn't enough to pass this test.

**Emojis and icons.** On five sets of practice pages, one of them real websites, what the whole reader gives held these letters and digits that are pieces of emojis or icons:

| Recogniser | Clean: emojis | icons | Blurred: emojis | icons |
|---|---|---|---|---|
| Before | 10 | 66 | 5 | 98 |
| Second round | 13 | 66 | 7 | 101 |

The first round read four of the sets, with 6 and 54 when clean and 2 and 69 when blurred, against 6 and 56, and 3 and 72 before. The third read only three of them and was stopped, because the receipts had already decided.
The prediction counted something else, one of the readings that the reader joins. Counted like that, it was 28 and 76 when clean and 17 and 132 when blurred before, and 29 and 73, and 15 and 125 with the
second round. Even so, the prediction's own numbers for the one before can't be repeated exactly. **That prediction failed too:** training on drawn slices of emojis hardly
changes whole pages. No number beside an emoji was lost, as predicted: 0 of 164, 216 and 128 in the three rounds.

**A rule that failed as well.** We tried to drop words of one or two letters that the reader is less than 60% sure of. It looked good, with 61 such scraps in 34,500 words, but that was counted on the wrong
data, one of the joined readings: most of them are never given anyway. In what the reader gives, the rule takes away 11 of 35,381 words, and 130 other scraps stay. In a review it dropped 23 of 1,330 units that were right on blurred or
shrunk drawings, such as the "ml" of "Dose 5 ml". A unit that vanishes without a sign is worse than a stray letter, so the rule isn't in the reader.

**Seeds.** The first, third and fifth run have the program's own lines. The second has `--seed 20270103` and the fourth `20270107`. The runs of TXT-001 have 20270102, 20270104 and 20270106. In
their outputs "before" is an older recogniser. So the one before this experiment read the same lines in runs of its own: the [first](first-run-txt-001-before.txt), [second](second-run-txt-001-before.txt) and
[fourth](fourth-run-txt-001-before.txt), where it stands as "retrained". The counts on 3,000 more sums and codes, and those on whole pictures, have no output here.

## What this doesn't show

- **Blur, photographs and worn print.** The drawn lines are clean. The real pictures were few: 30 scanned receipts, 20 photographed ones, 30 signs and, for one round, 30 slides.
- **Whether other training would do.** All three rounds went on from the same recogniser with much the same drawn lines. More lines of real print could do better, and nobody tried.
- **Pictures that nobody has seen.** The practice pictures have decided things before, also which mix of weights went into the test. The three rounds were tested one after the other, so the later ones were made with the results of the earlier ones in mind.
- **Anything new when it is repeated.** The three recognisers aren't in this repository, so `go run .` compares the one before with itself and ends well, although all five runs here ended with a failure. It becomes a test again
  when the recogniser changes.
- **Other systems.** On Windows the program doesn't find its Python, and there is no ONNX Runtime for the Mac with an Intel processor that GitHub lent us. Both failed when they were tried.
- **The training lines themselves.** The code that drew them isn't in this repository, because no recogniser that we kept was trained with it.
