# TXT-002 Does the next recogniser keep the spaces, signs and letters O between short numbers?

| | |
|---|---|
| **Question** | Does the next recogniser keep the spaces, signs and letters O between short numbers? |
| **Answer** | Open |
| **Evidence** | … Level 0 to 5 as in the lab's README, such as "Level 2: one run on Linux" |
| **Decision** | … What do we keep, change or drop because of it? |
| **Repeat it** | `go run .` on Linux, Windows and Mac |
| **Date** | 30 December 2026 |
| **Next** | … The questions on the board that this leads to, such as Q-01 |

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
81 to 56 of 600, but wrong codes with a zero from 35 to **41** of 400, such as "T0" read as "TO".

**The prediction failed in three rows:** litres (35%, expected less than 15%), lone ones (48%, less than 10%) and letters O (22%, less than 15%).
We were also wrong about the one before: it misread 95% of the litres and 60% of the lone ones, not at most 60% and 10%. The
gap before a lone one is as wide as the gap that equal-width digits leave, so "13 1" and "131" look nearly the same.

This one was chosen from five mixes of the old and the new weights by practice lines in other typefaces, before these lines were read.

## What this doesn't show

… Where was it not tested, and what is a guess?
