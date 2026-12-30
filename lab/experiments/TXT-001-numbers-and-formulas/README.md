# TXT-001 Does the retrained recogniser misread fewer numbers and formulas than the one before, and than PP-OCRv6?

| | |
|---|---|
| **Question** | Does the retrained recogniser misread fewer numbers and formulas than the one before it, and than PP-OCRv6? |
| **Answer** | Yes, in all three rows, and fewer than PP-OCRv6 too. But one code with a zero in ten is still read wrong, twice as many as we predicted |
| **Evidence** | Level 2: one run each of two models on Linux, 3,000 new lines each time |
| **Decision** | The first retrained recogniser was not kept, the second one is. When a zero stands alone after a letter, somebody has to check it |
| **Repeat it** | `go run .` on Linux, every week. It needs Python 3.11 or newer |
| **Date** | 30 December 2026 |
| **Next** | Q-03 and Q-05 |

## Prediction

Written before the retrained recogniser was finished, and before any of the three had read these lines.

The recogniser that reads every line first is retrained with drawn amounts, dates and formulas, because on
practice lines it ran prices that stand side by side together, and took the O of "H2O" for a zero. On the lines
of this test:

| Lines read wrong | Before | Retrained | PP-OCRv6 small |
|---|---|---|---|
| Amounts, one to three side by side | 5 to 15% | less than 2% | 2 to 10% |
| Formulas and other words with an O among digits | 40 to 60% | less than 15% | less than 15% |
| Codes with a zero, such as "T01" | less than 5% | less than 5% | less than 10% |

**What would change our mind:** we keep the recogniser from before if the retrained one reads more lines wrong than it
in any of the three rows, or cuts or joins more amounts. If PP-OCRv6 reads fewer lines wrong in a row than the retrained one, the
README has to say so.

## Test

[test.py](test.py) draws 3,000 lines and gives each to the three recognisers, cut out in the same way. What it writes
is what decides what is right. The lines are new in three ways: the ten typefaces of the group "test" in
[fonts.py](../../../training/fonts.py), which no training used, a program of its own that draws them, and a third of
the formulas, which are not in the training text. A line is right if all its words are, letter by letter.

The three are the recogniser of this repository, the one from before
([f9db078](https://github.com/gav4you/text-reader/blob/f9db078/textreader/models/latin.onnx)), and the small one of PP-OCRv6 that RapidOCR
3.10.1 brings along. PP-OCRv6 isn't ours, and the first two were trained from it.

**What has to fail:** the same answers with one planted mistake each: a digit changed, two amounts joined, an amount cut after its first digit, an O
turned into a zero. The score has to notice every one of them.

## Result

**First run, 29 December 2026: the prediction failed.** Lines read wrong, all of the
[output](first-run.txt):

| Lines read wrong | Before | Retrained | PP-OCRv6 small |
|---|---|---|---|
| Amounts, one to three side by side (2,000) | 322 | 21 | 186 |
| Formulas and other words with an O among digits (600) | 392 | 69 | 235 |
| Codes with a zero, such as "T01" (400) | 97 | **105** | 132 |

The score noticed all 3,000 planted mistakes. The retrained model cured the amounts and most formulas, but it had learned the O of "H2O" too
well. In another 393 codes such as "F06" it read the zero as an O in 74, and the one before in 22. So this model
wasn't kept. It was trained for one more round, with such codes beside the formulas.

Before this run the program stopped once with an error of its own, before any recogniser had read a line: it looked for a digit to
change in "NaOH".

**Second run, 30 December 2026,** with the model of that round and 3,000 other lines, drawn in the same way
([output](second-run.txt)):

| Lines read wrong | Before | Retrained again | PP-OCRv6 small |
|---|---|---|---|
| Amounts, one to three side by side (2,000) | 340 | 11 | 188 |
| Formulas and other words with an O among digits (600) | 344 | 69 | 207 |
| The same, only formulas that weren't in the training text (201) | 140 | 30 | 86 |
| Codes with a zero, such as "T01" (400) | 91 | 42 | 111 |

It is better than both others in every row, so it was kept. **The prediction still failed in the last row:** 10.5% are wrong
and we expected less than 5%. Formulas with 11.5% were close to the limit of 15%.

The program ended with a failure in both runs, because the prediction had failed. Since then it only fails if the retrained recogniser is worse than the
one before in any row, cuts or joins more amounts, or if the score misses a planted mistake. So the weekly
run can stay green, and still prints where the prediction was too hopeful. This was changed after the second run.

## What this doesn't show

- **Whole pictures.** These are single lines, cut out exactly. In the whole reader the larger recogniser reads unsure lines
  again, and it takes an O beside digits for a zero more often than this one.
- **Blur, photographs and worn print.** All lines are clean.
- **Lines from the world.** We chose what is in them, and the last kind of code was added to the training because the first run
  failed on it. The typefaces were new to the training both times, but the second run isn't a test that nobody had
  seen the like of.
- **A zero that looks like an O.** In some typefaces the two are nearly the same, and nobody could tell "C0" from "CO" alone.
- **PP-OCRv6 as people use it.** Its recogniser got our lines and could only choose from the characters that ours knows.
