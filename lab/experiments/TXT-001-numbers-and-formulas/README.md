# TXT-001 Does the retrained recogniser misread fewer numbers and formulas than the one before, and than PP-OCRv6?

| | |
|---|---|
| **Question** | Does the retrained recogniser misread fewer numbers and formulas than the one before it, and than PP-OCRv6? |
| **Answer** | Open |
| **Evidence** | … |
| **Decision** | … |
| **Repeat it** | `go run .` on Linux, every week. It needs Python 3.11 or newer |
| **Date** | 29 December 2026 |
| **Next** | … |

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
