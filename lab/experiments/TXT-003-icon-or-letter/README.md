# TXT-003 Can a look at the picture tell an icon from a letter or digit?

| | |
|---|---|
| **Question** | Can a small network that looks at the picture tell an icon that was read as a letter or digit from a real one, without losing a real one? |
| **Answer** | Open |
| **Evidence** | Level 0: nothing has run |
| **Decision** | Open |
| **Repeat it** | Open |
| **Date** | 2026-12-30 |
| **Next** | Q-13 |

## Prediction

Written before the first training.

On four sets of practice pages today's reader gives 78 icons and 8 emojis as letters or digits, and 82 and
4 when the pages are blurred. Nearly all are one or two signs long, and only one of its readings sees
them. That alone can't be the rule: on drawn pages with blurred units about 240 real short words of 3,963 are
seen by one reading too.

I expect that a network of under 1 MB, taught with four open icon sets and with text in open typefaces and from
real receipts and signs, recognises at least half of these icons, 80 of the 160, at a limit at which it takes
no real digit for an icon on the practice receipts, signs and drawn units. Round and upright icons, which look
like 0, O, 1 and I, will be the hardest, and blurred pages harder than clean ones.

It fails if at that limit fewer than 40 of the 160 are recognised, or if there is no limit that spares all
real digits. The limit is set on one half of the practice pictures and counted on the other.

Written before the first run of `test.py`, after the network was trained: with Tabler's icons and in typefaces it never saw, beyond the limit of 0.8,
it sees at least three in four clean icons, half of the blurred and a quarter of the badly blurred ones. It takes at most 2 in 1,000 clean letters and digits
for icons, 5 in 1,000 blurred and 20 in 1,000 badly blurred ones.

## Test

The network sees the place of each word of one or two letters or digits that the reader gives, with a little of what is around it.
Its icons come from Lucide, Phosphor, Bootstrap and Material Design Icons; the practice pages are drawn with Tabler's, which it
never sees. What is right comes from the program that drew the page, or from the people who typed the receipts and signs.

The case that has to fail: the same network with its answers shuffled between the words must lose real digits at the same limit.

## Result

Open.

## What this doesn't show

Open.
