# TXT-005 Can a look at the picture tell an icon from a letter or digit?

| | |
|---|---|
| **Question** | Can a small network that looks at the picture tell an icon that was read as a letter or digit from a real one, without losing a real one? |
| **Answer** | In part. On practice pages it removes 44 of 172 such letters and digits and marks 61 more as unsure, and of 32,094 right words it loses none. On tables of single digits it loses 2 of 3,934, both on pages shrunk to half or a third |
| **Evidence** | Level 1: it works here, on pictures that we drew and on practice pictures. Nobody has read unseen pages with it |
| **Decision** | It goes into the reader. A word that it takes out comes back, as unsure, with `unsure=True` |
| **Repeat it** | `go run .` in this folder, on Linux, about one minute. The counts on whole pages have no program here |
| **Date** | 30 December 2026 |
| **Next** | Q-14 |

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

Written before the fourth training, on 30 December. An independent review had found that the check marks 321 of 1,117 right digits and
letters in rings, badges and keys as unsure, and had taken 14 out. The fourth round learns with 30% of its icons and letters
in such frames. I expect that fewer than 110 of the 1,117 are marked, that this test passes again with a new seed, and that the
icons removed or marked on the practice pages drop by no more than ten. If more than 220 are still marked, or this test fails, the third network stays.

Written after the fourth training and before its first run in `test.py`, which now also puts icons and letters in rings, badges and keys: there it sees at
least half of the icons, takes at most 10 of 2,000 letters and digits for icons, and marks at most 100 as unsure. The third network, which never learned frames, has to fail that.

Written before the fifth training had ended. The fourth network failed the new part of the test: 20 of 2,000 letters in frames were taken for icons and 120 marked,
mostly capitals in tight, filled badges. The fifth round learns with tighter frames and more lone letters in them. With new places drawn (another seed) it passes every part.
If it doesn't, the fourth stays and the record says that it failed.

## Test

The network sees the place of each word of one or two letters or digits that the reader gives, with a little of what is around it.
Its icons come from Lucide, Phosphor, Bootstrap and Material Design Icons; the practice pages are drawn with Tabler's, which it
never sees. What is right comes from the program that drew the page, or from the people who typed the receipts and signs.

The case that has to fail: the same network with its answers shuffled between the words must lose real digits at the same limit.

## Result

**The test passed at the third try.** Letters and digits taken for icons, of 2,000, and icons recognised, all with icons and typefaces that the network never saw:

| Run | Network and limit | Clean | Blurred | Badly blurred | |
|---|---|---|---|---|---|
| [First](first-run.txt) | Second, 0.8 | **10**, 97.0% | **14**, 95.7% | **57**, 92.2% | Failed: mostly Q and O were taken for icons |
| [Second](second-run.txt) | Second, 0.95 | 0, 95.2% | 2, 90.6% | 15, 88.0% | Passed |
| [Third](third-run.txt) | Third, 0.9 | 2, 96.0% | 2, 94.2% | 10, 88.8% | Passed |
| Allowed | | 4, 75% | 10, 50% | 40, 25% | |

The network was trained three times, and the first one never came to this test. The rules of the test stayed as they were. After the first run the limit was made stricter, and then the third network was trained without the icons that show a letter,
such as a brand's G. Both limits were chosen on other typefaces and on the practice pages, and each run drew new places. With the answers
shuffled, 44 to 48% of the letters are lost, so the test can fail.

**In the reader** a word goes only if the network is more than 90% sure, only one of the reader's readings has it and it's at least 14 pixels high. From 50% on, a word becomes unsure. On four sets of drawn practice pages, clean and blurred:

| | Words | Taken out | Made unsure |
|---|---|---|---|
| Right words | 32,094 | 0 | 2: "3+" and "(b." |
| Icons read as text | 160 | 40 | 58 |
| Emojis read as text | 12 | 4 | 3 |

**The prediction was too hopeful.** It said 80 of the 160 icons, and 40 are taken out. That is exactly the number below which it would have failed. With those made unsure it's 98. The icons that the reader misreads are harder than others: in the test
above nine in ten are recognised. The network is also twice as large as predicted, 1.9 MB instead of under 1. And the limit wasn't set on one half of the practice pictures and counted on the other, as planned, but on all of them.

**On real pictures**, 183 practice ones of receipts, signs, slides, Windows and Mac screens and drawn code pages, it takes out 21 of 2,973 short words. We looked at all of them: none is text. Nine are the cross that closes a window,
read as "X", and some are signs that do show a letter, such as Word's W. About 18 right words became unsure, such as "RM", "OR" and "52".

**Lone digits are the worst case.** On 93 drawn tables of single digits, some of them blurred or shrunk, 2 of 3,934 digits that were read right are lost: a 9 on a page shrunk to a third and a 0 on one shrunk to half. Another 43 became unsure.

## What this doesn't show

- **Unseen pages.** The practice pages had a say in the limits, so expect less elsewhere. Only the test's own icons and typefaces were new.
- **Three in four misread icons.** 120 of the 160 stay as letters or digits, 62 of them unmarked, because two readings agree, the box is low or the network isn't sure.
- **Longer words.** Icons that became three or more letters aren't looked at.
- **Whether every digit is safe.** Two weren't. Where a lone digit in a small picture matters, read with `unsure=True`, which gives it back.
- **Icons that show a letter.** Whether a W in a logo is text is a matter of taste. The network was taught neither way.
- **Repeating the training.** Its places were drawn and cut with [training/icons.py](../../../training/icons.py), but the first two rounds with earlier versions of it, so it won't give the same weights again.
- **Other systems.** This ran only on Linux.
