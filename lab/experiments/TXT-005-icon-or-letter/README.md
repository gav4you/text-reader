# TXT-005 Can a look at the picture tell an icon from a letter or digit?

| | |
|---|---|
| **Question** | Can a small network that looks at the picture tell an icon that was read as a letter or digit from a real one, without losing a real one? |
| **Answer** | In part. Of 143 icons read as letters or digits on practice pages it removes 28 and marks 25 as unsure. Of 10,129 right short words on 543 pictures it loses none and marks 46. On tables of single digits, most of them blurred or shrunk, it loses 2 of 3,934 |
| **Evidence** | Level 2: it did, here, on pictures that we drew and on practice pictures. Nobody has read unseen pages with it |
| **Decision** | It goes into the reader. A word that it takes out comes back, as unsure, with `unsure=True` |
| **Repeat it** | `go run .` in this folder, on Linux, about one minute. The counts on whole pages have no program here |
| **Date** | 31 December 2026 |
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

**The test passed with the fifth network.** Letters and digits taken for icons, of 2,000, and icons recognised, all with drawings and typefaces that no training used:

| Run | Network and limit | Clean | Blurred | Badly blurred | In a frame | |
|---|---|---|---|---|---|---|
| [First](first-run.txt) | Second, 0.8 | **10**, 97.0% | **14**, 95.7% | **57**, 92.2% | | Failed: mostly Q and O |
| [Second](second-run.txt) | Second, 0.95 | 0, 95.2% | 2, 90.6% | 15, 88.0% | | Passed |
| [Third](third-run.txt) | Third, 0.9 | 2, 96.0% | 2, 94.2% | 10, 88.8% | | Passed |
| [Fourth](fourth-run.txt) | Third, 0.9 | 0, 96.3% | 3, 92.8% | 12, 89.6% | **555**, 89.8% | Failed, as it had to |
| [Fifth](fifth-run.txt) | Fourth, 0.9 | 1, 96.8% | 3, 94.2% | 14, 92.3% | **20**, 92.8% | Failed: mostly capitals in filled badges |
| [Sixth](sixth-run.txt) | Fifth, 0.9 | 0, 95.5% | 1, 90.3% | 2, 85.2% | 2, 94.0% | Passed |
| Allowed | | 4, 75% | 10, 50% | 40, 25% | 10, 50% | |

In frames the fifth network marks 34 of 2,000 letters as unsure, the fourth 120 and the third 1,105; 100 are allowed. No rule of the test was made easier. The part with frames came later,
and the second, third and fifth network each answer a failure or a finding. The first network never came to this test. With the answers shuffled, 43 to 59% of the letters are lost, so the test can fail.

**The first version for the reader wasn't safe, and our own pages didn't show it.** It passed the third run and lost none of 32,094 right words on drawn practice pages. An independent
review then drew charts, forms and badges, and on them it took out 101 of 5,873 right short words, such as "17" and "kg" along the side of a chart, and digits in red badges.
It took a word out if only one of the reader's readings had it. But labels that run up are read by one reading only, on purpose, and digits in badges often are. Of the 32,094 words only 4 were in that place. Now:

- **Taken out** is only a word that the reader was unsure of anyway, that one reading has, that is at least 14 pixels high, and of which the network is more than 90% sure.
- **Marked as unsure** is every other one from 50% on.
- **Left alone** are lines that run up or down, and letters with an accent, which the network never learned.
- **With `scales=(1,)`** nothing is taken out. There it still took out 7 of 1,344 right words, all in badges, rings or struck through.
- **`unsure=True`** gives back every word that was taken out. Before, it missed 2 of 173.

**In the reader**, on 543 pictures, each read once, with the emoji reader from before [TXT-003](../TXT-003-emoji-styles). Only words of one or two letters or digits are looked at:

| | Short words | Could be taken out | Taken out | Marked |
|---|---|---|---|---|
| Right, on the reviewer's pages | 5,920 | 3 | 0 | 32 |
| Right, on drawn practice pages, clean and blurred | 3,170 | 1 | 0 | 2 |
| Right, on practice pictures: receipts, signs, slides, screens, code | 1,039 | 3 | 0 | 12 |
| Right, on tables of single digits and letters, most of them blurred or shrunk | 3,934 | 114 | **2** | 28 |
| Icons read as text, on drawn practice pages | 143 | 51 | 28 | 25 |
| Emojis read as text, there | 10 | 2 | 2 | 3 |

"Could be taken out" are those that the reader is unsure of, with one reading, 14 pixels high. **That column counts**: of 121 right words in that place 2 are lost, a 0 on a page shrunk to half and one out of focus. The large numbers beside it say little.
With `keen=None`, 1 of 1,230 right words is taken out, a 7 in a ring.

**The predictions.** The first was too hopeful: it said 80 of 160 icons, and the first version took out 40, exactly the number below which it would have failed. The safe rule takes out 28 of 143 and marks 25.
Its second condition was a limit that spares all real digits. There is none: 2 digits in the tables are lost. We keep the check, because the reader was unsure of both, it gives them back, and
the icons that it takes out are numbers that nobody wrote. The network is 1.9 MB instead of under 1. The limit was set on all practice pictures, not on one half.
The one for the fourth network held on the pages: 26 of 1,117 marked, and 51 icons removed or marked instead of 56. It failed the test. The one for the fifth held.

**A second independent review** drew 148 new pictures in 52 typefaces that the project never used: forms, seat maps, displays, highlighted and handwritten-looking signs, chart labels. Of 14,251 right short words 200 could be taken out and
3 were: a 9 in a ruled cell on a photographed page, the C of a blurred "°C" and a D on a page shrunk to half. `unsure=True` gave them back. 194 more became unsure, 1.4%, three times the share in the table above.
Of 102 icons from six other sets that were read as text, 13 went and 14 became unsure; those that stood as sure text fell from 32 to 18. On 13 pages with 655 right words in sideways lines none was touched; without the rule for these lines 617 would be marked, and no test had noticed that. Now one does.
The review also found that `unsure=True` didn't give back a taken word of less than 0.5, 1 of 14,678. It does now. Its idea for the losses that are left, to look at five places and take the mean, spared all 5 lost words of both reviews but was found on the same words, so it waits for new pages.

## What this doesn't show

- **Unseen pages.** The limits were chosen on the practice pages, whose icons are Tabler's like the test's, and with typefaces that the test has too. No network learned from either. The reviewer's pages led to the last two
  rounds, so they aren't unseen either. Expect less elsewhere.
- **Every misread icon.** 21 of 143 still stand as sure text, 46 before the check. Another 69 that it leaves alone were unsure already.
- **Unusual print.** Asked alone, the network takes 20% of the digits of a seven-segment display for icons, 24% of a pixel typeface, 5% of highlighted digits and 4 to 9% of days that are
  crossed out in a calendar, against 0.1% in ordinary typefaces. Only the rule that the reader must be unsure and one reading alone protects these.
- **Longer words, and icons taken for emojis.** They aren't looked at.
- **Whether every digit is safe.** Two weren't. Where a lone digit in a small picture matters, read with `unsure=True`.
- **Icons that show a letter.** Whether a W in a logo is text is a matter of taste. The network was taught neither way.
- **Repeating the training.** Its places were drawn and cut with [training/icons.py](../../../training/icons.py), but the first four rounds with earlier versions of it, so it won't give the same weights again.
- **The whole pages.** Their counts have no program here. The test fetches its icons and typefaces from npm, and stops if npm refuses.
- **Other systems.** This ran only on Linux.
