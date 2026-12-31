# TXT-003 Does the new emoji reader name more emojis, in styles it learned from and in others, and does it mix up fewer of them with text?

| | |
|---|---|
| **Question** | Does the new emoji reader name more emojis than the one before, in styles it learned from and in others, and does it mix up fewer of them with text? |
| **Answer** | Yes for emojis, most of all black outlines (28% to 88%) and blur. Text is taken for emojis less often, but no more of it is read right. Plain icons are taken for emojis more often, emojis that look like signs are missed more often on clean pages, and no style is at 100% |
| **Evidence** | Level 2: one run on Linux, with 17,602 emojis in 14 styles and twice six sets of look-alikes, each clean and blurred |
| **Decision** | The new emoji reader is kept. Icons need a check of their own |
| **Repeat it** | `go run .` on Linux, Windows and Mac. It only counts the recorded answers again. Reading the pages again is under Test |
| **Date** | 31 December 2026 |
| **Next** | Q-09 and Q-13 |

## Prediction

Written after the last change to the networks and rules, and before either reader had read any of these pages.

Both naming networks were trained further with Twemoji, Google's black outlines and more small and blurred pictures, and with signs,
letters and labels that are no emojis. The finder was trained further with black-and-white emojis and such signs. On practice pages, among them Apple's, Samsung's and Toss Face's emojis,
that helped most with black outlines and blur. We expect these shares of emojis to be named right:

| Style | Learned from it? | Clean | Blurred |
|---|---|---|---|
| Noto, both kinds of Fluent | Yes | 98 to 100% | 93 to 98% |
| Twemoji | Yes, now | 97 to 100% | 91 to 97% |
| Noto Emoji, black outlines | Yes, now | 84 to 90% | 74 to 81% |
| Samsung | No | 93 to 97% | 80 to 86% |
| Apple | No | 90 to 94% | 77 to 83% |
| WhatsApp, Facebook, Messenger | No | 88 to 94% | 75 to 82% |
| Toss Face | No | 80 to 85% | 69 to 74% |
| OpenMoji | No | 73 to 78% | 59 to 64% |
| Noto 3D, never tested before | No | 88 to 96% | 75 to 88% |
| Mona, never tested before | No | 60 to 85% | 45 to 75% |

The styles of the last two rows are new to us, so those two are guesses.

On pages of look-alikes we count three mix-ups. On practice pages in seven styles, text was taken for an emoji 36 times before and 15
times now when clean, but 45 and 46 times when blurred. An emoji was taken for text 117 and 98 times when clean, 92 and 82 when blurred. For icons
hardly anything changed. So here we expect clearly fewer texts taken for emojis on clean pages, somewhat fewer emojis taken for text, and about
the same for the rest.

**What would change our mind:** we don't ship the new reader as it is if it names fewer emojis in any style, clean or blurred, by more than one in a hundred, or if
it takes more text for emojis on clean pages. The program fails already when it names one fewer in any style, or mixes up one more in any of the three ways, so that nobody
overlooks it.

## Test

Two kinds of pages, drawn once with typefaces, words and icons of the group "test", which no training used:

- **Every emoji once** in 14 styles, among ordinary words, some alone, some two together, some beside numbers.
- **Look-alikes** in six styles: signs, single letters and digits, sums, and letters on coloured buttons and circles. Between them are emojis that look like text, such as ➖,
  🔜 and 🅰, as many others, and plain icons.

Each page is read clean, and blurred: shrunk to 70%, enlarged again and saved as a poor JPEG. The whole text reader reads it, once with the new emoji reader and once
with the one before ([23a2625](https://github.com/gav4you/text-reader/tree/23a2625)). An emoji counts only if the right one is reported in its place. What the
page was drawn from decides what is right. We know of no other open reader that names emojis on a whole page, so there is only ours to compare with.

[read.py](read.py) reads and writes down what was read, in `answers.json` and `mixed.json`. The program in Go counts it, and compares it with the tables here.

**What has to fail:** each right answer changed into another emoji, all answers moved on by one place, each text turned into an emoji and each emoji and icon
into letters. The count has to notice every one.

To read again takes about nine hours on four processor cores:

```
python -m emojireader.benchmark.pages twemoji --group test --seed 300 --out twemoji.pkl
python -m emojireader.benchmark.alike draw twemoji --group test --seed 300 --out alike-twemoji.pkl
python lab/experiments/TXT-003-emoji-styles/read.py answers.json new twemoji.pkl
python lab/experiments/TXT-003-emoji-styles/read.py mixed.json new alike-twemoji.pkl --alike
```

For the second reading it was `--seed 400` and `again.json`. Do the same with `before` and `--reader` for a checkout of the earlier commit. The drawings of Samsung, Apple, WhatsApp, Facebook, Messenger, Noto 3D and Mona aren't ours to
pass on. Whoever has them can give a folder of pictures instead of a name.

## Result

**Emojis named right**, one run, 30 and 31 December 2026:

| Style | Learned from it? | Emojis | Before, clean | New, clean | Before, blurred | New, blurred |
|---|---|---|---|---|---|---|
| Noto (Google, older Android) | Yes | 1306 | 99.2% | 99.5% | 97.2% | 98.0% |
| Fluent, 3D (Microsoft) | Yes | 1295 | 99.0% | 99.4% | 92.1% | 95.8% |
| Fluent, flat (Microsoft) | Yes | 1270 | 99.1% | 99.0% | 93.9% | 96.1% |
| Twemoji (X, Discord) | Yes | 1299 | 92.5% | 98.5% | 82.8% | 95.1% |
| Noto Emoji, black outlines (Google) | Yes | 1299 | 28.3% | 88.3% | 29.7% | 78.4% |
| Samsung | No | 1302 | 94.6% | 95.2% | 81.2% | 84.5% |
| Apple | No | 1302 | 91.1% | 92.0% | 75.1% | 78.7% |
| WhatsApp | No | 1302 | 91.0% | 91.2% | 73.7% | 77.1% |
| Facebook | No | 1302 | 89.0% | 89.3% | 74.8% | 77.7% |
| Messenger | No | 726 | 86.4% | 88.6% | 72.6% | 74.1% |
| Toss Face | No | 1299 | 82.1% | 83.7% | 68.7% | 73.5% |
| OpenMoji | No | 1299 | 71.2% | 77.8% | 54.0% | 63.4% |
| Noto 3D (Google, newest Android), never tested before | No | 1299 | 98.4% | 98.8% | 90.1% | 93.0% |
| Mona, never tested before | No | 1302 | 79.6% | 81.7% | 75.2% | 78.0% |

The new one is better in 27 of 28 comparisons. In Fluent's flat style it named one emoji fewer on clean pages, 1,257 instead of 1,258. Of the 23,815 ordinary
words beside the emojis, mostly the same 1,770 drawn 14 times, both missed the same number, 14 clean and 15 blurred. The new one reported fewer wrong or extra words, 1,581 instead of 1,754 clean and 2,252 instead of 2,541
blurred, but more of them in 5 of the 28 comparisons. The count noticed every planted mistake.

**Mix-ups,** as numbers of things:

| Style of the emojis | Learned from it? | What | Things | Before, clean | New, clean | Before, blurred | New, blurred |
|---|---|---|---|---|---|---|---|
| Twemoji | Yes | Text taken for an emoji | 1494 | 14 | 6 | 10 | 6 |
| Twemoji | Yes | Emoji taken for text | 344 | 16 | 10 | 10 | 8 |
| Twemoji | Yes | Icon taken for either | 66 | 4 | 5 | 4 | 9 |
| Noto | Yes | Text taken for an emoji | 1475 | 14 | 11 | 13 | 6 |
| Noto | Yes | Emoji taken for text | 340 | 10 | 10 | 9 | 7 |
| Noto | Yes | Icon taken for either | 66 | 4 | 5 | 6 | 8 |
| Noto Emoji, black outlines | Yes | Text taken for an emoji | 1488 | 16 | 9 | 8 | 4 |
| Noto Emoji, black outlines | Yes | Emoji taken for text | 341 | 38 | 31 | 27 | 21 |
| Noto Emoji, black outlines | Yes | Icon taken for either | 66 | 4 | 5 | 6 | 10 |
| Apple | No | Text taken for an emoji | 1489 | 16 | 10 | 10 | 5 |
| Apple | No | Emoji taken for text | 341 | 24 | 19 | 15 | 11 |
| Apple | No | Icon taken for either | 66 | 4 | 5 | 6 | 9 |
| Toss Face | No | Text taken for an emoji | 1480 | 15 | 7 | 12 | 6 |
| Toss Face | No | Emoji taken for text | 339 | 15 | 12 | 10 | 9 |
| Toss Face | No | Icon taken for either | 66 | 3 | 4 | 7 | 9 |
| OpenMoji | No | Text taken for an emoji | 1478 | 16 | 11 | 14 | 11 |
| OpenMoji | No | Emoji taken for text | 335 | 22 | 20 | 19 | 17 |
| OpenMoji | No | Icon taken for either | 66 | 5 | 6 | 8 | 8 |

All six together: text taken for an emoji went from 91 to 54 clean and from 67 to 38 blurred, and emojis taken for text from 125 to 102 and from 90 to 73. **Icons got worse,** from
24 to 30 clean and from 37 to 53 blurred. The new ones are icons of a ribbon, a music note, a wine glass or a flying saucer, drawn as outlines like the
black emojis it has now learned: it calls them 🎗, 🎵, 🍷 and 🛸. The six sets show the same texts and icons, only the emojis differ, so a single icon can count six times.

What became of everything on those pages, all six sets together:

| What | Became | Before, clean | New, clean | Before, blurred | New, blurred |
|---|---|---|---|---|---|
| Text | right | 7364 | 7363 | 7182 | 7193 |
| Text | taken for an emoji | 91 | 54 | 67 | 38 |
| Text | read wrong | 1102 | 1116 | 1295 | 1299 |
| Text | not read | 347 | 371 | 360 | 374 |
| Emoji | right | 1565 | 1702 | 1429 | 1609 |
| Emoji | taken for text | 125 | 102 | 90 | 73 |
| Emoji | another emoji | 115 | 118 | 197 | 181 |
| Emoji | not read | 235 | 118 | 324 | 177 |
| Icon | right | 372 | 366 | 359 | 343 |
| Icon | taken for an emoji | 1 | 7 | 20 | 36 |
| Icon | taken for text | 23 | 23 | 17 | 17 |

**So less text is taken for emojis, but no more text is read right.** Most of what is no longer taken for an emoji isn't read at all now, or is read as something else, such as ● as •.

**Emojis that look like signs got worse too.** ➕, ✖, ❕, ➖ and the like were named right 199 times of 258 before and 186 times now when clean, and 189 and 181 times when blurred. The networks have learned that such signs are no emojis.

What is still taken for an emoji is mostly ◆ for 🔷, ■ for 🔳, ÷ for ➗, and ? and ! for ❔ and ❕. What is still taken for text looks like it, such as 💲, ❔, ✖ and 🔺.
About a third are numbers, 29 of 102 clean: a number that is read surely stays, even on 💯 or 🔟. That is on purpose, because a lost number is worse than a lost emoji. But 17 of
those 29 were never there, such as a "3" for ♿, a "0" for 🗝 and an "8" for ♾, and once "💤 1" was read as "21". The reader before made about 20 such mistakes of 34, so this is an old fault, and a dangerous one.

**Where the prediction was wrong:** Messenger's emojis got 74.1% when blurred and we expected at least 75%. Noto 3D (98.8% and 93.0%) and Mona when blurred (78.0%)
are better than we guessed. On blurred look-alikes we expected no gain and there was one, and we didn't expect the icons to get worse.

**Changed after the run:** this record was called TXT-002 until another one took that number. The program failed at first, as it was meant to, because of the one emoji in Fluent's flat style and the icons. Now it prints those
and fails where the prediction says that we would change our mind: more than one emoji in a hundred fewer in a style, or more text taken for emojis on clean
pages. The drawn pages list every icon twice, as its frame and its drawing. We noticed this in the first count, which had 48, 60, 74 and 106 icons, and took the
second ones out of `mixed.json`. The prediction now also names three of the styles that the practice pages showed; its numbers are as they were. What either reader read was not changed or read again.

## Second reading, after a review

A review of the first reading found that a sign that was read clearly could still be replaced by an emoji that was hardly sure: "@" (100% sure) became 🔃 (36% sure), and "✓" became ✅. The reader before had the
same hole. It also found that the new rule for words written on emojis was too loose: "bank" could have become 🔙. So two rules were changed. The networks weren't.

- A single sign that was read at least 80% surely always stays, whatever emoji is found there.
- A word speaks for an emoji only if it is exactly what is written on it.

On practice pages this cost 4 of 1,578 emojis on clean look-alike pages, none on blurred ones, and 2 of 4,200 in seven styles. The table of 14 styles above is from before this change and wasn't read again.
But the change is about look-alikes, so both readers read six new sets of those, drawn with `--seed 400`, that nobody had looked at.

**Prediction,** written before that: as many texts read right as before, give or take one in 200. At most two thirds as many texts taken for emojis when clean, and fewer when blurred. At least 100 more emojis
right, clean and blurred. Fewer emojis taken for text, but by less than in the first reading. More icons taken for emojis, as in the first reading. We don't ship it if it takes more text for emojis when
clean, or reads more than one text in 200 fewer right. The program checks both.

**Result,** one run, 31 December 2026:

| What | Became | Before, clean | New, clean | Before, blurred | New, blurred |
|---|---|---|---|---|---|
| Text | right | 7566 | 7567 | 7476 | 7480 |
| Text | taken for an emoji | 39 | 15 | 50 | 37 |
| Text | read wrong | 975 | 975 | 1079 | 1082 |
| Text | not read | 358 | 381 | 333 | 339 |
| Emoji | right | 1507 | 1677 | 1429 | 1580 |
| Emoji | taken for text | 172 | 142 | 160 | 137 |
| Emoji | another emoji | 102 | 117 | 161 | 163 |
| Emoji | not read | 288 | 133 | 319 | 189 |
| Icon | right | 371 | 366 | 352 | 346 |
| Icon | taken for an emoji | 1 | 6 | 0 | 6 |
| Icon | taken for text | 24 | 24 | 44 | 44 |

On clean pages the new reader lost no text that the one before had read right. When blurred it lost four signs of 7,476 texts, each a sign with a wrong emoji joined to it, such as "%" as "➗%".
As in the first reading, most text that is no longer taken for an emoji isn't read at all, so there is hardly more text right.

Still worse than before: emojis that look like signs were named right 146 times of 238 instead of 158 when clean (151 and 150 when blurred), and one icon is now taken for 🏗, another for 🕑 when blurred.
A number was read in the place of an emoji 48 times clean and 64 times blurred, 49 and 69 before. Of those numbers, 19 clean and 34 blurred were never there, 21 and 40 before. The others stood beside the emoji or on it.

**Where the prediction was wrong:** we expected a smaller gain in emojis taken for text than in the first reading. It was larger, 30 and 23 fewer instead of 23 and 17. The rest came out as expected.

**Changed after the second reading:** a second look by the reviewer found two new mistakes on large emojis: 🙌 became "▲ ▲" and ⛑ became "+", because pieces of the drawing were read as signs. So a sign now stays only if it is at
least half as high as the emoji. Fractions such as ½ now count as numbers. On all practice pages, the look-alikes and the seven styles, nothing changed in the counts. The pages above were not read again.

## What this doesn't show

- **The 14 styles with the final rules.** Those pages were read before the last change of two rules, see the second reading.
- **Captions under large emojis.** In a check with 48 large emojis, each with a word right below it, the new reader lost four clearly read words such as "Paint" and "Bread" to the emoji above, and the one before lost three.
- **Real screenshots and photos.** All pages are drawn by us, with Chromium.
- **Icons.** There are only 66 different ones here, so the numbers for them are rough.
- **How it compares with others.** Only our own two readers were measured.
- **Whether it never saw those styles.** Its donors learned from pictures found on the web, and nobody knows which emojis were among them. Noto 3D also looks much like the older Noto, which
  it learned from.
- **The space between two emojis.** Two emojis side by side count as right here, whether they were read as one word or two.
- **Styles nobody tried,** such as the emojis of Windows 10 and JoyPixels.
