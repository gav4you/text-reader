# The board

What we want to know about text-reader, which finds and reads the words in screenshots and page designs. The
question that could stop it comes first, and of these the one with the cheapest test. The
[handbook](README.md) says how a question becomes an experiment.

The numbers here are from its [README](../README.md) of 25 December 2026. Pull requests
[3](https://github.com/gav4you/text-reader/pull/3) and [7](https://github.com/gav4you/text-reader/pull/7)
are changing how it reads, so they will change, too.

The owner decided on 29 December 2026 that Claude may merge its own pull requests here after a review.

- [What we trust](#what-we-trust)
- [Where it stands](#where-it-stands)
- [Next](#next)
- [Answered](#answered)

## What we trust

| | |
|---|---|
| **This decides what is right** | The words in a page's own code. Chrome makes a picture of the page, and the reader only gets the picture. Some pages are made up for this, and some are real websites |
| **This has to fail** | An answer with a mistake that we planted. [A test](../tests/test_reader.py) does that for two joined words and for an icon that became a letter. Nobody has tried other mistakes yet: Q-04 |
| **This says how good it is** | How many words are right in every letter, how many are wrong or shouldn't be there, how many icons became words, how many emojis are right, and the seconds for a page on one processor core |

## Where it stands

It is **ready** when it has passed gates 1 to 4, and every question in this table and in the
[next one](#next) is answered. The gates and the thirteen questions are those of the
[handbook](README.md#6-the-order-of-operations).

On 25 December 2026, **none of the thirteen is answered and seven are partly.** It has been compared with
two free readers, and it's clearly better on made-up pages. On real websites it isn't yet, and that is
where people would use it.

| Gate | Question | Answered? | Known so far | What is missing |
|---|---|---|---|---|
| 1. The problem is real | 1. Who has this problem, and what does it cost them? | Partly | We have it ourselves. [Image-Engine](https://github.com/gav4you/Image-Engine) reads the words in pictures of websites with Tesseract, and an icon can become a word there | What it costs others |
| | 2. What do they use today, and how good is that? | Partly | PP-OCRv6 and Tesseract, which are both free. On 40 made-up pages they get 96.1 and 94.4% of the plain words right, and 92.0 and 79.3% when the picture is blurred | Paid services, and language models that read pictures: Q-08 |
| | 3. What is the smallest thing that would already help? | No | We know of no program that uses it yet | One that does: Q-02 |
| | 4. Which result would make us stop? | No | | Q-01 has to say it before it starts |
| 2. It is right | 5. Does it give the same answer as something that we trust? | Partly | On the 40 made-up pages 99.9% of the plain words are right, and 97.7% when blurred. On 18 pictures of real websites it's 98.6%, but those were used for practice | Real websites that nobody has looked at before: Q-01 |
| | 6. When it can't give the right answer, does it say so? | Partly | Every word comes with a number from 0 to 1 that says how sure the reader is. Known mistakes are a name that becomes the word it resembles, such as "Quite" for "Quito", and an icon that becomes a word, 10 times in 1,484. A word that a person should look at is now marked `unsure`. [On photos out of focus](../README.md#photos-out-of-focus) that it had not seen, none of 20 sure words was wrong at steps 5 to 9, against 96 of 161 unsure ones | The same count on ordinary pages, and on numbers: Q-03 |
| 3. It is reliable | 7. How often does it fail? | No | Its tests run for every pull request, on Linux | The same pictures on other systems: Q-05 |
| | 8. What happens when something around it breaks? | No | An empty picture has no words, and a test checks that | Damaged, very large and very small pictures: Q-06 |
| 4. It is better | 9. Where is it better, and where is it worse? | Partly | On made-up pages it's better than PP-OCRv6 with blurred text, with icons (10 became words, against 222) and with emojis (65.6% are right, against none). On clean pictures of real websites it's worse: 98.6 against 98.9% of the words are right, and 386 against 294 are wrong or shouldn't be there. It's also slower, with 17 against 6 seconds for a page | Q-01 |
| | 10. How far does it go? | Partly | English and other languages with Latin letters, numbers, symbols and most emojis. No Hebrew. It reads a picture at two sizes, and with one it takes 5 seconds | How large a picture can be (Q-06), and Hebrew (Q-10) |
| 5. It works on real devices | | No | All its pictures come from Chrome on Linux. Apple's emojis were only tried as pictures on such pages | Screenshots from real phones and computers: Q-09 |
| 6. Others can use it | 11. Can a stranger use it? | No | The README has the commands. There is no version to install yet | Q-11 |
| | 12. Can a stranger repeat our results? | Partly | The README also has the commands to draw the pages, to train and to compare, and [all numbers](../benchmark/results/test.json) are here | Somebody who does it, and GitHub, which only runs the tests |
| 7. It is watched | 13. What will break it next year? | No | It runs only when a pull request changes. RapidOCR has a fixed version, and the other Python packages don't | Every week with the newest versions: Q-07 |

## Next

| | Question | How we find out | What it needs |
|---|---|---|---|
| Q-01 | Is it better than PP-OCRv6 on real websites, and which result would make us stop? | [real.py](../benchmark/real.py) lists 14 pages for a last test, and the README has no score for them. First write down which result would make us take PP-OCRv6 as it is. Then let both read them once, clean and blurred. These pages can only be new once, so this comes after the new models | Pull requests 3 and 7 |
| Q-02 | Does Image-Engine make better pages with it? | The same pictures with Tesseract, with PP-OCRv6 and with this reader. How many of the picture's words are right in the page that comes out? | Image-Engine's generator on its `main` |
| Q-03 | Does it know when it's wrong? | Shown so far only for random letters that are out of focus, on few words. Known to slip through as sure: a lost full stop ("2.5" as "25"), and "0.5 l" read as "0.51". Next, on the practice pages: how many of the words that it's at least 95% sure of are wrong, and how many of the wrong ones does it call unsure? | Nothing |
| Q-04 | Does the score notice a mistake? | Take the right words of a page and plant one mistake at a time: another letter, a missing accent, a word in the wrong place, one that is there twice. Which of them does the score miss? | Nothing |
| Q-05 | Does it read the same on every computer? | The same 20 pictures on Linux, Windows, a Mac and ARM. Is every word the same? | Nothing |
| Q-06 | What does it do with a strange picture? | One pixel, a page that is very long, 100 million pixels, a see-through or a grey picture, a damaged file. It has to read it, or say why it can't | Nothing |
| Q-07 | Do new versions of its parts change what it reads? | The same pages every Monday with the newest versions of its Python packages, and the scores next to those of the week before | Nothing |
| Q-08 | Is it better than a paid service, or than a language model that reads pictures? | The same pages through one of each, measured in the same way | **The owner**, because they cost money |
| Q-09 | Does it read the screenshots that people really make? | Pictures from phones and computers, with the letters and emojis of Apple, Google and Microsoft, light and dark | **People** who give us screenshots that we may use |
| Q-10 | Should it read Hebrew? | The README says what that takes: letters, fonts, a word list, and lines that go from right to left | **The owner** decides |
| Q-11 | Can a stranger use it? | They read a picture of their own with nothing but the README, and write down where they got stuck | **A person** who didn't build it, and **the owner** for a first version that can be installed |
| Q-12 | Does it read numbers and codes right, where one wrong sign matters most? | [TXT-001](experiments/TXT-001-numbers-and-formulas) says: fewer mistakes than PP-OCRv6 on clean lines, but one code with a zero in ten is wrong. [TXT-002](experiments/TXT-002-marks-and-spaces) says: three rounds of training on drawn lines cured much of "3 + 4" read as "3+4", but each made something else worse, on real receipts, on signs or on drawn codes, so none was kept. After that come lost and swapped marks inside numbers, such as "1.47" read as "147", numbers that one reading has cut in two, and blurred lines | Nothing |
| Q-13 | Does it name every emoji, whoever drew it, and know text from emojis? | [TXT-003](experiments/TXT-003-emoji-styles) says: clean, 99% in the styles it learned from in colour, 88% in black outlines and 78 to 99% in others, less when blurred. Next come icons that it takes for emojis or digits, and small blurred emojis | Nothing |
| Q-14 | Does it know an icon from a letter or digit? | [TXT-005](experiments/TXT-005-icon-or-letter) says: in part. A small network takes out 28 of 143 icons that were read as text on practice pages and marks 25 as unsure. It loses none of 10,129 right short words, and 2 of 3,934 on tables of single digits that are mostly blurred or shrunk. After that come unseen pages, icons that two readings agree on, and icons taken for emojis | New pages |

Under "What it needs" stands in bold what GitHub's computers can't do: a real device, a person who didn't
build the project, or the owner. Numbers are never used again.

## Answered

Nothing yet.
