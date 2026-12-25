"""Uses a word list to settle letters the recogniser is unsure of.

Only a word that is not in the list and was not read with full confidence is
looked at. The best fitting listed word replaces it when the picture speaks
nearly as well for it as for what was read. `TRUST` says how nearly. It was set
on the development pages, together with pages of names and invented words, which
must come through unharmed.
"""
import lzma
import math
from bisect import bisect_left
from pathlib import Path

import numpy as np

WORDS = Path(__file__).parent / "words"
TRUST = 4.0        # how much worse a listed word may fit, in natural logs of chance
SURE = 0.9995      # a word read with at least this confidence is left alone
SHORTEST = 3
NEVER = -1e9
AZ = "abcdefghijklmnopqrstuvwxyz"


def add(a, b):
    """log(exp(a) + exp(b))"""
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a)) if b > NEVER / 10 else a


def fit(grid, labels):
    """Log chance of exactly these labels over all the steps of `grid` (log chances, blank first): CTC."""
    path = [0]
    for k in labels:
        path += [k, 0]
    now = [NEVER] * len(path)
    now[0], now[1] = grid[0][0], grid[0][path[1]]
    for row in grid[1:]:
        new = []
        for s, k in enumerate(path):
            v = now[s]
            if s:
                v = add(v, now[s - 1])
            if s > 1 and k and k != path[s - 2]:
                v = add(v, now[s - 2])
            new.append(v + row[k])
        now = new
    return add(now[-1], now[-2])


class Speller:
    def __init__(self, charset, language="en", trust=TRUST):
        self.words = lzma.decompress((WORDS / f"{language}.txt.xz").read_bytes()).decode().split("\n")
        self.known = frozenset(self.words)
        self.trust = trust
        self.index = {c: i for i, c in enumerate(charset, 1)}
        self.small = [self.index[c] for c in AZ]
        self.large = [self.index[c.upper()] for c in AZ]
        self.starts = {}

    def begins(self, text):
        """Whether some listed word starts with `text`."""
        if text not in self.starts:
            i = bisect_left(self.words, text)
            self.starts[text] = i < len(self.words) and self.words[i].startswith(text)
        return self.starts[text]

    def search(self, grid, case, width=24, letters=7):
        """The listed word that fits best, in one case (str.lower, str.capitalize or str.upper), and how well."""
        def likely(row, columns):
            values = row[columns]
            return [(AZ[i], values[i]) for i in np.argsort(-values)[:letters] if values[i] > -9]

        beams = {"": (0.0, NEVER)}                         # start of a word: chance when it ends in a blank, in a letter
        for row in grid:
            small, large, new = likely(row, self.small), likely(row, self.large), {}
            for text, (blank, letter) in beams.items():
                both = add(blank, letter)
                capital = case is str.upper or case is str.capitalize and len(text) == 1
                a, b = new.get(text, (NEVER, NEVER))
                stay = letter + row[(self.large if capital else self.small)[ord(text[-1]) - 97]] if text else NEVER
                new[text] = add(a, both + row[0]), add(b, stay)
                first = case is str.upper or case is str.capitalize and not text
                for c, chance in large if first else small:
                    longer = text + c
                    if self.begins(longer):
                        a, b = new.get(longer, (NEVER, NEVER))
                        twice = text and text[-1] == c and not (case is str.capitalize and len(text) == 1)
                        new[longer] = a, add(b, (blank if twice else both) + chance)
            beams = dict(sorted(new.items(), key=lambda x: -add(*x[1]))[:width])
        found = [(add(*v), t) for t, v in beams.items() if t in self.known]
        return (max(found)[0], case(max(found)[1])) if found else (NEVER, "")

    def __call__(self, chars, grid):
        """The characters of one line, with doubtful words settled. `grid`: chance of each class at each step."""
        ends = [-1, *(i for i, c in enumerate(chars) if c[0].isspace()), len(chars)]
        out, grid = list(chars), np.log(np.maximum(grid, 1e-6)).astype(np.float64)
        for a, b in reversed([(a + 1, b) for a, b in zip(ends, ends[1:]) if b > a + 1]):
            i, j = a, b
            while i < j and not chars[i][0].isalnum():
                i += 1
            while j > i and not chars[j - 1][0].isalnum():
                j -= 1
            word = "".join(c[0] for c in chars[i:j])
            if len(word) < SHORTEST or not word.isascii() or sum(c.isalpha() for c in word) < 0.6 * len(word):
                continue
            if word.lower() in self.known:                 # letters that make a word support each other
                out[i:j] = [(c[0], math.sqrt(c[1]), *c[2:]) for c in chars[i:j]]
                continue
            if min(c[1] for c in chars[a:b]) >= SURE:
                continue
            first = (chars[i - 1][6] + chars[i][5] + 1) // 2 if i else 0
            last = (chars[j - 1][6] + chars[j][5] + 1) // 2 if j < len(chars) else len(grid)
            part, capitals = grid[first:last], sum(c.isupper() for c in word)
            cases = [str.upper] if capitals > 1 and capitals > len(word) / 2 else [str.lower, str.capitalize]
            chance, best = max(self.search(part, case) for case in cases)
            gain = chance - fit(part, [self.index[c] for c in word]) + self.trust
            if gain > 0:
                sure = max(min(c[1] for c in chars[i:j]), 1 / (1 + math.exp(-gain)))
                x0, x1 = chars[i][2], chars[j - 1][3]
                at = np.linspace(x0, x1, len(best) + 1)
                out[i:j] = [(c, sure, float(p), float(q), *chars[i][4:]) for c, p, q in zip(best, at, at[1:])]
        return out
