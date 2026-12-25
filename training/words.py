"""Made-up text. Every tenth dictionary word (by hash) is kept for the benchmark."""
import hashlib
import random
from pathlib import Path

DICTIONARY = Path("/usr/share/dict/american-english")   # apt package `wamerican` (SCOWL)


def held_out(word):
    return hashlib.md5(word.lower().removesuffix("'s").encode()).digest()[0] % 10 == 0


def dictionary(held=False, path=DICTIONARY):
    words = [w for w in Path(path).read_text(encoding="utf-8").split() if len(w) < 16]
    return [w for w in words if held_out(w) == held]


MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DAYS = "Mon Tue Wed Thu Fri Sat Sun Monday Tuesday Wednesday Thursday Friday".split()
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class Text:
    """Random lines in the styles found on screens."""

    def __init__(self, words, charset, seed=0, emoji="", share=0.35):
        """`share`: how many lines hold an emoji among words. Nearly half as many again hold only emojis."""
        self.emoji, self.share = emoji, share
        self.words = words
        self.common = [w for w in words if w.isascii() and w.isalpha() and w.islower() and 2 <= len(w) <= 9]
        self.accented = [c for c in charset if c.isalpha() and not c.isascii()]
        self.symbols = [c for c in charset if not c.isalnum() and not c.isspace() and c not in emoji]
        self.rng = random.Random(seed)

    def word(self):
        r = self.rng
        w = r.choice(self.common if r.random() < 0.8 else self.words)
        if r.random() < 0.008:
            i = r.randrange(len(w))
            w = w[:i] + r.choice(self.accented) + w[i + 1:]
        return w

    def number(self):
        r = self.rng
        n = r.randrange(10 ** r.randint(1, 5))
        return r.choice([
            lambda: str(n), lambda: f"{n:,}", lambda: f"{r.random() * 100:.1f}%", lambda: f"{r.randrange(101)}%",
            lambda: f"{r.choice('+-−')}{r.random() * 30:.1f}%", lambda: f"{r.choice('$€£')}{n:,}.{r.randrange(100):02}",
            lambda: f"({r.randrange(100)})", lambda: f"#{n}", lambda: f"{r.randrange(20)} of {r.randrange(1, 60)}",
            lambda: f"{r.randrange(20)}/{r.randrange(1, 60)}", lambda: f"{r.choice(MONTHS)} {r.randint(1, 31)}",
            lambda: f"{r.choice(MONTHS)} {r.randint(1, 31)}, {r.randint(1990, 2035)}",
            lambda: f"{r.randint(1, 12)}:{r.randrange(60):02} {r.choice(['AM', 'PM', 'am', 'pm'])}",
            lambda: f"{r.randrange(24):02}:{r.randrange(60):02}", lambda: f"{r.randint(1, 59)}{r.choice('mhdwsKM')}",
            lambda: f"{r.randint(1990, 2035)}-{r.randint(1, 12):02}-{r.randint(1, 28):02}",
            lambda: f"v{r.randrange(10)}.{r.randrange(20)}.{r.randrange(20)}", lambda: f"{r.random() * 10:.1f}",
            lambda: f"+{r.randint(1, 99)} {r.randint(100, 999)} {r.randint(100, 999)} {r.randint(1000, 9999)}",
            lambda: f"{r.choice(DAYS)} {r.randint(1, 31)}", lambda: f"{r.randint(1, 99)}°",
        ])()

    def odd(self):
        r, w = self.rng, self.word
        return r.choice([
            lambda: f"{w()}@{w()}.com", lambda: f"www.{w()}.org/{w()}", lambda: f"{w()}_{w()}.pdf", lambda: f"@{w()}{r.randrange(100)}",
            lambda: f"#{w()}", lambda: f"⌘{r.choice('KSCVZ')}", lambda: f"Ctrl+{r.choice('ABCKPS')}", lambda: f"{w()}-{w()}",
            lambda: f"{w()}/{w()}", lambda: f"“{w()}”", lambda: f"‘{w()}’", lambda: f"({w()})", lambda: f"© {r.randint(1990, 2035)}",
            lambda: f"[{w()}]", lambda: f"{w()}…", lambda: f"{w()}™",
            lambda: "".join(r.choice(ALPHABET) for _ in range(r.randint(1, 10))),
            lambda: "".join(r.choice(self.symbols) for _ in range(r.randint(1, 3))),
        ])()

    def line(self):
        r = self.rng
        kind = r.random()
        if self.emoji and kind > 1 - 0.43 * self.share:
            return " ".join(r.choice(self.emoji) for _ in range(r.randint(1, 5)))
        if kind < 0.12:
            return self.number()
        if kind < 0.22:
            return self.odd()
        n = r.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 8])
        parts = [self.number() if r.random() < 0.10 else self.odd() if r.random() < 0.06 else self.word()
                 for _ in range(n)]
        style = r.random()
        if style < 0.40:
            parts[0] = parts[0][:1].upper() + parts[0][1:]
        elif style < 0.65:
            parts = [p[:1].upper() + p[1:] for p in parts]
        elif style < 0.77:
            parts = [p.upper() for p in parts]
        if n > 1 and r.random() < 0.40:
            i = r.randrange(1, n)
            if r.random() < 0.6:
                parts[i - 1] += r.choice([":", ",", ";", ";", ".", "!", "?"])
            else:
                parts.insert(i, r.choice(["·", "•", "|", "–", "—", "-", "&", "/", "→", "›", "+", "="]))
        if self.emoji and r.random() < self.share:
            some = "".join(r.choice(self.emoji) for _ in range(r.choice([1, 1, 1, 2, 3])))
            parts.insert(r.choice([0, 0, len(parts), r.randrange(len(parts) + 1)]), some)
        text = " ".join(parts)
        return text + r.choice(["", "", "", "", ".", "!", "?", "...", ":", ";", ";", ",", " →", " ›"])
