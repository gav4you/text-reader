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


TAILS = "com com com org net io co app dev".split()
SHORT = "I'll we'll you'll he'd they're don't isn't can't won't it's that's I'm I've we've o'clock y'all".split()
STARTS = "b bl br c ch cl cr d dr f fl fr g gl gr h j k kl kr l m n p pl pr qu r s sh sk sl sm sn sp st str t th tr v w wh y z".split()
MIDDLES = "a e i o u ai au ea ee ia ie io oa oo ou y".split()
ENDS = ["", "", "", *"b ck d ff g k l ll lt m mp n nd ng nk nt p r rd rl rn rt s sk ss st t th tt x z".split()]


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

    def invented(self):
        """A name nobody has heard of, so that the letters themselves must be read."""
        r = self.rng
        return "".join(r.choice(STARTS) + r.choice(MIDDLES) + r.choice(ENDS) for _ in range(r.choice([1, 2, 2, 3])))

    def name(self):
        """Names as products and people have them: Klorint, PayBridge, iMerse, API, up-to-date, we'll."""
        r, w = self.rng, lambda: self.invented() if self.rng.random() < 0.6 else self.rng.choice(self.common)
        return r.choice([
            w, lambda: w().capitalize(), lambda: w().capitalize(), lambda: w().capitalize() + w().capitalize(),
            lambda: r.choice("ieax") + w().capitalize(), lambda: "".join(r.choice(ALPHABET[26:52]) for _ in range(r.randint(2, 5))),
            lambda: f"{w()}-{w()}", lambda: f"{r.choice(['sign', 'log', 'opt', 'check', 'set'])}-{r.choice(['up', 'in', 'out', 'off'])}",
            lambda: r.choice(SHORT), lambda: f"{w().capitalize()}'s", lambda: f"{w()}.{w()}@{w()}.{r.choice(TAILS)}",
            lambda: f"{w()}@{w()}.{r.choice(TAILS)}", lambda: f"{w()}.{r.choice(TAILS)}", lambda: f"@{w()}", lambda: f"{w().capitalize()} {r.randint(1, 99)}",
        ])()

    def word(self):
        r = self.rng
        if r.random() < 0.15:
            return self.name()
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
