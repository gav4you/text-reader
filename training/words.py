"""Made-up text. Every tenth dictionary word (by hash) is kept for the benchmark."""
import hashlib
import random
import re
import unicodedata
from pathlib import Path

DICTIONARY = Path("/usr/share/dict/american-english")   # apt package `wamerican` (SCOWL)


def held_out(word):
    return hashlib.md5(word.lower().removesuffix("'s").encode()).digest()[0] % 10 == 0


def dictionary(held=False, path=DICTIONARY):
    words = [w for w in Path(path).read_text(encoding="utf-8").split() if len(w) < 16]
    return [w for w in words if held_out(w) == held]


MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DAYS = "Mon Tue Wed Thu Fri Sat Sun Monday Tuesday Wednesday Thursday Friday".split()
APOSTROPHES = ("'", "'", "’")
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


BARE = {"ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ħ": "h", "ı": "i", "æ": "a", "Æ": "A", "œ": "o", "Œ": "O", "ß": "s"}
ROMAN = "II III IV VI VII VIII IX XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI III. IV. II. MCMXC".split()
TAILS = "com com com org net io co app dev".split()
OFTEN = "éèêëàâäáãåæçíìîïñóòôöõøœúùûüýßłńśźżąęćčšžřěğşıÉÈÀÄÅÆÇÖØÓÜÚŁŚŻČŠŽİ"           # what the larger languages use
ENDINGS = "co.uk de fr no se nl pl es it ch eu us ca edu gov info ly me tv ai".split()
SHORT = ("I'll we'll you'll he'd they're don't isn't can't won't it's that's I'm I've we've o'clock y'all let's what's who's you're "
         "didn't doesn't aren't wasn't couldn't").split()
STARTS = "b bl br c ch cl cr d dr f fl fr g gl gr h j k kl kr l m n p pl pr qu r s sh sk sl sm sn sp st str t th tr v w wh y z".split()
MIDDLES = "a e i o u ai au ea ee ia ie io oa oo ou y".split()
ENDS = ["", "", "", *"b ck d ff g k l ll lt m mp n nd ng nk nt p r rd rl rn rt s sk ss st t th tt x z".split()]


UNITS = "W V A G KG ML L CM MM M PCS GB MB K X OZ LB".split()


def alike(r):
    """A code in which S looks like 5, I and l like 1, or O like 0. As in real ones letters and digits seldom take turns, so what stands beside a sign helps to name it."""
    some = lambda letters, low, high: "".join(r.choice(letters) for _ in range(r.randint(low, high)))  # noqa: E731
    capitals, digits = ALPHABET[26:52], ALPHABET[52:]
    head = lambda low, high: some(r.choice([capitals, capitals, "SBOIZGDCQ"]), low, high)        # noqa: E731
    run = lambda low, high: r.choice(["", "", "0", "00", "1", "10"]) + some(digits, low, high)     # noqa: E731
    return r.choice([
        lambda: head(1, 3) + run(1, 8), lambda: head(1, 3) + run(1, 8), lambda: f"{head(2, 4)}{r.choice('-/ :')}{run(2, 7)}", lambda: f"{head(1, 3)}{run(2, 9)}-{r.choice([head(1, 1), run(1, 2)])}",
        lambda: f"({run(4, 7)}-{head(1, 1)})", lambda: run(1, 9), lambda: run(1, 9), lambda: f"{r.choice([r.randrange(1, 100), r.randrange(1, 60) * 50, r.randrange(1, 999)])}{r.choice(['', ' '])}{r.choice(UNITS)}",
        lambda: f"{r.randrange(1, 10 ** r.randint(1, 4))}.{r.choice(['00', '00', '00', '50', '90', '10', '05'])}", lambda: f"{r.randrange(1, 10 ** r.randint(1, 4))}.{r.choice(['00', '00', '50', '80'])}",
        lambda: f"{some(digits, 4, 4)}.{some(digits, 4, 5)}", lambda: f"v{r.randrange(4)}.{r.randrange(40)}.{r.randrange(30)}", lambda: some(capitals + digits, 5, 10),
    ])()


class Text:
    """Random lines in the styles found on screens."""

    def __init__(self, words, charset, seed=0, emoji="", share=0.35, marks=0.02, codes=0.03):
        """`share`: how many lines hold an emoji among words. Nearly half as many again hold only emojis.
        `marks`: how many words have an apostrophe or are a range of numbers.
        `codes`: how many are a code, an address, an exact number or a word with accents."""
        self.emoji, self.share, self.marks, self.codes = emoji, share, marks, codes
        self.words = words
        self.common = [w for w in words if w.isascii() and w.isalpha() and w.islower() and 2 <= len(w) <= 9]
        self.accented = [c for c in charset if c.isalpha() and not c.isascii()]
        self.variants = {}                                 # a letter's forms with an accent: a, à, á, ...
        for c in self.accented:
            self.variants.setdefault(BARE.get(c, unicodedata.normalize("NFD", c)[0]), []).append(c)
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

    def foreign(self):
        """A made-up word with one or two accents, as other Latin languages have them."""
        r = self.rng
        w = r.choice([self.invented().capitalize(), self.invented(), r.choice(self.common), r.choice(self.common).capitalize()])
        if r.random() < 0.1:
            return r.choice("ØÅÖÉÆ") + w.lower()
        for _ in range(r.choice([1, 1, 2])):
            at = [i for i, c in enumerate(w) if c in self.variants]
            if at:
                i = r.choice(at)
                often = [c for c in self.variants[w[i]] if c in OFTEN]
                w = w[:i] + r.choice(often if often and r.random() < 0.6 else self.variants[w[i]]) + w[i + 1:]
        return w

    def quoted(self):
        """Straight and curly quotes in every place they take."""
        r, w = self.rng, self.word
        a, b = r.choice(['""', '""', '""', "''", "''", "“”", "“”", "‘’"])
        return r.choice([
            lambda: f"{a}{w()}{b}", lambda: f"{a}{w()}{b}", lambda: f"{a}{w()} {w()}{b}", lambda: f"{a}{w()} {w()} {w()}{r.choice('.,?!')}{b}",
            lambda: f"{a}{w()}", lambda: f"{w()}{r.choice(['', '.', '?', '...', ','])}{b}", lambda: f"{w()}{r.choice(APOSTROPHES)}",
            lambda: f"{w()}{r.choice(APOSTROPHES)}s", lambda: f"{r.choice(APOSTROPHES)}{r.randrange(100):02}", lambda: f"({a}{w()}{b})",
        ])()

    def marked(self):
        """Words with an apostrophe, and ranges, whose dash is as often short as long."""
        r = self.rng
        low, dash = r.choice([r.randint(1, 99), r.randint(1, 12), r.randint(1500, 2035)]), r.choice("-–")
        return r.choice([
            lambda: r.choice(SHORT), lambda: r.choice(SHORT), lambda: f"{r.choice(self.common)}'s", lambda: f"{r.choice(self.common).capitalize()}'s",
            lambda: f"{r.choice(self.common)}s{r.choice(APOSTROPHES)}", lambda: f"{low}{dash}{low + r.randint(1, 60)}", lambda: f"({low}{dash}{low + r.randint(1, 60)})",
            lambda: f"{r.choice(MONTHS)} {r.randint(1, 15)}{dash}{r.randint(16, 31)}",
        ])()

    def coded(self):
        """What no word list helps with: codes, addresses, exact numbers, and words with accents."""
        r = self.rng
        some = lambda letters, low, high: "".join(r.choice(letters) for _ in range(r.randint(low, high)))  # noqa: E731
        capitals, small, digits = ALPHABET[26:], ALPHABET[:26] + ALPHABET[52:], ALPHABET[52:]
        who = lambda: r.choice([self.invented, lambda: r.choice(self.common)])()                 # noqa: E731
        user = lambda: who() + r.choice(["", f"{r.choice('._-')}{who()}", some(digits, 1, 3), f"{r.choice('._')}{some(small, 1, 2)}"])  # noqa: E731
        site = lambda: f"{r.choice(['', '', who() + '.'])}{who()}.{r.choice(TAILS + ENDINGS)}"   # noqa: E731
        path = lambda: "/" + r.choice([who(), some(small, 3, 9), some(ALPHABET, 5, 11), f"{who()}-{who()}", f"v{r.randrange(10)}", f"{some(digits, 4, 4)}.{some(digits, 4, 5)}",  # noqa: E731
                                       f"{who()}.{r.choice(['html', 'php', 'pdf', 'png', 'js'])}", f"?{some(small, 1, 3)}={some(small, 1, 6)}"])
        code = lambda: r.choice([  # noqa: E731
            lambda: some(capitals, 4, 10), lambda: f"{some(capitals, 3, 5)}-{some(capitals, 3, 5)}", lambda: some(digits + "abcdef", 6, 12), lambda: f"0x{some(digits + r.choice(['ABCDEF', 'abcdef']), 2, 8)}",
            lambda: f"{some(ALPHABET[26:52], 2, 4)}-{some(digits, 3, 6)}", lambda: f"{some(ALPHABET[26:52], 2, 4)}-{r.randint(1990, 2035)}-{some(digits, 3, 6)}", lambda: f"{some(ALPHABET[26:52], 1, 1)}{r.randrange(100)}",
            lambda: f"{some(ALPHABET[:52], 1, 1)}{r.randrange(3)}", lambda: f"v{r.randrange(20)}.{r.randrange(40)}.{r.randrange(40)}", lambda: some(ALPHABET, 5, 12), lambda: f"{who()}_{who()}", lambda: f"{who()}{r.randrange(1000)}",
            lambda: f"{r.randint(1, 1999)}x{r.randint(1, 1999)}", lambda: f"{some(digits, 2, 3)}.{some(digits, 1, 3)}.{some(digits, 1, 3)}.{some(digits, 1, 3)}"])()
        n = r.randrange(10 ** r.randint(1, 7))
        exact = lambda: r.choice([  # noqa: E731
            lambda: f"{r.choice(['$', '€', '£', '¥', ''])}{n:,}.{r.randrange(100):02}", lambda: f"{n:,}", lambda: f"{r.random() * 100:.{r.randint(1, 4)}f}", lambda: str(n),
            lambda: f"{r.randint(1, 31):02}/{r.randint(1, 12):02}/{r.randint(1990, 2035)}", lambda: f"{r.randint(1, 31)}.{r.randint(1, 12)}.{r.randint(1990, 2035)}"])()
        address = lambda: r.choice([  # noqa: E731
            lambda: f"{user()}@{site()}", lambda: f"{user()}@{site()}", lambda: f"http{r.choice(['', 's', 's'])}://{r.choice(['', '', 'www.'])}{site()}{r.choice(['', path(), path() + path()])}",
            lambda: f"www.{site()}{r.choice(['', path()])}", lambda: f"{site()}{path()}{r.choice(['', path()])}", site])()
        return r.choice([code, address, exact, self.foreign, self.foreign, lambda: alike(r)])()

    def page_mark(self):
        """What encyclopedias, articles and code add to words."""
        r, w, year = self.rng, self.word, lambda: self.rng.randint(1500, 2035)
        dash = r.choice("––—-")
        return r.choice([
            lambda: f"{w()} {dash} {w()}", lambda: f"{w()} {dash} {w()}", lambda: f"{year()}{dash}{year()}", lambda: f"({year()}{dash}{year()})",
            lambda: f"{r.randint(1, 99)}{dash}{r.randint(1, 99)}", lambda: r.choice(ROMAN), lambda: f"{w().capitalize()} {r.choice(ROMAN)}",
            lambda: f"[{r.randint(1, 99)}]", lambda: f"{w()}.[{r.randint(1, 99)}][{r.randint(1, 99)}]", lambda: f"[{w()}]", lambda: f"{r.randint(1, 99)}+",
            lambda: "#" + "".join(r.choice("0123456789abcdef") for _ in range(6)), lambda: f"({w()}) {w()}", lambda: f"({w()}, {w()})",
            lambda: f"({r.choice('abcdefr')}. {year()})", lambda: f"I {w()}", lambda: f"... {w()}", lambda: f"({r.choice('abcdefr')}. {year()}) {w()}", lambda: f"{w()}{r.choice(['...', '…', '....'])} {w()}",
        ])()

    def word(self):
        r = self.rng
        if r.random() < self.marks:
            return self.marked()
        if r.random() < self.codes:
            return self.coded()
        if r.random() < 0.15:
            return self.name()
        if r.random() < 0.05:
            return self.foreign()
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

    def badge(self):
        """The few characters on a coloured pill: a count, or one short word."""
        r = self.rng
        n = r.choice([r.randint(1, 9), r.randint(1, 9), r.randint(10, 99), r.randint(100, 999)])
        return r.choice([str(n), str(n), f"{n}+", f"+{n}", f"{n}%", r.choice(self.common).capitalize(), r.choice(self.common).upper()])

    def odd(self):
        r, w = self.rng, self.word
        if r.random() < 0.5:
            return self.quoted() if r.random() < 0.5 else self.page_mark()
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
        parts = [self.number() if r.random() < 0.10 else self.odd() if r.random() < 0.15 else self.word()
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
                parts.insert(i, r.choice(["·", "•", "|", "–", "—", "-", "&", "/", "→", "›", ">", ">", "+", "=", "...", ". . ."]))
        if self.emoji and r.random() < self.share:
            some = "".join(r.choice(self.emoji) for _ in range(r.choice([1, 1, 1, 2, 3])))
            parts.insert(r.choice([0, 0, len(parts), r.randrange(len(parts) + 1)]), some)
        text = " ".join(parts)
        if r.random() < 0.5:                                   # one page writes "don't", another "don’t"
            text = re.sub(r"(?<=\w)'(?=\w)", "’", text)
        return text + r.choice(["", "", "", "", ".", "!", "?", "...", ":", ";", ";", ",", " →", " ›"])
