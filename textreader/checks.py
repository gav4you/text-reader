"""Checks numbers against each other, without changing any of them.

A receipt's cash less its total is its change, and its lines add up to its total. Card numbers, book
numbers and IBANs hold digits worked out from the others. Where such a sum holds, its numbers
were almost surely read right. Where one would hold if a single digit were another one, that number is in doubt.
Where it fails in any other way nothing is said: discounts, notes and missing lines break a sum too.
A letter inside a price, as in "114.0C", puts it in doubt as well."""
import re
from dataclasses import dataclass, replace

AMOUNT = re.compile(r"(?:rp\.?|idr|usd|eur|gbp|[$€£@])?([-(]?)((?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d{1,2})?)(\)?-?)", re.I)
KIND = (("change", r"change|kembali(?:an)?|kmbali|due back"), ("cash", r"cash|tunai|bayar|paid|payment|tender(?:ed)?"),
        ("less", r"disc(?:ount)?|diskon|promo|voucher|potongan|hemat"), ("part", r"sub ?-?total|s\.?total|subttl"),
        ("more", r"tax|pajak|ppn|pb1?|vat|service|serv|svc|srv|charge|round(?:ing)?|pembulatan|tip"),
        ("total", r"(?:grand|net)? ?(?:total|ttl|jumlah|amount)(?: due)?"))
PRICE = re.compile(r"[$€£]?\d{1,3}(?:[.,]?\d{3})*[.,]\d\d")
ALIKE = str.maketrans("OoQDCIlSB", "000001158")      # letters that faint digits are read as
COUNT = re.compile(r"\b(?:items?|qty|pcs|quantity)\b|#", re.I)      # "TOTAL ITEMS 5" is not money
HARD = 1 / 3, 3             # from this share of unsure words, among at least so many, a picture is too poor to trust
ROUNDED = 100               # a gap of one unit is how the till rounds, and says nothing either way
CARD = re.compile(r"[3-6]\d{3}([ -]?)\d{4}\1\d{4}\1\d{4}")
BOOK = re.compile(r"97[89](?:[ -]?\d){10}")
IBAN = re.compile(r"[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?")
IBANS = dict(zip("AT BE BG CH CY CZ DE DK EE ES FI FR GB GI GR HR HU IE IL IT LI LT LU LV MC MT NL NO PL PT RO SA SE SI SK TR".split(),
                 (20, 16, 22, 21, 28, 24, 22, 18, 20, 24, 18, 27, 22, 23, 27, 21, 28, 22, 23, 27, 21, 20, 20, 21, 27, 31, 18, 15, 28, 25, 24, 24, 24, 19, 24, 26)))


@dataclass(frozen=True)
class Check:
    kind: str           # "change", "total", "lines", "letter", "card", "book" or "iban"
    words: tuple        # the places of its numbers in the list of words
    holds: bool
    doubtful: tuple = ()    # where it fails: the words of which ones, with one other digit, would mend it


def hard_to_read(words):
    """Whether so many words are unsure that a sharper picture should be asked for. Needs what `read(image, unsure=True)` gives."""
    return len(words) >= HARD[1] and sum(w.unsure for w in words) >= HARD[0] * len(words)


def best_of(readings):
    """Which of several photos of one page was read best: its place in the list. Needs what `read(photo, unsure=True)` gives.

    Joining the photos word by word was tried too, and won only 0.2 points more."""
    return max(range(len(readings)), key=lambda i: sum(len(w.text) for w in readings[i] if not w.unsure))


def value(text):
    """An amount in hundredths, None when a text is no amount: "Rp.25,400" and "1.250,00"."""
    m = AMOUNT.fullmatch(text)
    if not m or not any(c.isdigit() for c in text):
        return None
    whole, cents = m[2], 0
    end = re.search(r"[.,](\d{1,2})$", whole)
    if end:
        whole, cents = whole[:end.start()], int(end[1].ljust(2, "0"))
    amount = int(re.sub(r"\D", "", whole)) * 100 + cents
    return -amount if "-" in m[1] + m[3] or m[1] == "(" else amount


def rows(words):
    """The places of the words, line by line, from left to right."""
    out = []
    for i in sorted(range(len(words)), key=lambda i: words[i].box[1] + words[i].box[3]):
        x0, y0, x1, y1 = words[i].box
        if out:
            last = [words[j].box for j in out[-1]]
            middle = sum(b[1] + b[3] for b in last) / 2 / len(last)
            if abs((y0 + y1) / 2 - middle) < 0.4 * min(y1 - y0, sum(b[3] - b[1] for b in last) / len(last)):
                out[-1].append(i)
                continue
        out.append([i])
    return [sorted(r, key=lambda i: words[i].box[0]) for r in out]


def one_digit(have, want):
    """Whether two amounts differ in a single digit."""
    a, b = str(abs(have)), str(abs(want))
    return len(a) == len(b) and (have < 0) == (want < 0) and sum(x != y for x, y in zip(a, b)) == 1


def equation(kind, terms):
    """The check that `terms`, pairs of a signed amount and its place, come to nothing."""
    gap = sum(v for v, _, _ in terms)
    places = tuple(i for _, i, _ in terms)
    if abs(gap) <= ROUNDED:
        return Check(kind, places, gap == 0)
    return Check(kind, places, False, tuple(i for v, i, s in terms if one_digit(v * s, (v - gap) * s)))


def receipt(words):
    """The sums of a receipt that hold, or that fail by a single digit."""
    lines, known = [], [i for i, w in enumerate(words) if value(w.text) is not None]
    marked = [i for i in known if re.search(r"\d[.,]\d", words[i].text)]
    if 2 * len(marked) > sum(value(words[i].text) >= 100_00 for i in known):       # where prices are written as 25,000, a bare 3 is no price
        known = marked
    for row in rows(words):
        amounts = [(value(words[i].text), i) for i in row if i in known]
        label = " ".join(words[i].text for i in row if value(words[i].text) is None)
        if not amounts:
            lines.append(("", None, None))
            continue
        kind = next((k for k, pattern in KIND if re.search(r"(?<![a-z])(?:" + pattern + r")(?![a-z])", label.lower())), "line")
        if COUNT.search(label) and kind != "line":
            kind = ""
        lines.append((kind, *amounts[-1]))
    def find(k, a=0, b=None):
        return [n for n, (kind, v, _) in list(enumerate(lines))[a:b] if kind == k and v]
    def term(n, sign):
        return (sign * abs(lines[n][1]), lines[n][2], sign)
    out = []
    totals, cash, change = find("total"), find("cash"), find("change")
    if totals and len(cash) == 1 and len(change) == 1:
        paid = [equation("change", [term(cash[0], 1), term(t, -1), term(change[0], -1)]) for t in totals if t < cash[0] or t < change[0]]
        out += [c for c in paid if c.holds][:1] or paid[-1:]
    first = min(find("part") + totals, default=None)
    if len(find("part")) == 1 and totals and find("part")[0] < totals[-1]:
        p = find("part")[0]
        t = next(t for t in totals if t > p)
        between = [term(n, 1 if lines[n][0] == "more" else -1) for n in range(p + 1, t) if lines[n][0] in ("more", "less") and lines[n][1]]
        out.append(equation("total", [term(p, 1), *between, term(t, -1)]))
    if first is not None:
        goods = [n for n in range(first) if lines[n][0] in ("line", "less") and lines[n][1]]
        tries = [equation("lines", [*(term(n, 1 if lines[n][0] == "line" else -1) for n in goods[k:]), term(first, -1)]) for k in range(len(goods))]
        tries = [c for c in tries if len(c.words) > 2]
        alone = goods and lines[goods[-1]][1] == lines[first][1]               # one thing was bought, or its price is printed twice
        out += [c for c in tries if c.holds][:1] or [c for c in tries[:1] if c.doubtful and not alone]
    right = {i for c in out if c.holds for i in c.words}
    out = [c if c.holds else replace(c, doubtful=tuple(i for i in c.doubtful if i not in right)) for c in out]
    return [c for c in out if c.holds or c.doubtful]


def luhn(digits):
    """Whether the last digit of a card number fits the others."""
    return sum(sum(divmod(int(d) * (1 + i % 2), 10)) for i, d in enumerate(reversed(digits))) % 10 == 0


def article(digits):
    """Whether the last digit of a 13 digit article or book number fits the others."""
    return sum(int(d) * (1 + 2 * (i % 2)) for i, d in enumerate(digits)) % 10 == 0


def iban(text):
    """Whether the two digits after the country fit the rest of an account number."""
    return int("".join(str(int(c, 36)) for c in text[4:] + text[:4])) % 97 == 1


def numbers(words):
    """The numbers with check digits. They can't say which digit is wrong, so a whole number is in doubt."""
    out = []
    for row in rows(words):
        line, at = "", []
        for i in row:
            line += " " * bool(line) + words[i].text
            at += [i] * (len(line) - len(at))
        for kind, pattern, fits in (("card", CARD, luhn), ("book", BOOK, article), ("iban", IBAN, iban)):
            for m in pattern.finditer(line):
                end = m.end()
                if kind == "iban":                             # its country says where it ends: a word may follow it
                    ends = [i + 1 for i in range(m.start(), end) if line[i] != " "]
                    size = IBANS.get(m[0][:2], len(ends) + 1)
                    if len(ends) < size:
                        continue
                    end = ends[size - 1]
                if line[m.start() - 1:m.start()].isalnum() or line[end:end + 1].isalnum():
                    continue
                if kind == "card" and re.search(r"[A-Z]{2}\d\d $", line[:m.start()]):              # the middle of an account number
                    continue
                if kind == "book" and " " in m[0] and re.match(r" \d", line[end:]):       # two telephone numbers in a row
                    continue
                bare = re.sub(r"[ -]", "", line[m.start():end])
                places = tuple(dict.fromkeys(at[m.start():end]))
                holds = fits(bare)
                out.append(Check(kind, places, holds, () if holds else places))
    return out


def letters(words):
    """The prices with a letter in them, on a page that has at least three others with cents: elsewhere "36.5C" is no price."""
    if sum(bool(PRICE.fullmatch(w.text)) for w in words) < 3:
        return []
    return [Check("letter", (i,), False, (i,)) for i, w in enumerate(words)
            if not PRICE.fullmatch(w.text) and any(map(str.isdigit, w.text)) and PRICE.fullmatch(w.text.translate(ALIKE))]


def check(words):
    """Every check a page's words allow. The words themselves stay as they are."""
    return receipt(words) + letters(words) + numbers(words)
