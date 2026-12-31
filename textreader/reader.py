"""Finds the lines in a picture, reads them, and combines several readings.

Lines are found at two sizes. At the larger one, which leads, by PP-OCRv6's detector and
by a copy of it that we trained to see blurred lines, which adds what the first leaves out.
At the smaller one by the copy we trained to notice emojis too. A small, quick recogniser reads every line. A larger one
reads the lines it is unsure of again, and the emoji reader (emojireader/) has
a second look at every emoji. Where the readings of a word differ, all the
strips it was read from are asked again (evidence.py). Tesseract is an optional helper, off unless asked for: it
corrected nothing on the development pages and added wrong words.
"""
import re
import shutil
import unicodedata
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from emojireader import EmojiReader
from emojireader.reader import MODEL as EMOJI_MODEL
from emojireader.reader import rgb

from .emojis import place
from .evidence import INNER, Strip, disputed, weigh
from .finder import LARGE, find
from .icons import IconCheck
from .image import crop_quad, strip, turn
from .namer import Namer
from .recognizer import MODEL, Recognizer
from .spelling import MARKS, Speller
from .turn import turned_back, turns_needed

SECOND = MODEL.with_name("latin-large.onnx")
FINDER = MODEL.with_name("finder.onnx")
LEAD = MODEL.with_name("lead.onnx")
KEEN = MODEL.with_name("finder-medium.onnx")
FINDERS = {1: FINDER, 2: LEAD}
GROW = {LEAD: 1.5}          # how far a mark is grown into a box, 1.6 elsewhere. This finder's marks are a little thicker, and a box too high makes small letters
SHRUNK = (0.5, 0.25)      # in photographs both finders can lose text about 80 pixels tall, all of it, so it is looked for smaller too
SHORT = 736               # the finders enlarge a picture whose shorter side has fewer pixels
SMALLER = 0.7             # a copy that ends up larger than this share of the picture shows them nothing new
THIN = 2                  # the larger finder leaves out a thin strip that would grow to this many times LARGE
MANY = 100_000            # areas that may become lines. RapidOCR stops after 1,000, and grain or a large table has more
CLEAR = 32                # lines at least this tall gain nothing from doubling a large picture, which takes most of the time
TALL = 20                 # the least height of a line in a shrunken picture. Smaller lines are the other readings' to read
SPREAD = 1.7                # letters further from each other than this, in line heights, are no word but a table or a keyboard
CERTAIN = 0.98              # an accent this sure is really there
LOANED = set("éèêïñçüö")     # but these are common in English text too: "café"
OVER = str.maketrans("69", "96")      # a number of 0, 1, 6, 8 and 9 turned over is another one, but the comma of "8,000" ends up high
NEARLY = 0.6                # and if the worse way has this share of the better one's sure letters, it might be the right one
UPRIGHT = 1.5               # a line this many times taller than wide is also read as one that runs up or down
DIGITS = set("0123456789")
UNSURE = 0.95               # a line with a letter below this is read again. Set on the development pages
GAP = 7                     # columns without ink, in a strip 48 high, that part a word from a number, if its letters stand closer
APART = 20                  # and that part any two letters or digits: "B A C C" in a form, "1 2 3" over a score table
STACK = 3                   # so many lone digits above each other are a column, not a line that runs up
CUT_OFF = 0.4               # how sure to be of a letter that the end of its strip cuts
COLUMN = 48                 # a gap as wide as the line is high parts columns, whatever stands beside it
STROKES = frozenset("Il|i!") # alone beside a word, these may be a scrap of a letter or a rule
ONES = str.maketrans("Il|", "111")
CLOSE = 3                   # a space in a number or an address is a mistake if it is at most this much wider than between letters
DOUBTFUL = 0.9              # and if the recogniser is less sure of it than this: "Dec 26 2026" can be set just as tight
RAISED = 8                  # rows of that strip by which a footnote's number stands higher than the word it follows
FAINT = 60                  # with less contrast than this, ink and paper are hard to tell apart
LISTED = 0.5                # where two readings differ, one that is a listed word wins from here on
MONEY = re.compile(r"(?<!\S)([#$])\d{1,3}([.,])\d{3}(?:\2\d{3})*[.,]\d\d(?!\S)")
SECONDS = re.compile(r"\d°\d{1,2}['’′]\d{1,2}(?:\.\d+)?([°“”])(?=[NSEW ]|$)")          # the last mark of 59°54'48"N
CLOCK = re.compile(r"(?<!\S)(?:1[0-2]|[1-9])(\.)[0-5]\d(?= ?PM\b)")      # never "215 PM", which can be a room
WILL = re.compile(r"\b(?!l['’]11)(?:([Il])|(?i:you|s?he|it|we|they|that|there|who|what))['’]([1lI|]{2})(?![\w|])")      # "they'11", but "l'11 maggio"
HEX = re.compile(r"\bO(?=x(?:[0-9A-F]{2,}|(?=[a-f]*\d)[0-9a-f]{2,})\b)")          # "Ox1ABE", but "Oxbed"
GLUED = re.compile(r"(?<!\S)I([a-z]+)(?![\w'’])")          # "Ialready"
NAMES = frozenset("""iago iain ibid ibook ibooks icar icloud ifor igor ihome ihop ikea ilana imac iman imani imap imax imessage imovie
    ipad iphone iphoto iplayer ipod iran ireland isis islam islay itouch itunes ivan ivor iwatch iwork
    iles ilias ilie imus ione isha ishan isolde isom""".split())       # not "I ran"
CARON = re.compile(r"[ďťľ](?=['’]s\b)")                    # "Richarď's": the apostrophe is read twice
CUT = re.compile(r"(?:(?<=\d)(?= \d)|(?<=[\w:/])(?= /)|(?<=\w)(?= @\w+\.)|(?<=[/@])(?= \w))( )")          # "SKU-67 152", "http: //", "kim @mit.io"
NOTE = re.compile(r"[^\W\d_]{3,}[^\w\s]{0,2}(\d{1,3})(?!\S)")          # "Europa,19", but not "km2"
LINK = re.compile(r"https?:( ?)/( ?)(?=/)|(?:@|(?<=:/)/|(?<=: /)/|www\.)[\w.-]*\w\.( )(?:com|org|net|edu|gov)\b")      # a tight space here is wrong however sure, but "ask @mit.io", "cat /etc"
WHOLE = re.compile(r"(?<!\S)(?:\d+x\d+|\S+@\w+\.\S+)(?!\S)")            # "819x301", "kim88@mit.io": never two table cells
PLAIN = re.compile(r"\w'|(?<!\S)'\w|\d-\d")         # the first recogniser takes typeset marks for plain ones: "it’s", "1990–2022"
INSIDE = re.compile(r"[^\W\d_]['’](?=[^\W\d_])")
QUOTED = re.compile(r"(?<![^\W\d_])'|'(?![^\W\d_])")       # as in f'hello', where the first one isn't an apostrophe
RANGE = re.compile(r"(?<![\w-])[(\[]?(?!(?:\d{3}|\d{5})-\d{4}\b)\d+(-)\d+(?![\w-])")       # but not 2026-12-25, nor 555-1234
ADDRESS = re.compile(r"(?<!\S)([\w.+-]+)\.(?:com|org|net|edu|gov)\b(?!/)")
BAR = re.compile(r"(?<!\S)\|(?= ?[a-z])")
AI = re.compile(r"(?<![A-Za-z])A(l)(?![A-Za-z\d]|\.| [A-Z]|-[A-Z]| \d{4}-[A-Z])")          # "AI tools", but "Al Green", "et Al.", "Al2O3", "Al 6061-T6"
CODE = re.compile(r" (?:\d|[A-Z][a-z](?!\w))")
CENTS = re.compile(r"\d[.,]\d\d$")
AMOUNT = re.compile(r"[$€£]?\d{1,3}(?:([.,])\d{3})+(?:(?!\1)[.,]\d\d)?")      # a number that the leading finder may cut at a comma
NAME = re.compile(r"[- ](?!(?:Kit|Toolkit|Design\w*|Components?|Elements?|Controls?|Library|Libraries|Framework|Tests?|Testing|Automation|Engineer\w*|Develop\w*|Layers?|States?|Threads?|Build\w*|Patterns?|"
                  r"Guidelines?|Settings?|Team|Bugs?|Changes?|Updates?|Improvements?|Refresh|Themes?|Mode|Editor|Text|Strings?|Tools?|[A-Z]{2,})\b)[A-Z]")      # "Zia Ul Haq", "Eid-Ul-Fitr", but "Ul Kit"
LONG_ENOUGH = 5             # short names look like listed words too often: "Hms" and "Hes"
RUNNER_UP = {"@": 0.01, "I": 0.005, "AI": 0.0005, "–": 0.08}      # letters that really are an a or a bar stay well below these; two in three of the l in "Al" do
MISTAKEN = str.maketrans("@I", "a|")       # an @ is read as a, and I as a bar, but hardly ever the other way round
VOTE = 0.5, 2               # the share of its rival from which a page's apostrophes are typeset, and what few of them must add
DOUBT = 0.95, 0.98           # words and numbers below these are unsure
LEVEL = str.maketrans("“”‘’–—−", "\"\"''---")
ALIKE = str.maketrans("“”‘’–−—", "\"\"\'\'---")     # the larger recogniser is much better at telling these apart


@dataclass(frozen=True)
class Word:
    text: str
    box: tuple          # x0, y0, x1, y1 in the picture's pixels
    confidence: float   # 0 to 1
    source: str = ""

    @property
    def unsure(self):
        """Whether a person should look at it. Numbers must be surer, since no sentence shows that one is wrong."""
        return self.confidence < (DOUBT[1] if any(c.isdigit() for c in self.text) else DOUBT[0])


@dataclass(frozen=True)
class Rules:
    """When a helper reading may change the leading one. Set on the development pages."""
    unsure: float = 0.90      # the leader's word may be replaced below this
    sure: float = 0.95        # the helper must reach this to replace a word
    fill: float = 0.90        # and this to add a word where the leader has none
    emoji: float = 0.50       # the same for an emoji, which the line finder often misses at one size
    listed: float = 0.60      # the same for a word that is in the word list
    digit: float = 0.97       # and for a lone digit, as in "(7)", or two letters of the third reading
    behind: float = 0.30      # a listed word replaces one that isn't when it is at most this much less sure
    keep: float = 0.50        # words below this are dropped
    glimpse: float = 0.10     # but those from here on are given to who asks for unsure words too


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area


def _inside(a, b):
    """The share of `a` that lies in `b`."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def _centre_in(a, b):
    x, y = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def touches(a, b):
    return _centre_in(a, b) or _centre_in(b, a) or iou(a, b) > 0.2


def doubles(a, b):
    """Whether two boxes hold the same word. Two readings of a lone digit can stand side by side without touching."""
    high = min(a[3] - a[1], b[3] - b[1])
    lone = max(a[2] - a[0], b[2] - b[0]) < high
    return touches(a, b) or lone and abs(a[0] + a[2] - b[0] - b[2]) < high and abs(a[1] + a[3] - b[1] - b[3]) < high


def again(a, word):
    """Whether `a` is the last or first digit of `word`, whose box stops a little short of it: "l=5" and then "5".
    On drawn lines such digits overlap the word, and after a space a digit starts at least a quarter of the height away."""
    if len(a.text) != 1 or not a.text.isdigit() or abs(a.box[1] + a.box[3] - word.box[1] - word.box[3]) > a.box[3] - a.box[1]:
        return False
    high = min(a.box[3] - a.box[1], word.box[3] - word.box[1])
    return (word.text.endswith(a.text) and -0.5 * high < a.box[0] - word.box[2] < 0.08 * high
            or word.text.startswith(a.text) and -0.5 * high < word.box[0] - a.box[2] < 0.08 * high)


def _has_emoji(text):
    return any(ord(c) > 0x2300 for c in text)


def _is_emoji(char):
    return _has_emoji(char) and char not in "⌘▲▼▶★☆✓✕"


def _within(a, b):
    """The share of a's width that lies in b, 0 when they aren't on one line."""
    if min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * min(a[3] - a[1], b[3] - b[1]):
        return 0.0
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(1e-6, a[2] - a[0])


def _plain(text):
    """Whether a word is one the word list can judge: "Errand" or "ERRAND", not "PayBridge"."""
    word = text.strip(MARKS)
    return word in (word.lower(), word.capitalize(), word.upper())


def regroup(lead, helper, rules, listed):
    """Mends the leader's words that are cut or run together, where the helper has them as listed words: "Willpo er", "dittosseppy".
    So too amounts that lost a part, which would be read as another amount."""
    lead = list(lead)
    good = [h for h in helper if h.confidence >= rules.keep and listed(h.text)]
    for h in good:
        cut = [w for w in lead if _within(w.box, h.box) > 0.7]
        if len(cut) > 1 and any(listed(w.text) is False for w in cut):
            span = (min(w.box[0] for w in cut), h.box[1], max(w.box[2] for w in cut), h.box[3])
            if _within(h.box, span) > 0.8:
                lead[lead.index(cut[0])] = h
                lead = [w for w in lead if w not in cut]
    for h in helper:
        if h.confidence >= rules.sure and AMOUNT.fullmatch(h.text):                 # "35" and "5,000", or only ",000", for "35,000"
            cut = sorted((w for w in lead if _within(w.box, h.box) > 0.7), key=lambda w: w.box[0])
            whole = [w for w in cut if AMOUNT.fullmatch(w.text)]
            clear = all(b.box[0] >= a.box[2] for a, b in zip(cut, cut[1:]))               # the 5 of "35" and "5,000" is one digit, read twice
            joined = "".join(w.text for w in cut)
            comma = (joined != h.text or any(w.text[0] in ".," for w in cut[1:])) and all(
                b.box[0] - a.box[2] <= 0.3 * (h.box[3] - h.box[1]) for a, b in zip(cut, cut[1:]))        # "1,250" and "000" lack only that
            if len(cut) > 1 and comma and re.sub("[.,]", "", joined) == re.sub("[.,]", "", h.text):
                clear = whole = False
            apart = ((whole and joined == h.text or clear and any(AMOUNT.fullmatch(w.text) or CENTS.search(w.text) for w in cut))
                     and sum(any(map(str.isdigit, w.text)) for w in cut) > 1)
            if apart or len(cut) == 1 and whole and whole[0].confidence >= rules.unsure:          # "8" and "15,884.60" in two columns
                continue
            if cut and all(w.text != h.text and w.text in h.text for w in cut):
                lead[lead.index(cut[0])] = h
                lead = [w for w in lead if w not in cut]
    for w in [w for w in lead if listed(w.text) is False and _plain(w.text)]:
        parts = [h for h in helper if _within(h.box, w.box) > 0.7]
        if len(parts) > 1 and all(h in good for h in parts):
            i = lead.index(w)
            lead[i:i + 1] = parts
    return lead


def cut(word, helper, h):
    """The parts of a word that the helper has cut, "-1" and "1.8%" for "-11.8%", of which h is one. They stand close together on
    the word's line, and the others have what it has at about that place, or a digit where h is short of one, so that a speck or a
    scrap isn't taken for a part."""
    x0, y0, x1, y1 = word.box
    parts = sorted((p for p in helper if x0 < (p.box[0] + p.box[2]) / 2 < x1 and y0 < (p.box[1] + p.box[3]) / 2 < y1), key=lambda p: p.box[0])
    if any(b.box[0] - a.box[2] > 0.5 * (y1 - y0) for a, b in zip(parts, parts[1:])):
        return []
    text = word.text.translate(ONES)

    def there(p):
        at = (p.box[0] - x0) / (x1 - x0) * len(text)
        return p.text not in STROKES and any(m.start() - 1.5 <= at <= m.start() + 1.5 for m in re.finditer(f"(?={re.escape(p.text.translate(ONES))})", text))

    def lost(p):                  # misread, but still "12" is too short for "125" when a "6" stands beside it
        return any(map(str.isdigit, p.text)) and len(h.text) + len(p.text) <= len(word.text)

    return [p for p in parts if p is h or there(p) or lost(p)]


def prefer(word, helper, rules, listed):
    """The leader's word, or the helper's word in the same place where that is the better one."""
    same = [h for h in helper if not _has_emoji(h.text) and iou(h.box, word.box) > 0.5]
    if not same:
        return word
    h = max(same, key=lambda h: iou(h.box, word.box))
    parts = cut(word, helper, h)
    if any(p is not h and not h.box[0] < (p.box[0] + p.box[2]) / 2 < h.box[2] and not fills(p, rules, listed) for p in parts):
        # The part beside this one is too unsure to be added, and "1.8%" alone would be another number than "-11.8%".
        # Parts that spell the word speak for it, but not enough to shut out the next reading: "815,884.60" may be two columns.
        same = "".join(p.text for p in parts) == word.text
        return replace(word, confidence=max(word.confidence, min(rules.unsure - 0.01, *(p.confidence for p in parts)))) if same else word
    if h.source.startswith("third") and h.text.translate(LEVEL) == word.text.translate(LEVEL):
        return word                                            # it knows typeset marks less well: "city's" for "city’s"
    if len(h.text) > len(word.text) and INNER.sub("", h.text) == word.text:
        return h if h.confidence >= rules.keep else word       # a blur hides a hyphen or dot, it doesn't add one
    known = listed(word.text), listed(h.text)
    if known == (False, True) and _plain(word.text) and len(h.text) >= LONG_ENOUGH and h.confidence > word.confidence - rules.behind:
        # Letters get lost more often than added, so a shorter word needs more doubt about the longer one.
        if len(h.text) >= len(word.text) or word.confidence < rules.unsure:
            return h
    if word.confidence < rules.unsure and h.confidence >= rules.sure and (known != (True, False) or h.confidence >= 0.99):
        return h
    return word


def fills(word, rules, listed):
    """Whether the helper's word may be added where the leader has none."""
    if _has_emoji(word.text):
        return word.confidence >= rules.emoji
    size = sum(c.isalnum() for c in word.text)
    third = word.source.startswith("third")                       # which takes icons for two letters now and then
    if size >= 2 and word.confidence >= (rules.digit if third and size == 2 else rules.fill):
        return True
    return word.confidence >= (rules.listed if listed(word.text) else rules.digit if any(c.isdigit() for c in word.text) else 2)


def whole_emojis(lead, helper, rules):
    """Emojis side by side that the leader's line cut short, "🐝" for "🐝🐺", as the helper has them."""
    out = []
    for w in lead:
        if all(map(_is_emoji, w.text)):
            longer = [h for h in helper if len(h.text) > len(w.text) and all(map(_is_emoji, h.text))
                      and h.confidence >= rules.emoji and _inside(w.box, h.box) > 0.5
                      and (w.text in h.text or h.confidence > w.confidence)]
            w = max(longer, key=lambda h: h.confidence, default=w)
        if not (w in out and _has_emoji(w.text)):         # two halves may both have become the same whole
            out.append(w)
    return out


def piece(word, old, new):
    """Whether `new`, which replaces `old`, already has this word: the "www" before "nrk.no" when "www.nrk.no" replaces that.
    A quantity "2" before "2,50O" stays when "2,500" comes, because "2" and "2,50O" don't spell it."""
    if not word.text or _within(word.box, new.box) <= 0.7 or not (new.text.startswith(word.text) or new.text.endswith(word.text)):
        return False
    pair = sorted((word, old), key=lambda w: w.box[0])
    return _within(word.box, old.box) > 0.7 or re.sub(r"\W", "", pair[0].text + pair[1].text) == re.sub(r"\W", "", new.text)


def merge(lead, helper, rules, listed=lambda text: None):
    """The leading words, with unsure ones replaced and empty places filled by the helper.

    `listed` tells whether a text is in the word list, None when the list has no say."""
    out, taken = [], []
    for w in regroup(lead, helper, rules, listed):
        if _has_emoji(w.text):
            same = [h for h in helper if _has_emoji(h.text) and iou(h.box, w.box) > 0.5]
            out.append(max([w, *same], key=lambda h: h.confidence))
        else:
            out.append(prefer(w, helper, rules, listed))
            if out[-1] is not w and out[-1].confidence >= rules.keep:
                taken.append((w, out[-1]))
    out = [w for w in out if not any(w is not h and piece(w, old, h) for old, h in taken)]
    out = whole_emojis(out, helper, rules)
    out = [w for w in out if w.confidence >= rules.keep]      # so that they don't hide a sure word of the helper
    for h in helper:
        if fills(h, rules, listed) and not any(doubles(h.box, w.box) for w in out):
            k = next((k for k, w in enumerate(out) if again(h, w)), None)
            if k is None:
                out.append(h)
            else:                                             # the word is as wide as both, or weigh() would read it without its last digit
                x0, y0, x1, y1 = out[k].box
                out[k] = replace(out[k], box=(min(x0, h.box[0]), y0, max(x1, h.box[2]), y1))
    return out


def gather(words, listed):
    """Letters set far apart, as in "M E N U" on a sign or a heading, joined to words where the gaps between them are even.
    Only to listed words, and never digits: sizes, scores and the months of a chart are set just the same."""
    def loose(w):
        return w.text in "⭕|" or len(w.text) <= 2 and w.text.isalnum() and w.text == w.text.upper()

    def beside(a, b):
        high = min(a.box[3] - a.box[1], b.box[3] - b.box[1])
        return (abs(a.box[1] + a.box[3] - b.box[1] - b.box[3]) < 0.5 * high
                and max(a.box[3] - a.box[1], b.box[3] - b.box[1]) < 1.5 * high and -0.2 * high < b.box[0] - a.box[2] < 2.5 * high)

    left, runs = sorted(filter(loose, words), key=lambda w: w.box[0]), []
    for w in left:
        run = next((r for r in runs if beside(r[-1], w)), None)
        runs.append([w]) if run is None else run.append(w)
    whole = {}                                                # the first letter of each new word, and the word
    gone = set()
    for run in runs:
        if len(run) < 4 or sum(len(w.text) for w in run) > 1.5 * len(run) or not any(w.text.isalpha() for w in run):
            continue
        high = float(np.median([w.box[3] - w.box[1] for w in run]))
        half = [(w.box[2] - w.box[0]) / len(w.text) / 2 for w in run]
        steps = [(b.box[0] + q - a.box[2] + p) / high for (a, p), (b, q) in pairwise(zip(run, half))]      # from middle to middle, as
        usual = float(np.median(steps))                                            # a letter's box can be a thin line
        if usual > SPREAD:
            continue
        parts = [[run[0]]]
        for w, step in zip(run[1:], steps):
            parts.append([w]) if step > 1.35 * usual else parts[-1].append(w)
        for part in parts:
            text = "".join(w.text for w in part).replace("⭕", "O").replace("|", "I")
            if len(part) < 3 or not text.isalpha() or not listed(text):
                continue
            box = np.array([w.box for w in part])
            whole[id(part[0])] = Word(text, (*map(float, box[:, :2].min(0)), *map(float, box[:, 2:].max(0))),
                                      min(w.confidence for w in part), part[0].source)
            gone.update(id(w) for w in part[1:])
    return [whole.get(id(w), w) for w in words if id(w) not in gone]


def plainer(words, listed):
    """Unsure accents taken off again on a page without sure ones: poor print makes "TEBRÁU" of "TEBRAU"."""
    def bare(text):
        return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))

    odd = [w for w in words if bare(w.text) != unicodedata.normalize("NFD", w.text)]
    if sum(w.confidence >= CERTAIN for w in odd) > len(words) / 100:
        return words
    swap = {id(w): replace(w, text=bare(w.text)) for w in odd if w.confidence < CERTAIN
            and (w.confidence < 0.85 and len(words) >= 20
                 or listed(bare(w.text)) and not listed(w.text) and not LOANED & set(w.text.lower()))}
    return [swap.get(id(w), w) for w in words]


def tidy(chars):
    """Settles look-alikes by the characters around them: l and I in "VIl", − and – in "1954−1978", an unsure # and $ in "#1,234.50", an unsure full stop in "9.42 PM"."""
    chars = [c for c, after in zip(chars, [*chars[1:], (" ",)]) if (c[0], after[0]) != (".", "…")]     # the "…" already holds that dot
    out = list(chars)
    ends = [-1, *(i for i, c in enumerate(chars) if not (c[0].isascii() and c[0].isalpha())), len(chars)]
    for a, b in zip(ends, ends[1:]):
        word = "".join(c[0] for c in chars[a + 1:b])
        rest = word.replace("l", "")
        after = "".join(c[0] for c in chars[b:b + 2])
        litres = "".join(c[0] for c in chars[max(0, a - 1):a + 1])[:1].isdigit()               # "0.5 l"
        if word == "l" and (a < 0 or chars[a][0] == " ") and after[:1] in (" ", "") and not litres:          # "l already"
            out[a + 1] = ("I", *out[a + 1][1:])
        formula = "Al" in word or "Cl" in word                                # as in HCl and AlN
        before = "".join(c[0] for c in chars[:a + 1]).split(" ")
        second = word == "Il" and len(before) > 1 and before[-1] == "" and before[-2][:1].isupper()     # "War Il", not "Il Trovatore"
        named = word == "Ul" and NAME.match("".join(c[0][0] for c in chars[b:b + 12]))                # "Zia Ul Haq"
        named = named or word == "Bl" and CODE.match("".join(c[0][0] for c in chars[b:b + 4]))              # "Bl 12", "Rd Bl Gn"
        short = word in ("Vl", "Xl") or word in ("Bl", "Ul") and after[:1] != "." and not named      # "Power Bl", but "Ul. Mokotowska"
        plural = rest[-1:] == "s" and len(rest) > 2 and rest[:-1].isupper()                     # "APls"
        code = any(c[0].isdigit() for c in (*chars[max(a, 0):a + 1], *chars[b:b + 1]))          # "QWl7": anything can stand there
        if "l" in word and not code and (rest.isupper() and (len(rest) > 1 or short or second) or plural) and not formula:
            out[a + 1:b] = [("I", *c[1:]) if c[0] == "l" else c for c in chars[a + 1:b]]
    for i in range(2, len(out) - 2):
        if out[i][0] == "−" and all(out[k][0].isdigit() for k in (i - 2, i - 1, i + 1, i + 2)):
            out[i] = ("–", *out[i][1:])
    for m in MONEY.finditer("".join(c[0][0] for c in out)):
        i, mark, cents = m.start(), m[2], m.end() - 3
        if out[i][0] == "#":
            if out[i][1] >= UNSURE:                                           # "#1,234.50" can be a heading's number
                continue
            out[i] = ("$", *out[i][1:])
        if out[cents][0] == mark:                                             # "$1.234.50" or "$1,234,50"
            for k in range(i, cents):
                out[k] = (",", *out[k][1:]) if out[k][0] == mark else out[k]
            out[cents] = (".", *out[cents][1:])
    for m in WILL.finditer("".join(c[0][0] for c in out)):
        loud = not m[1] and m[0][:2].isupper()
        for k in (m.start(2), m.start(2) + 1):
            out[k] = ("L" if loud else "l", *out[k][1:])
        if m[1]:                                                              # "l'1l"
            out[m.start()] = ("I", *out[m.start()][1:])
    for m in CARON.finditer("".join(c[0][0] for c in out)):
        out[m.start()] = ("dtl"["ďťľ".index(m[0])], *out[m.start()][1:])
    for m in HEX.finditer("".join(c[0][0] for c in out)):
        out[m.start()] = ("0", *out[m.start()][1:])
    for m in SECONDS.finditer("".join(c[0][0] for c in out)):
        out[m.start(1)] = ('"', *out[m.start(1)][1:])
    for m in CLOCK.finditer("".join(c[0][0] for c in out)):
        if out[m.start(1)][1] < UNSURE:
            out[m.start(1)] = (":", *out[m.start(1)][1:])
    return out


def right_way(pairs, boxes, sure):
    """For each line that runs up or down, read both ways: the way that is right, or None if nobody can tell. "600" is as sure
    as "009", so there the clear lines close by decide, if they agree. `boxes`: where the lines are."""
    def text(line):
        return "".join(w.text if isinstance(w, Word) else w[0] for w in getattr(line, "words", line))

    def near(a, b):
        return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3]) <= 3 * max(a[2] - a[0], a[3] - a[1])

    marks = [(sure(a), sure(b)) for a, b in pairs]
    clear = [None if min(m) >= NEARLY * max(m) or text(a).translate(OVER) == text(b)[::-1] else int(m[1] > m[0])
             for m, (a, b) in zip(marks, pairs)]
    out = []
    for way, (a, b), box in zip(clear, pairs, boxes):
        votes = {w for w, other in zip(clear, boxes) if w is not None and near(box, other)}
        out.append(way if way is not None else 0 if text(a) == text(b) else votes.pop() if len(votes) == 1 else None)
    return out


def split_words(chars):
    """Characters grouped at spaces: (text, confidence, x0, x1). Confidence is the weakest letter's.

    An emoji is a word of its own, also right beside a letter or digit."""
    words, run = [], []
    for c in [*chars, (" ", 1.0, 1.0, 1.0)]:
        pair = run and (run[-1][0], c[0])
        if run and (c[0].isspace() or any(_is_emoji(a) and b.isalnum() for a, b in (pair, pair[::-1]))):
            words.append(("".join(r[0] for r in run), min(r[1] for r in run), run[0][2], run[-1][3]))
            run = []
        if not c[0].isspace():
            run.append(c)
    return words


def curl(lines, charset):
    """Makes the apostrophes inside words of a page all typeset ("it’s") or all plain. The fewer they are, the surer they must be.

    A page uses one kind, and even the larger recogniser is too shy with the typeset one on its own."""
    typeset, inner = charset.index("’") + 1, []
    for line in lines:
        for word in re.finditer(r"\S+", "".join(c[0][0] for c in line)):
            if not QUOTED.search(word.group()):
                inner += [(line, word.start() + m.start() + 1) for m in INSIDE.finditer(word.group())]
    if len(inner) < 5:
        return
    chance = np.median([line[k][4][typeset] / line[k][1] for line, k in inner])
    mark = "’" if chance >= VOTE[0] + VOTE[1] / len(inner) else "'"
    for line, k in inner:
        line[k] = (mark, *line[k][1:])


def second_guess(chars, charset):
    """Takes a letter's runner-up where the words around it ask for it: "@" for the a in "teamasite.org",
    I for a lone "|" and for the l in "Al tools"."""
    text, out = "".join(c[0][0] for c in chars), list(chars)
    at, i = charset.index("@") + 1, charset.index("I") + 1
    for m in ADDRESS.finditer(text):
        k = max((k for k in range(m.start() + 1, m.end(1)) if text[k] == "a"), key=lambda k: chars[k][4][at], default=None)
        if k and chars[k][4][at] >= RUNNER_UP["@"]:
            out[k] = ("@", *chars[k][1:])
    for m in RANGE.finditer(text):
        k = m.start(1)
        if chars[k][4][charset.index("–") + 1] >= RUNNER_UP["–"] * chars[k][1]:
            out[k] = ("–", *chars[k][1:])
    for m in AI.finditer(text):
        k = m.start(1)
        if chars[k][4][i] >= RUNNER_UP["AI"]:
            out[k] = ("I", *chars[k][1:])
    bars = [m.start() for m in BAR.finditer(text)]
    if all(chars[k][4][i] >= RUNNER_UP["I"] for k in bars):              # in "news | sport |travel" none is an I
        for k in reversed(bars):
            glued = [] if text[k + 1] == " " else [(" ", 1.0, *chars[k][3:4] * 2, *chars[k][4:])]
            out[k:k + 1] = [("I", *chars[k][1:]), *glued]
    return out


def respace(chars, crop, listed=lambda text: None, spaces=()):
    """Mends spaces by the width without ink. One goes in between a letter and a digit that stand clearly apart, as in
    table cells that almost touch, or after the I of "Ialready",
    and between any two that stand as far apart as cells do, if another reading of the line has one of its `spaces` there. The
    gap alone doesn't tell, unless it is as wide as a table's columns are apart: a till's "91000" has as much room
    beside its thin 1 as many cells. One goes out of a number or an address that is no wider there than between its letters."""
    solid = [i for i, c in enumerate(chars) if not c[0].isspace()]
    pairs = [(i, j) for i, j in zip(solid, solid[1:]) if j - i < 3]
    asked = [(i, j) for i, j in pairs if j == i + 1 and chars[i][0].isalpha() and chars[j][0].isdigit()]
    text = "".join(c[0][0] for c in chars)
    whole = [m.span() for m in WHOLE.finditer(text)]
    asked = [(i, j) for i, j in asked if not any(a <= i < b for a, b in whole)]
    glued = [(m.start(), m.start() + 1) for m in GLUED.finditer(text) if m[0].lower() not in NAMES and listed(m[1]) and listed(m[0]) is False]
    link = {m.start(k) for m in LINK.finditer(text) for k in range(1, 4) if m[k]}
    doubt = [(k - 1, k + 1) for k in link | {m.start(1) for m in CUT.finditer(text) if chars[m.start(1)][1] < DOUBTFUL}]
    far = [(i, j) for i, j in pairs if j == i + 1 and chars[i][0].isalnum() and chars[j][0].isalnum()
           and any(chars[i][2] + chars[i][3] < 2 * x < chars[j][2] + chars[j][3] for x in spaces)]
    if not pairs:
        return chars
    line = strip(crop).astype(np.float32).mean(2)
    if np.ptp(line) < FAINT:
        return chars
    dark = np.ptp(line[8:40], 0)
    ink = dark > max(25, np.ptp(line) / 4)

    def blank(i, j, ink=ink):
        """The widest stretch without ink between two characters."""
        a, b = (int((chars[k][2] + chars[k][3]) / 2 * len(ink)) for k in (i, j))
        most = run = 0
        for inked in ink[a:b + 1]:
            run = 0 if inked else run + 1
            most = max(most, run)
        return most

    def clear(i, j):
        """The same, judged by how dark the two are: beside a black bullet, or where letters differ in weight, a blur seems blank."""
        a, b = (int((chars[k][2] + chars[k][3]) / 2 * len(ink)) for k in (i, j))
        weaker = min(dark[max(0, k - 12):k + 13].max(initial=0) for k in (a, b))
        return blank(i, j, dark > min(max(12, 0.3 * weaker), max(25, np.ptp(line) / 4)))

    listed_at = {k for m in re.finditer(r"[^\W\d_]+", text) if len(m[0]) > 2 and listed(m[0]) for k in range(*m.span())}
    far = [(i, j) for i, j in far if not {i, j} <= listed_at and clear(i, j) >= APART]
    others = [blank(i, j) for i, j in pairs if j == i + 1 and (i, j) not in asked + glued]
    # columns of a table: far wider than a letter, in a line whose other letters stand close
    far += [(i, j) for i, j in pairs if j == i + 1 and (i, j) not in far and len(others) > 3
            and blank(i, j) >= max(COLUMN, 4 * np.median(others)) and clear(i, j) >= COLUMN]
    if len(others) < 2:                                                     # nothing to tell how wide the letters are spaced
        asked = doubt = glued = []
    # a letter a column away from the rest and cut by the end of the strip is the edge of another word: no more than a guess
    cut = [k for (i, j), k, end in ((pairs[0], pairs[0][0], ink[:2]), (pairs[-1], pairs[-1][1], ink[-2:]))
           if (i, j) in far and blank(i, j) >= COLUMN and end.any()]
    chars = [(c[0], min(c[1], CUT_OFF), *c[2:]) if k in cut else c for k, c in enumerate(chars)]
    out = list(chars)
    for i, j in sorted({*asked, *doubt, *glued, *far}, reverse=True):
        if (i, j) in far:
            out.insert(j, (" ", 1.0, chars[i][3], chars[j][2]))
        elif (i, j) in doubt:
            if blank(i, j) <= max(others) + CLOSE and clear(i, j) < APART:
                del out[j - 1]
        elif blank(i, j) > max(others) + CLOSE if (i, j) in glued else clear(i, j) >= max(GAP, 2 * np.median(others)):
            out.insert(j, (" ", 1.0, chars[i][3], chars[j][2]))
    return out


def spaces_between(chars, strip, words):
    """Where in a strip two characters that stand side by side belong to different ones of the `words` that another reading
    found there. Never between two digits: that reading also cuts numbers that are set wide."""
    def owner(c):
        x0, y0, x1, y1 = strip.box((c[2] + c[3]) / 2, (c[2] + c[3]) / 2)
        x, y, reach = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 4             # the box of a lone letter can be a thin line
        return next((w for w in words if w.box[0] - reach <= x <= w.box[2] + reach and w.box[1] <= y <= w.box[3]), None)

    owners = [owner(c) for c in chars] if words else []
    return [(a[3] + b[2]) / 2 for a, b, v, w in zip(chars, chars[1:], owners, owners[1:])
            if v and w and v is not w and (a[0].isalpha() or b[0].isalpha())]


def part_notes(chars, crop):
    """Puts a space before a footnote's raised number, which the line finder may take along with the word: "Europa,19"."""
    text = "".join(c[0][0] for c in chars)
    notes = list(NOTE.finditer(text))
    if not notes:
        return chars
    line = strip(crop).astype(np.float32).mean(2)
    if np.ptp(line) < FAINT:
        return chars
    away = np.abs(line - np.median(line))
    ink = away > max(25, away.max() / 2.5)

    def foot(k):
        """The lowest row with ink of a character."""
        a, b = (int(chars[k][x] * ink.shape[1]) for x in (2, 3))
        return max(np.flatnonzero(ink[:, a:max(b, a + 4)].any(1)), default=None)

    out = list(chars)
    for m in reversed(notes):
        i = m.start(1)
        word, number = ([f for f in map(foot, some) if f is not None] for some in (
            [k for k in range(m.start(), i) if text[k].isalpha() and text[k] not in "gjpqyçQJ"], range(i, m.end())))
        if word and number and np.median(word) - max(number) >= RAISED:
            out.insert(i, (" ", 1.0, chars[i - 1][3], chars[i][2]))
    return out


def look_again(chars):
    """Whether the larger recogniser should read this line too."""
    text = "".join(c[0] for c in chars)
    return text != text.translate(ALIKE) or PLAIN.search(text) is not None or min((c[1] for c in chars if not c[0].isspace()), default=1) < UNSURE


def settle(first, second, listed=lambda text: None):
    """The words of one line from two readings of it, as `split_words` gives them.

    Words are compared where they overlap. The surer reading wins, but the second always settles kinds
    of quotes and dashes, emojis are left to the first, and a listed word is preferred to one that isn't.
    `listed` tells whether a text is in the word list, None when the list has no say."""
    every = sorted([(w[2], w[3], 0, w) for w in first] + [(w[2], w[3], 1, w) for w in second], key=lambda w: w[0])
    out, i = [], 0
    while i < len(every):
        end, j = every[i][1], i + 1
        while j < len(every) and every[j][0] < end - 0.3 * min(every[j][1] - every[j][0], end - every[j][0]):
            end = max(end, every[j][1])
            j += 1
        a, b = ([w[3] for w in every[i:j] if w[2] == k] for k in (0, 1))
        i = j
        if not a:
            continue                      # words only the second sees are more often wrong than right
        if not b or any(_has_emoji(w[0]) for w in a + b):
            out += a
        elif [w[0].translate(ALIKE) for w in a] == [w[0].translate(ALIKE) for w in b]:
            out += [((w if v[1] < 0.5 else v)[0], max(w[1], v[1]), *w[2:]) for w, v in zip(a, b)]
        elif [w[0].replace("0", "O") for w in a] == [w[0].replace("0", "O") for w in b]:
            out += a                      # the second takes the O of "H2O" for a zero
        elif [w[0] for w in a] == [w[0].replace("0", "o") for w in b] and not any(c.isdigit() for w in a for c in w[0]):
            out += a                      # and the o of "so"
        elif [w[0].translate(MISTAKEN) for w in a] == [w[0].translate(MISTAKEN) for w in b]:
            out += b if sum(w[0].count("@") + w[0].count("I") for w in b) > sum(w[0].count("@") + w[0].count("I") for w in a) else a
        else:
            sure = [min(w[1] for w in words) for words in (a, b)]
            says = [[listed(w[0]) for w in words] for words in (a, b)]
            if None not in says[0] + says[1] and all(says[0]) != all(says[1]) and sure[all(says[1])] > LISTED:
                out += b if all(says[1]) else a
            else:
                out += b if sure[1] > sure[0] else a
    return out


def together(clear, blurred, image):
    """The lines of two finders. PP-OCRv6's own parts table cells and lone letters better, ours still sees blurred lines.
    So its boxes stand unless they leave out ink of a line that ours found, and ours fill the rest."""
    def flat(quads):
        return [(*q.min(0), *q.max(0)) for q in quads]

    def bare(box, parts):
        """Whether what `parts` leave out of a level box is blank paper."""
        x0, y0, x1, y1 = (max(0, int(round(float(v)))) for v in box)
        grey = image[y0:y1, x0:x1].astype(np.float32).mean(2)
        if x1 - x0 < y1 - y0:
            grey, parts, x0 = grey.T, [(p[1], p[0], p[3], p[2]) for p in parts], y0
        rows = len(grey) // 5
        grey = grey[rows:len(grey) - rows]                                  # the lines above and below may reach in
        if not grey.size:
            return True
        edge, left = max(2, len(grey) // 4), np.ones(grey.shape[1], bool)
        for p in parts:
            left[max(0, int(p[0]) - x0 - edge):max(0, int(p[2]) - x0 + edge)] = False
        away = np.abs(grey - np.median(grey)).max(0)
        return (away[left] > max(12, away.max() / 4)).sum() <= edge

    def high(quad):
        return min(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[0] - quad[1]))

    ours = flat(blurred)                                   # in a blur, theirs can run several lines or the whole picture together

    def several(quad, box):
        """Whether it runs lines of ours together, which then hold all that it does. The raised 99 of a price is no such line."""
        low = [b for o, b in zip(blurred, ours) if _centre_in(b, box) and high(quad) > 2 * high(o)]
        return low and bare(box, low)

    clear = [q for q, box in zip(clear, flat(clear)) if not several(q, box)]
    theirs = flat(clear)
    out, gone = [], set()
    for quad, box in zip(blurred, ours):
        inside = [i for i, t in enumerate(theirs) if _centre_in(t, box)]
        if any(_centre_in(box, t) for t in theirs) or (inside and bare(box, [theirs[i] for i in inside])):
            continue
        out.append(quad)
        gone.update(inside)
    return [q for i, q in enumerate(clear) if i not in gone] + out


class Reading(list):
    """The words of one reading, with the strips they were read from and the emojis found in the whole picture."""
    def __init__(self, words=(), strips=(), emojis=(), turned=()):
        super().__init__(words)
        self.emojis = list(emojis)
        self.strips = list(strips)
        self.turned = list(turned)                      # where lines run up or down
        self.image, self.taken = None, []               # on the first reading of a page: the picture, and the words that `combine` took for icons


class TextReader:
    def __init__(self, model=MODEL, scales=(1, 2), tesseract=False, rules=Rules(), threads=0,
                 finders=FINDERS, namer=EMOJI_MODEL, language="en", second=SECOND, keen=KEEN, turn=True, icons=True):
        """`tesseract`: True, False, or None to use it when it is installed. `finders`: a line finder for each
        size, None for PP-OCRv6's own. `namer`: None to do without the emoji reader. `language`: the word list
        that settles unsure letters, None for no list. `second`: the larger recogniser, None to do without. `keen`: the
        larger line finder of an extra reading, which PP-OCRv6's own recogniser does; None to do without it.
        `turn`: whether to turn a picture that lies on its side or stands on its head before reading it.
        `icons`: whether a look at the picture decides if a lone letter or digit is an icon."""
        import rapidocr
        from rapidocr import RapidOCR
        self.recognize = Recognizer(model, threads)
        self.second = Recognizer(second, threads) if second else None
        if self.second and self.second.charset != self.recognize.charset:
            raise ValueError("the two recognisers must know the same characters")
        self.emojis = EmojiReader(namer, threads) if namer else None
        self.name = Namer(self.recognize.charset, self.emojis) if namer else None
        self.spell = Speller(self.recognize.charset, language) if language else None
        self.listed = self.spell.lists if self.spell else lambda text: None

        def finder(path, **how):
            return RapidOCR(params={"Global.log_level": "critical", "Global.max_side_len": 8192, "Global.use_cls": False,
                                    "Global.use_rec": False, "Det.max_candidates": MANY, "Det.model_path": str(path) if path else None,
                                    "EngineConfig.onnxruntime.intra_op_num_threads": threads or -1,
                                    **{f"Det.{k}": v for k, v in how.items()}})

        made = {f: finder(f, unclip_ratio=GROW.get(f, 1.6)) for f in {finders.get(s) for s in (*scales, *SHRUNK)}}
        self.finders = {s: made[finders.get(s)] for s in (*scales, *SHRUNK)}
        self.third = None
        if keen:
            self.finders["keen"] = finder(keen, thresh=0.2, box_thresh=0.45, unclip_ratio=1.4)      # the limits its makers set
            own = Path(rapidocr.__file__).with_name("models") / "PP-OCRv6_rec_small.onnx"
            self.third = Recognizer(own, threads, charset=self.recognize.charset)
        self.helper = finder(None) if finders.get(max(scales)) == LEAD else None
        self.scales = scales
        self.turn = turn
        self.icons = IconCheck(threads=threads) if icons else None
        self.rules = rules
        found = shutil.which("tesseract") is not None
        if tesseract and not found:
            raise RuntimeError("tesseract is not installed")
        self.tesseract = found if tesseract is None else tesseract

    def find_lines(self, image, scale=1):
        """Corner points of each line. `image` is RGB, already at that scale."""
        found = self.find_with(self.finders[scale], image, scale == "keen")
        return together(self.find_with(self.helper, image), found, image) if self.helper and scale == max(self.scales) else found

    @staticmethod
    def find_with(finder, image, keen=False):
        high, wide = image.shape[:2]
        pad = max(0, 2 * max(wide // 8, 30) - high) // 2 if wide > 8 * high or high <= 30 else 0       # RapidOCR sets such a strip in a margin
        high += 2 * pad
        size = high * wide * max(1, SHORT / min(high, wide)) ** 2
        if keen and size > THIN * LARGE and min(high, wide) < SHORT:
            return []                                          # a strip that would be enlarged beyond measure
        if size > (LARGE // 4 if keen else LARGE):       # it takes several times the memory
            framed = cv2.copyMakeBorder(image, pad, pad, 0, 0, cv2.BORDER_REPLICATE) if pad else image
            return [np.asarray(b, np.float32) - np.float32([0, pad]) for b in find(finder, framed[:, :, ::-1])]
        found = finder(image[:, :, ::-1], use_det=True, use_cls=False, use_rec=False)
        boxes = getattr(found, "boxes", None)
        return [] if boxes is None else [np.asarray(b, np.float32) for b in boxes]

    def correct(self, chars, grid, crop, spaces=()):
        chars = tidy(second_guess(chars, self.recognize.charset))
        listed = {"listed": self.spell.lists} if self.spell else {}
        chars = respace(self.spell(chars, grid) if self.spell else chars, crop, spaces=spaces, **listed)
        return part_notes(chars, crop)

    def read_once(self, image, scale=1, quads=None):
        """One reading of the whole picture at one size. `quads`: its lines, if they are known."""
        big = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale,
                                                  interpolation=cv2.INTER_CUBIC)
        crops = [crop_quad(big, quad) for quad in (self.find_lines(big, scale) if quads is None else quads)]
        crops = [c for c in crops if min(c[0].shape[:2]) >= 4]
        lines = self.recognize([crop for crop, _ in crops])
        again = [i for i, (chars, _) in enumerate(lines) if self.second and (not chars or look_again(chars))]
        seconds = dict(zip(again, self.second([crops[i][0] for i in again]) if again else []))
        curl([chars for chars, _ in seconds.values()], self.recognize.charset)
        out = Reading()
        for i, ((crop, back), (chars, grid)) in enumerate(zip(crops, lines)):
            chars = self.correct(chars, grid, crop)
            if self.name:
                chars = self.name(crop, chars)
            line = split_words(chars)
            out.strips.append(Strip.of(grid, line, back, crop.shape[:2], scale, False, crop))
            if i in seconds:
                spaces = [(c[2] + c[3]) / 2 for c in chars if c[0] == " "]            # the larger one leaves out spaces between lone digits
                other = split_words(self.correct(*seconds[i], crop, spaces))
                if not chars and not (len(other) == 1 and other[0][0] in DIGITS):       # the first often leaves out a lone digit
                    continue
                out.strips.append(Strip.of(seconds[i][1], other, back, crop.shape[:2], scale, True, crop))
                line = settle(line, other, self.listed) if chars else other
            out += [Word(text, out.strips[-1].box(x0, x1), conf, f"model@{scale}x") for text, conf, x0, x1 in line]
        return out

    def read_third(self, image):
        """A reading at the picture's own size by PP-OCRv6's larger finder and its own recogniser. They know more kinds of
        lettering than ours, such as logos and poor print, but no emojis. Lines that run up or down are read too."""
        crops = [crop_quad(image, quad) for quad in self.find_lines(image, "keen")]
        crops = [c for c in crops if min(c[0].shape[:2]) >= 4]
        tall = [i for i, (crop, _) in enumerate(crops) if crop.shape[0] >= UPRIGHT * crop.shape[1]]
        ways = [*crops, *(turn(*crops[i], way) for i in tall for way in (1, -1))]
        lines = []
        for (crop, back), (chars, grid) in zip(ways, self.third([crop for crop, _ in ways]) if ways else []):
            line = [w for w in split_words(self.correct(chars, grid, crop)) if not _has_emoji(w[0])]
            lines.append(Strip.of(grid, line, back, crop.shape[:2], 1, True, crop))
        turned = list(zip(lines[len(crops)::2], lines[len(crops) + 1::2]))
        right = dict(zip(tall, zip(turned, right_way(turned, [lines[i].box(0.0, 1.0) for i in tall], self.sure))))
        out = Reading()
        for i, found in enumerate(lines[:len(crops)]):
            if i in tall:
                ways, way = right[i]
                if max(map(self.sure, ways)) > max(2, self.sure(found)):                           # a lone 1 is tall as well
                    out.turned.append(found.box(0.0, 1.0))
                    if way is None:
                        continue
                    found = ways[way]
            out.strips.append(found)
            out += [Word(text, found.box(x0, x1), conf, "third@1x") for text, conf, x0, x1 in found.words]
        return out

    def sure(self, strip):
        """How many letters a line has in words that are surely read."""
        return sum(len(w[0]) for w in strip.words if w[1] >= self.rules.fill and sum(map(str.isalnum, w[0])) >= 2)

    def read_gaps(self, image, scale, known=(), quads=None, turned=()):
        """The words of lines that the `known` words don't cover, at the picture's own size or smaller: both finders can
        miss large letters. Lines that run up or down are read too. `quads`: the lines at that size, if they are known.
        `turned`: the places of such lines that another reading has seen whole. Pieces of them would be wrong numbers."""
        def place_of(quad):
            return (*quad.min(axis=0) / scale, *quad.max(axis=0) / scale)

        def missed(quad):
            box = place_of(quad)
            return not any(_inside(box, t) > 0.5 for t in turned) and sum(w.box[2] - w.box[0] for w in known if _centre_in(w.box, box)) < 0.6 * (box[2] - box[0])

        def lines(crops, recognize):
            for (crop, back), (chars, grid) in zip(crops, recognize([crop for crop, _ in crops]) if crops else []):
                line = [w for w in split_words(self.correct(chars, grid, crop)) if not _has_emoji(w[0])]
                strip = Strip.of(grid, line, back, crop.shape[:2], scale, False, crop)
                yield [Word(text, strip.box(x0, x1), conf, f"model@{scale}x") for text, conf, x0, x1 in line]

        def sure(line):
            return sum(len(w.text) for w in line if w.confidence >= self.rules.fill and sum(map(str.isalnum, w.text)) >= 2)

        small = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found = [(crop_quad(small, quad), place_of(quad)) for quad in (self.find_lines(small, scale) if quads is None else quads) if missed(quad)]
        found = [f for f in found if min(f[0][0].shape[:2]) >= TALL]
        crops, places = [c for c, _ in found], [p for _, p in found]
        out, gaps = list(lines(crops, self.recognize)), Reading()
        tall = [i for i, (crop, _) in enumerate(crops) if crop.shape[0] >= UPRIGHT * crop.shape[1]]
        both = list(lines([turn(*crops[i], way) for i in tall for way in (1, -1)], self.second or self.recognize))
        both = list(zip(both[::2], both[1::2]))
        for i, ways, way in zip(tall, both, right_way(both, [places[i] for i in tall], sure)):
            if max(map(sure, ways)) > max(2, sure(out[i])):    # a lone 1 is tall as well
                out[i] = [] if way is None else [w for w in ways[way] if w.confidence >= self.rules.fill]
                gaps.turned.append(places[i])
        gaps += [w for line in out for w in line]
        return gaps

    def read_tesseract(self, image, lang="eng"):
        import pytesseract
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        grey = cv2.resize(grey, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        d = pytesseract.image_to_data(grey, lang=lang, config="--psm 11",
                                      output_type=pytesseract.Output.DICT)
        words = []
        for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"],
                                          d["width"], d["height"]):
            if text.strip() and float(conf) >= 0:
                words.append(Word(text.strip(), (x / 2, y / 2, (x + w) / 2, (y + h) / 2),
                                  float(conf) / 100, "tesseract"))
        return words

    def readings(self, image):
        """Every reading, the leading one first. The largest size leads."""
        first, *others = sorted(self.scales, reverse=True)
        quads = self.find_lines(image, first) if first > 1 else []         # the leading finder, at normal size
        single = (first > 1 and image.shape[0] * image.shape[1] * first ** 2 > LARGE and quads
                  and min(np.linalg.norm(q[0] - q[3]) for q in quads) >= CLEAR)
        out = [self.read_once(image, 1, quads) if single else self.read_once(image, first)]
        out += [self.read_once(image, s) for s in others]
        out[0].image = image
        if self.emojis:
            out[0].emojis = self.emojis.read(image)
        if self.third:
            out.append(self.read_third(image))
        real = {max(s, SHORT / min(image.shape[:2])): s for s in sorted(SHRUNK)}     # what the finder makes of each smaller copy: often the same
        for s in (1, *sorted((s for size, s in real.items() if size < SMALLER), reverse=True)):
            out.append(self.read_gaps(image, s, out[0], quads if s == 1 else None, [t for r in out for t in r.turned]))
        if self.tesseract:
            out.append(self.read_tesseract(image))
        return out

    def turned(self, readings):
        """The places of lines that run up or down, and those that only look so: a column of lone digits set tight, of which
        each has been read by itself. "80808808" makes as much sense lying on its side."""
        places, stacks = [t for r in readings for t in getattr(r, "turned", ())], []
        for t in places:
            alone = [w for w in readings[0] if len(w.text) == 1 and w.text.isalnum() and w.confidence >= self.rules.fill and _inside(w.box, t) > 0.7]
            if len(alone) >= STACK and sum(w.box[3] - w.box[1] for w in alone) > 0.5 * (t[3] - t[1]):
                stacks.append(t)
        return [t for t in places if t not in stacks], stacks

    def combine(self, readings, rules=None):
        lead, *helpers = readings
        rules = rules or self.rules
        turned, stacks = self.turned(readings)                                     # read across, an 8 in such a line looks like "∞", a 1 like "T"
        helpers = [[w for w in h if not any(_inside(w.box, t) > 0.7 for t in stacks) or len(w.text) == 1] for h in helpers] if stacks else helpers
        lead = [w for w in lead if len(w.text) > 1 and any(map(str.isalnum, w.text)) or not any(_inside(w.box, t) > 0.7 for t in turned)]
        for helper in helpers:
            lead = merge(lead, helper, rules, self.listed)
        lead = [w for w in lead if w.confidence >= rules.keep]
        strips = [s for r in readings for s in getattr(r, "strips", ())]
        again = disputed(lead, strips, _has_emoji) if self.second else []
        others = [w for r in readings for w in r if w.source.startswith("third")]
        for s, (chars, grid) in zip(again, self.second([s.crop for s in again]) if again else []):
            spaces = spaces_between(chars, s, others)
            chars = self.correct(chars, grid, s.crop, spaces)
            seen = [(c[2] + c[3]) / 2 for c in chars if c[0] == " "]
            for x in spaces:                                   # the larger one leaves out spaces between lone letters, so its chances are no evidence
                if any(abs(x - v) < 0.5 / len(grid) for v in seen):
                    grid = np.array(grid)
                    grid[int(x * len(grid))] *= 0.1
                    grid[int(x * len(grid)), self.recognize.charset.index(" ") + 1] = 0.9
            strips.append(Strip.of(grid, split_words(chars), s.back, s.size, s.scale, True, s.crop))
        lead = weigh(lead, strips, self.recognize.charset, self.listed, _has_emoji)
        lead = place(plainer(gather(lead, self.listed), self.listed), [e for r in readings for e in getattr(r, "emojis", ())],
                     lambda *w: Word(*w, "emojis"), _is_emoji)
        image = readings[0].image if isinstance(readings[0], Reading) else None
        if self.icons and image is not None:
            along = {i for i, w in enumerate(lead) if any(_inside(w.box, t) > 0.7 for t in turned)}       # the check knows no line that runs up or down
            drop, doubt = self.icons(image, lead, readings, along)
            drop = drop if len(self.scales) > 1 else ()                    # at one size, that only one reading has a word says little
            readings[0].taken = [replace(w, confidence=min(w.confidence, self.rules.keep - 0.01)) for i, w in enumerate(lead) if i in drop]
            lead = [replace(w, confidence=min(w.confidence, DOUBT[0] - 0.01)) if i in doubt else w for i, w in enumerate(lead) if i not in drop]
        return [replace(w, confidence=round(w.confidence, 4)) for w in lead]

    def glimpsed(self, readings, words):
        """The words below the limit, and those that only another reading saw, where `words` has nothing."""
        turned, stacks = self.turned(readings)
        lead = readings[0] if isinstance(readings[0], Reading) else Reading()
        more = list(lead.taken)                                    # taken for icons
        more += [w for w in self.combine(readings, replace(self.rules, keep=self.rules.glimpse)) if w.confidence < self.rules.keep]
        more += lead.taken                                                                # and the fainter ones that the line above took out
        more += sorted((w for r in readings[1:] for w in r if w.confidence >= self.rules.glimpse
                        and not any(_inside(w.box, t) > 0.7 for t in turned + stacks)), key=lambda w: -w.confidence)
        out = []
        for w in more:
            if w.unsure and not _has_emoji(w.text) and not any(touches(w.box, v.box) for v in [*words, *out]):
                out.append(replace(w, confidence=round(w.confidence, 4)))
        return out

    def read(self, image, unsure=False):
        """The words in an RGB picture (a Pillow image or a uint8 array). Their boxes are places in the picture as it was given.

        `unsure` also gives the words that are otherwise dropped, because more of them are wrong than right."""
        image = rgb(image)
        turns = turns_needed(image, lambda picture: self.find_with(self.finders[max(self.scales)], picture), self.recognize) if self.turn else 0
        readings = self.readings(np.ascontiguousarray(np.rot90(image, turns)))
        words = self.combine(readings)
        if unsure:
            words += self.glimpsed(readings, words)
        return [replace(w, box=turned_back(w.box, turns, image.shape)) for w in words] if turns else words
