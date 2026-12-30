"""Finds which way up a picture is. Phone photos of a page are often a quarter turn off, and then nothing is read.

Lines are looked for in the picture as it is, and in a copy given a quarter turn, because the line
finder misses most lines that run upwards. The longest ones are then read both ways round. The way
in which most letters are read surely is up."""
import cv2
import numpy as np

from .image import crop_quad

SIDE = 1280                 # a picture is searched for lines at this size, which is enough to see how they run
LONG = 2.5                  # only boxes this much wider than high count: a line, not a lone "OK"
ASKED = 10                  # lines that are read both ways round
FINE = 0.93                 # a picture whose lines are read this surely, with
ENOUGH = 40                 # this many letters, is the right way up without a look at the other ways. A picture with fewer is never turned:
#                             it may be a chart with labels that run both up and down, which are read line by line
SHORT = 60                  # so many short pieces, such as the numbers of a table, are read before a picture is turned
FEW = 8                     # and this many letters in them, read as surely as FINE, keep it as it is, unless they read better on their heads
GUESS = 0.75                # text that is upside down is still read as something, with chances around this
BETTER = 1.5                # a turned picture must read this much better: leaving one as it is does less harm than turning one wrongly
LEAST = 2.0                 # and have at least this much to show for it


def runs(quad):
    """How many quarter turns to the left bring the upper edge of a box to run from left to right."""
    dx, dy = quad[1] - quad[0]
    return (0 if dx > 0 else 2) if abs(dx) >= abs(dy) else (1 if dy > 0 else 3)


def lines(image, find):
    """The longest lines of a picture, cut out, each with how many quarter turns it was given. And its shorter upright ones."""
    scale = min(1.0, SIDE / max(image.shape[:2]))
    if min(image.shape[:2]) * scale < 4:
        return [], []
    small = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found = [(crop_quad(image, np.asarray(q, np.float32) / scale)[0], runs(np.asarray(q))) for q in find(small)]
    long = [(c, k) for c, k in found if c.shape[1] >= LONG * c.shape[0] and c.shape[0] >= 4]
    short = [c for c, k in found if k == 0 and 4 <= c.shape[0] <= 1.5 * c.shape[1] and c.shape[1] < LONG * c.shape[0]]
    return sorted(long, key=lambda c: -c[0].shape[1] / c[0].shape[0])[:ASKED], short[:SHORT]


def shows(crops, recognize):
    """How much the crops look like text that is the right way up, how many letters they have, and whether they surely are upright."""
    chances = [c[1] for chars, _ in recognize(crops) for c in chars if not c[0].isspace()] if crops else []
    chances = np.array(chances or [0.0])
    return float((chances - GUESS).sum()), len(chances), len(chances) >= ENOUGH and chances.mean() >= FINE


def surely(crops, recognize):
    """How many letters and digits the crops have, and how surely those are read."""
    chances = [c[1] for chars, _ in (recognize(crops) if crops else ()) for c in chars if c[0].isalnum()]
    return len(chances), float(np.mean(chances)) if chances else 0.0


def turns_needed(image, find, recognize):
    """How many quarter turns to the left put the picture upright: 0 to 3. `find` gives the corners of the lines of a picture."""
    shown, letters, short = np.zeros(4), np.zeros(4), []
    for quarter in (0, 1):
        found, others = lines(np.ascontiguousarray(np.rot90(image, quarter)), find)
        short = others if quarter == 0 else short
        for runs_so in sorted({k for _, k in found}):
            crops = [c for c, k in found if k == runs_so]
            for half in (0, 2):
                turns = (quarter + runs_so + half) % 4
                much, count, sure = shows([np.ascontiguousarray(np.rot90(c, half)) for c in crops], recognize)
                if turns == 0 and sure:
                    return 0
                shown[turns] += much
                letters[turns] += count
    best = int(shown.argmax())
    if letters[best] < ENOUGH or shown[best] < max(LEAST, shown[0] + LEAST, BETTER * shown[0]):
        return 0
    # A chart with one long label up its side has many short numbers that stand upright. Its dots are read as emojis.
    count, sure = surely(short, recognize)
    if count < FEW or sure < FINE:
        return best
    # But 0, 1, 6, 8 and 9 are read about as surely on their heads, so then the numbers must also read no worse this way than the other
    return 2 if best == 2 and surely([np.ascontiguousarray(np.rot90(c, 2)) for c in short], recognize)[1] > sure else 0


def turned_back(box, turns, shape):
    """A box of the turned picture in the picture as it was, whose height and width are `shape`."""
    x0, y0, x1, y1 = box
    h, w = shape[:2]
    return [box, (w - y1, x0, w - y0, x1), (w - x1, h - y1, w - x0, h - y0), (y0, h - x1, y1, h - x0)][turns % 4]
