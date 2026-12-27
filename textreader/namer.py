"""A second opinion on the emojis of a line, from the emoji reader: which one it is, or that it is an icon after all."""
from dataclasses import dataclass

import numpy as np

from emojireader import EmojiReader


@dataclass(frozen=True)
class Looks:
    """Where to look and what to believe. Distances are shares of the line's height. Set on the development pages."""
    late: float = 0.12        # the recogniser reports an emoji this far to the right of its middle
    share: float = 0.5        # how much the recogniser's own opinion counts
    icon: float = 1.0         # below 1, the network's "not an emoji" counts for less


LOOKS = Looks()


def combine(own, other, share=LOOKS.share, icon=LOOKS.icon):
    """Both opinions as one. `own` (emoji reader): "not an emoji" first; `other` (recogniser): emojis only, as it
    reads nearly every icon as some emoji and so has no say on that."""
    score = np.log(own + 1e-6)
    score[:, 1:] += share * np.log(other + 1e-4)
    score[:, 0] += share * np.log(0.1) + np.log(icon)
    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Namer:
    def __init__(self, charset, reader=None, looks=LOOKS):
        """`charset`: the recogniser's characters, to line its opinion up with the emoji reader's."""
        self.reader, self.looks = reader or EmojiReader(), looks
        self.columns = [1 + charset.index(e) for e in self.reader.emojis]

    def place(self, c, h, w):
        """The middle and size of a character's square on its line."""
        return (c[2] + c[3]) / 2 * w - self.looks.late * h, h / 2, h

    def __call__(self, crop, chars):
        """The characters of one line with its emojis named again and icons turned into spaces."""
        chars = list(chars)
        h, w = crop.shape[:2]
        at = [i for i, c in enumerate(chars) if c[0] in self.reader.known]
        if at:
            own = self.reader.chances(crop, [self.place(chars[i], h, w) for i in at])
            for i, p in zip(at, combine(own, np.stack([chars[i][4][self.columns] for i in at]), self.looks.share, self.looks.icon)):
                k = int(p.argmax())
                chars[i] = (self.reader.emojis[k - 1] if k else " ", float(p[k]), *chars[i][2:])
        return chars
