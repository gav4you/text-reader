"""Averages a trained model with the donor it came from.

    python -m training.blend work/model.pt --share 0.5 --out work/blend.pt

Training on drawn lines can cost the donor some of what it learned from real
pictures. The average of the two often keeps both. The benchmark's development
pages decide which share is best.
"""
import argparse

import torch

from .charset import LATIN
from .donor import from_donor
from .train import restore, save


def blend(old, new, share):
    """`new` with each weight moved to `share` of itself and the rest of `old`."""
    a, b = old.state_dict(), new.state_dict()
    new.load_state_dict({k: a[k] * (1 - share) + v * share if v.is_floating_point() else v for k, v in b.items()})
    return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--with", dest="other", help="the other model; the donor when left out")
    p.add_argument("--share", type=float, default=0.5, help="how much of the trained model to keep")
    p.add_argument("--donor", default="work/donor")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(0)
    old = restore(a.other, a.donor, LATIN) if a.other else from_donor(a.donor, LATIN)[0]
    save(blend(old, restore(a.model, a.donor, LATIN), a.share), a.out)


if __name__ == "__main__":
    main()
