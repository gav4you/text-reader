import random

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from training.blend import blend  # noqa: E402
from training.donor import extend  # noqa: E402
from training.train import cut  # noqa: E402


def test_adding_characters_keeps_what_was_learned():
    model = nn.Module()
    model.charset, model.head = list("ab"), nn.Linear(4, 3)
    x = torch.randn(5, 4)
    before = model.head(x).detach()
    extend(model, list("aאb"))
    after = model.head(x).detach()
    assert model.charset == list("aאb") and after.shape == (5, 4)
    assert torch.allclose(before, after[:, [0, 1, 3]])


def test_blend_is_the_average():
    old, new = nn.Linear(2, 2), nn.Linear(2, 2)
    want = old.weight * 0.75 + new.weight * 0.25
    assert torch.allclose(blend(old, new, 0.25).weight, want)


def test_a_narrow_line_is_never_cropped_to_nothing():
    data = cv2.imencode(".png", np.full((27, 19, 3), 200, np.uint8))[1].tobytes()
    for seed in range(300):
        img = cut((data, (9, 6.5, 11.3, 20.5), ","), random.Random(seed))
        assert min(img.shape[:2]) >= 2
