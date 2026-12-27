import pickle
import random

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from training.blend import blend  # noqa: E402
from training.blur import camera  # noqa: E402
from training.donor import extend  # noqa: E402
from training.photographs import doubtful, keep, rows, runs  # noqa: E402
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


def quad(x0, y0, x1, y1):
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_words_side_by_side_become_one_line():
    words = [("4.50", quad(300, 10, 340, 30)), ("Tea", quad(52, 11, 80, 31)), ("Hot", quad(10, 10, 45, 30)), ("Cake", quad(10, 50, 50, 70))]
    assert sorted(t for t, _ in runs(words)) == ["4.50", "Cake", "Hot Tea"]


def test_a_word_nobody_could_read_spoils_its_line():
    assert runs([("Hot", quad(10, 10, 45, 30)), (None, quad(52, 10, 80, 30))]) == []


def test_a_turned_line_is_laid_straight():
    page = np.full((300, 400, 3), 255, np.uint8)
    cv2.rectangle(page, (100, 100), (220, 120), (0, 0, 0), -1)
    turn = cv2.getRotationMatrix2D((160, 110), 15, 1)
    page = cv2.warpAffine(page, turn, (400, 300), borderValue=(255, 255, 255))
    corners = cv2.transform(quad(100, 100, 220, 120)[None], turn)[0]
    (data, (x0, y0, x1, y1), text), = rows(page, [("Total", corners)])
    crop = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
    assert text == "Total" and crop[y0 + 2:y1 - 2, x0 + 2:x1 - 2].mean() < 20 and crop[:y0 - 3].mean() > 235


@pytest.mark.parametrize("kind, answer, large, small, wrong", [
    ("receipts", "50.00", ("50.00", .5), ("5O.00", .5), False),            # one of them agrees
    ("receipts", "50.00", ("50,00", .5), ("50,00", .5), True),             # CORD often swaps them
    ("receipts", "25.000", ("25. 000", .99), ("25. 000", .99), False),     # the reader's own false space
    ("receipts", "TEA", ("TEH", .99), ("TEA5", .5), True),
    ("receipts", "TEA", ("TEH", .5), ("TFA", .5), False),                  # hard to read is worth teaching
    ("signs", "OPEN", ("open", .5), ("0PEN", .5), True), ("signs", "it's", ("it's", .99), ("it's", .99), True)])
def test_an_answer_both_readers_contradict_is_left_out(kind, answer, large, small, wrong):
    assert doubtful(kind, answer, large, small) == wrong


def test_practice_lines_are_kept_apart(tmp_path, monkeypatch):
    import training.photographs as p
    monkeypatch.setattr(p, "reread", lambda part: [((r[2], 1.0), (r[2], 1.0)) for r in part])
    lines = [(b"", (0, 0, 1, 1), str(i)) for i in range(100)]

    class Here:
        map = staticmethod(map)
    keep("receipts", lines, Here, tmp_path)
    learned, practice = (pickle.loads((tmp_path / d / "receipts.pkl").read_bytes()) for d in ("receipts", "dev"))
    assert learned == lines[:95] and practice == lines[95:]


def test_a_camera_spreads_a_point_and_keeps_the_light():
    img = np.full((60, 60, 3), 40, np.uint8)
    img[28:32, 28:32] = 200
    for seed in range(20):
        out = camera(img, 40, random.Random(seed))
        assert out.shape == img.shape and out.dtype == np.uint8 and out.max() <= 215 and abs(out[:10].mean() - 40) < 3
