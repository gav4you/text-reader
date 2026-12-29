import json
import pickle
import random
import re

import cv2
import numpy as np
import pytest
from PIL import ImageFont

from training.amounts import FORMULAS, amount, drawn, place
from training.blur import camera
from training.photographs import REPEATS, doubtful, fetch, keep, receipts, rows, runs
from training.print import Slip, printed
from training.slips import shared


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
    wrong = {"7", "298"}
    monkeypatch.setattr(p, "reread", lambda job: [((r[2] + "x" * (r[2] in wrong), 1.0),) * 2 for r in job[0]])
    photos = [[(b"", (0, 0, 1, 1), str(n)) for n in range(i, i + 3)] for i in range(0, 300, 3)]
    def good(photos): return [r for lines in photos for r in lines if r[2] not in wrong]

    class Here:
        map = staticmethod(map)
    keep("receipts", photos, Here, tmp_path, None)
    learned, practice = (pickle.loads((tmp_path / d / "receipts.pkl").read_bytes()) for d in ("receipts", "dev"))
    assert learned == good(photos[:95]) and practice == good(photos[95:])


def test_a_download_that_breaks_off_is_not_kept(tmp_path, monkeypatch):
    class Cut:
        headers = {"Content-Length": "10"}
        parts = [b"half", b""]
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self, _): return self.parts.pop(0)
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: Cut())
    with pytest.raises(OSError):
        fetch("https://example.org/a", tmp_path / "a")
    assert not (tmp_path / "a").exists()


def test_drawn_print_has_every_digit_about_as_often():
    class Words:
        word = invented = line = staticmethod(lambda: "tea")
    slip = Slip(Words, 1, prices=0.5)
    digits = "".join(c for _ in range(3000) for c in slip.line() if c.isdigit())
    assert all(0.06 < digits.count(c) / len(digits) < 0.16 for c in "0123456789")


def test_receipt_codes_hold_look_alikes_and_mostly_keep_letters_and_digits_apart():
    class Words:
        word = invented = line = staticmethod(lambda: "tea")
    lines = [Slip(Words, seed, codes=1.0).line() for seed in range(400)]
    assert all(lines) and max(map(len, lines)) <= 44
    joined = "\n".join(lines)
    assert all(joined.count(c) > 20 for c in "S5O0I1B8Z2G6")
    assert len(re.findall(r"\d[A-Z]+\d", joined)) < 0.15 * len(lines)


def test_printed_text_lies_in_its_box():
    face = ImageFont.load_default(20).path.getvalue()
    for seed in range(30):
        img, (x0, y0, x1, y1) = printed("TOTAL 12.50", face, random.Random(seed))
        assert 0 < x0 < x1 < img.shape[1] and 0 < y0 < y1 < img.shape[0] and x1 - x0 > 2 * (y1 - y0)


def test_a_photo_that_is_also_a_test_photo_is_skipped(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    data = cv2.imencode(".png", np.full((60, 200, 3), 255, np.uint8))[1].tobytes()
    corners = dict(x1=20, y1=20, x2=80, y2=20, x3=80, y3=40, x4=20, y4=40)
    photos = [dict(image=dict(bytes=data), ground_truth=json.dumps(dict(valid_line=[dict(words=[dict(text=str(n), quad=corners)])]))) for n in range(100, 110)]
    pq.write_table(pa.Table.from_pylist(photos), tmp_path / "a.parquet")
    assert [r[2] for lines in receipts((tmp_path / "a.parquet", 100)) for r in lines] == [str(n) for n in range(100, 110) if n not in REPEATS]


def test_a_camera_spreads_a_point_and_keeps_the_light():
    img = np.full((60, 60, 3), 40, np.uint8)
    img[28:32, 28:32] = 200
    for seed in range(20):
        out = camera(img, 40, random.Random(seed))
        assert out.shape == img.shape and out.dtype == np.uint8 and out.max() <= 215 and abs(out[:10].mean() - 40) < 3


def test_a_receipt_line_is_shared_out_among_its_pieces():
    assert shared(["Tax", "62.29", "Visa", "507.00"], ["Tax", "62.29", "Visa 5O7.00"]) == ["Tax", "62.29", "Visa 507.00"]
    assert shared(["Cash", "Tendered", ":", "2,305"], ["Cash Tendered:", "2,305"]) == ["Cash Tendered:", "2,305"]
    assert shared(["1", "51.90", "2"], ["1", "51.90"]) == ["1", None]              # nobody read the 2, so it may lie outside
    assert shared(["Total", "25.000"], ["Total 25. 000"]) == [None]                # a space the answer doesn't have
    assert shared(["Take", "Away"], ["Subtotal"]) == [None]


def test_amounts_side_by_side_keep_one_space_between_them():
    face = ImageFont.load_default(20).path.getvalue()
    for seed in range(40):
        r = random.Random(seed)
        pieces = [amount(r) for _ in range(3)]
        picture, (x0, y0, x1, y1), text = drawn(pieces, face, r)
        assert text == " ".join(pieces)
        paper = picture[0, 0].astype(int)
        ink = np.abs(picture.astype(int) - paper).max(2) > 60
        assert ink[y0:y1, x0:x1].any() and not ink[:, :max(0, x0 - 1)].any() and not ink[:, x1 + 1:].any()


def test_half_the_amounts_begin_with_a_one():
    r = random.Random(3)
    first = [re.search(r"\d", amount(r)).group() for _ in range(2000)]
    assert 0.4 < first.count("1") / len(first) < 0.8 and set(first) >= set("23456789")


def test_a_code_with_a_zero_is_never_a_formula_with_an_o():
    """"C02" and "CO2" both exist, but the letter is far more common there."""
    r = random.Random(1)
    codes = [w.strip("():") for _ in range(20000) for w in place(r).split()]
    assert "F06" in codes and "B-03" in codes
    assert not [c for c in codes if "0" in c and c.replace("0", "O") in FORMULAS]
