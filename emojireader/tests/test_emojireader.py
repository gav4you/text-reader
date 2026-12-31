import io

import cv2
import numpy as np
import pytest
from PIL import Image

from emojireader import EMOJIS, EmojiReader
from emojireader.benchmark.alike import mixed
from emojireader.benchmark.pages import png, style_font
from emojireader.reader import boxes_of, rgb, square


@pytest.fixture(scope="module")
def reader():
    return EmojiReader(threads=2)


def heart(size=64):
    y, x = (np.mgrid[:size, :size] - size / 2) / (size * 0.36)
    shape = (x ** 2 + (-y) ** 2 - 1) ** 3 - x ** 2 * (-y) ** 3 < 0
    return np.where(shape[..., None], (221, 46, 68), 255).astype(np.uint8)


def test_the_list_has_every_emoji_once_and_the_model_knows_them(reader):
    assert len(set(EMOJIS)) == len(EMOJIS) == 1306
    assert reader.emojis == list(EMOJIS) and reader.known <= set(EMOJIS)


def test_a_square_is_whole_even_at_the_edge():
    picture = np.arange(30 * 100 * 3, dtype=np.uint32).reshape(30, 100, 3).astype(np.uint8)
    assert {square(picture, x, y, 30, 64).shape for x in (0, 50, 100) for y in (0, 15, 30)} == {(64, 64, 3)}
    assert square(np.zeros((30, 10, 3), np.uint8), 5, 15, 30, 64).shape == (64, 64, 3)
    assert (square(picture, 50, 15, 30, 30) == picture[:, 35:65]).all()


def test_it_names_a_heart_and_says_no_to_nothing(reader):
    picture = np.full((100, 300, 3), 255, np.uint8)
    picture[18:82, 40:104] = heart()
    named, empty = reader.name(picture, [(40, 18, 104, 82), (200, 18, 264, 82)])
    assert named.text in "❤♥" and named.confidence > 0.5 and empty.text is None
    assert reader.name(picture, []) == []


def test_pictures_become_a_font(tmp_path):
    ttlib = pytest.importorskip("fontTools.ttLib")
    ok, data = cv2.imencode(".png", heart()[:, :40])
    assert ok and cv2.imdecode(np.frombuffer(png(data.tobytes(), 32), np.uint8), -1).shape == (32, 32, 4)
    (tmp_path / "2764.png").write_bytes(data.tobytes())
    font, have = style_font(str(tmp_path))
    strike = ttlib.TTFont(io.BytesIO(font))["sbix"].strikes[128]
    assert have == ["❤"] and strike.glyphs["u2764"].imageData == png(data.tobytes(), 128)


def test_marks_become_boxes_once():
    marks = np.zeros((5, 20, 20), np.float32)
    marks[1:3], marks[3:] = 20, 0.5
    marks[0, 5, 5], marks[0, 5, 7], marks[0, 12, 12], marks[0, 2, 15] = 0.9, 0.6, 0.5, 0.1
    assert boxes_of(marks) == [((12.0, 12.0, 32.0, 32.0), pytest.approx(0.9)), ((40.0, 40.0, 60.0, 60.0), pytest.approx(0.5))]


def test_it_finds_an_emoji_on_a_page(reader):
    page = np.full((210, 300, 3), 250, np.uint8)
    page[50:74, 100:124] = heart(24)
    found, = reader.read(page)
    assert found.text in "❤♥" and all(abs(a - b) < 6 for a, b in zip(found.box, (102, 52, 122, 72)))


def test_a_faint_mark_needs_a_sure_name(reader, monkeypatch):
    box, picture = (10.0, 10.0, 50.0, 50.0), np.full((60, 60, 3), 255, np.uint8)
    marks = np.zeros((5, 4, 4), np.float32)
    marks[0, 1, 1], marks[1:3, 1, 1] = 0.2, 8
    assert len(boxes_of(marks)) == 1 and not boxes_of(marks, 0.3)
    for chance, sure, left in ((0.2, 0.7, []), (0.2, 0.9, [True]), (0.5, 0.7, [False]), (0.5, 0.3, [])):
        chances = np.zeros((1, len(EMOJIS) + 1), np.float32)
        chances[0, 1:3] = sure, 1 - sure if sure > 0.5 else sure          # and none for "not an emoji"
        chances[0, 3:7] = 0 if sure > 0.5 else 0.1
        monkeypatch.setattr(reader, "find", lambda p, at=chance: [(box, at)])
        monkeypatch.setattr(reader, "chances", lambda *a, p=chances: p.copy())
        assert [e.faint for e in reader.read(picture)] == left


def test_it_takes_pictures_of_every_kind(reader):
    drawn = heart(24)
    clear = np.dstack([drawn, np.full(drawn.shape[:2], 255, np.uint8)])
    for picture in (drawn, clear, Image.fromarray(clear), Image.fromarray(drawn).convert("P")):
        assert reader.name(picture)[0].text in "❤♥"


def test_what_shows_through_is_unlike_the_ink():
    for ink, behind in (((255, 255), 0), ((0, 0), 255), ((90, 255), 0), ((0, 255), 128)):
        picture = np.zeros((20, 20, 4), np.uint8)
        picture[5:15, 2:12] = (*[ink[0]] * 3, 255)
        picture[5:15, 12:15] = (*[ink[1]] * 3, 255)
        seen = rgb(picture)
        assert seen[0, 0, 0] == behind and seen[10, 13, 0] == ink[1]


def test_a_long_page_is_searched_in_parts(reader):
    page = np.full((4500, 200, 3), 250, np.uint8)
    for y in (60, 1910, 2036, 4400):
        page[y:y + 24, 90:114] = heart(24)
    assert sorted(round(b[1] / 10) for b, _ in reader.find(page)) == [6, 191, 204, 440]


def test_mix_ups_of_text_and_emojis_are_counted_both_ways():
    def thing(kind, text, x):
        return dict(kind=kind, text=text, box=(x, 0, x + 20, 20))

    page = dict(words=[thing("sign", "–", 0), thing("emoji like text", "🔜", 100), thing("other emoji", "🦊", 200), thing("letter", "O", 300),
                       thing("beside", "word", 400), thing("other emoji", "+", 500)], icons=[(600, 0, 620, 20)])

    def verdicts(*read):
        return [(kind, verdict) for kind, _, _, verdict in mixed(page, [(text, (x, 0, x + 20, 20)) for text, x in read])]

    kinds = ["sign", "emoji like text", "other emoji", "letter", "text", "text", "icon"]
    right = (("–", 0), ("🔜", 100), ("🦊", 200), ("O", 300), ("word", 400), ("+", 500))
    assert verdicts(*right) == [(k, "right") for k in kinds]
    assert [v for _, v in verdicts(("➖", 0), ("SOON", 100), ("🐺", 200), ("0", 300), ("8", 600))] == [
        "taken for an emoji", "taken for text", "another emoji", "read wrong", "not read", "not read", "taken for text"]
