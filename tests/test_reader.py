import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from benchmark.score import score
from textreader import TextReader, Word
from textreader.reader import Rules, merge, split_words
from textreader.recognizer import decode
from training.fonts import GROUPS
from training.words import DICTIONARY, dictionary


def test_decode_joins_repeats_and_keeps_doubles():
    path = [1, 1, 0, 1, 2, 2]                       # a a _ a b b
    probs = np.eye(3)[path]
    assert [(c[0], c[2], c[3]) for c in decode(probs, "ab")] == [("a", 0, 1), ("a", 3, 3), ("b", 4, 5)]


def test_words_split_at_spaces_with_the_weakest_letter():
    chars = [("H", .9, 0, .1), ("i", .6, .1, .2), (" ", .9, .2, .3), ("4", .8, .3, .4)]
    assert split_words(chars) == [("Hi", .6, 0, .2), ("4", .8, .3, .4)]


def test_a_helper_only_replaces_unsure_words_and_fills_gaps():
    box, away = (0, 0, 40, 10), (100, 0, 140, 10)
    lead = [Word("hel1o", box, .5), Word("sure", (50, 0, 90, 10), .99)]
    helper = [Word("hello", box, .98), Word("wrong", (50, 0, 90, 10), .99), Word("extra", away, .97), Word("|", (200, 0, 204, 10), .99)]
    assert [w.text for w in merge(lead, helper, Rules())] == ["hello", "sure", "extra"]


def test_score_counts_misread_icons_and_joined_words():
    page = dict(words=[dict(text="Two", box=(0, 0, 30, 10), kind="plain"), dict(text="words", box=(34, 0, 80, 10), kind="plain")],
                icons=[(100, 0, 116, 16)])
    s = score(page, [("Twowords", (0, 0, 80, 10)), ("Q", (101, 1, 115, 15))])
    assert (s["text_right"], s["junk"], s["icons_misread"]) == (0, 2, 1)


def test_benchmark_fonts_and_words_are_never_trained_on():
    groups = [set(v.split()) for v in GROUPS.values()]
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1:])
    if not DICTIONARY.exists():
        pytest.skip("needs the wamerican package")
    train, held = ({w.lower().removesuffix("'s") for w in dictionary(held=h)} for h in (False, True))
    assert held and not train & held


@pytest.mark.parametrize("ink,paper", [("black", "white"), ("white", "#1d4ed8")])
def test_reads_a_picture(ink, paper):
    img = Image.new("RGB", (640, 200), paper)
    draw = ImageDraw.Draw(img)
    for y, line in ((30, "Weekly progress 84%"), (110, "Open lesson 12 of 30")):
        draw.text((30, y), line, fill=ink, font=ImageFont.load_default(size=30))
    words = TextReader(tesseract=False).read(img)
    assert [w.text for w in sorted(words, key=lambda w: (round(w.box[1] / 40), w.box[0]))] == \
        "Weekly progress 84% Open lesson 12 of 30".split()


def test_an_empty_picture_has_no_words():
    assert TextReader(tesseract=False).read(Image.new("RGB", (300, 200), "white")) == []


def test_a_helper_can_add_an_emoji_but_not_a_stray_letter():
    lead = [Word("Home", (0, 0, 50, 20), 0.99)]
    helper = [Word("🚀", (60, 0, 80, 20), 0.6), Word("l", (90, 0, 95, 20), 0.99)]
    assert [w.text for w in merge(lead, helper, Rules())] == ["Home", "🚀"]
