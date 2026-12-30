import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from textreader import TextReader, Word
from textreader.icons import IconCheck, look, signs
from textreader.reader import Reading


@pytest.fixture(scope="module")
def reader():
    return TextReader(scales=(1,), keen=None)


def bed(d, x, y, ink):
    """A bed, 20 pixels high: a line icon that is no letter."""
    d.line([(x, y + 2), (x, y + 18)], ink, 2)
    d.line([(x, y + 14), (x + 22, y + 14), (x + 22, y + 18)], ink, 2)
    d.line([(x + 10, y + 13), (x + 10, y + 6), (x + 18, y + 6), (x + 22, y + 9), (x + 22, y + 14)], ink, 2)
    d.ellipse((x + 3, y + 6, x + 8, y + 11), outline=ink, width=2)


def page(ink="black", paper="white"):
    img = Image.new("RGB", (260, 120), paper)
    d, font = ImageDraw.Draw(img), ImageFont.load_default(20)
    bed(d, 20, 20, ink)
    d.text((60, 18), "Rooms", ink, font)
    d.text((26, 68), "8", ink, font)
    d.text((60, 68), "Guests", ink, font)
    return np.asarray(img)


BED, EIGHT = (17, 17, 46, 41), (24, 68, 40, 92)


@pytest.mark.parametrize("colours", [("black", "white"), ("white", "#202030"), ("#777777", "#eeeeee")])
def test_an_icon_and_a_digit_are_told_apart(colours):
    icon, digit = IconCheck().chances(page(*colours), [BED, EIGHT])
    assert icon > 0.95 and digit < 0.1


def test_no_words_need_no_look():
    assert len(IconCheck().chances(page(), [])) == 0


def test_a_place_at_the_edge_and_a_large_one_can_be_looked_at():
    grey = page()[:, :, 0]
    assert all(look(grey, box).shape == (40, 80) for box in [(-5, -5, 3, 4), (250, 100, 270, 130), (0, 0, 260, 120), (30, 30, 30, 30)])


def test_only_an_icon_that_one_reading_saw_as_a_digit_goes(reader):
    def readings(*helpers):
        lead = Reading([Word("8", BED, 0.99, "model@2x"), Word("8", EIGHT, 0.99, "model@2x")])
        lead.image = page()
        return [lead, *helpers]

    alone, twice = readings(Reading()), readings(Reading([Word("8", BED, 0.99, "model@1x")]))
    words = reader.combine(alone)
    assert [(w.text, w.box) for w in words] == [("8", EIGHT)] and not words[0].unsure
    assert [(w.text, w.box, w.unsure) for w in reader.glimpsed(alone, words)] == [("8", BED, True)]
    assert {w.box: w.unsure for w in reader.combine(twice)} == {BED: True, EIGHT: False}


def test_longer_words_and_small_print_stay(reader):
    lead = Reading([Word("bed", BED, 0.99, "model@2x")])
    lead.image = page()
    assert [w.text for w in reader.combine([lead])] == ["bed"]
    small = np.asarray(Image.fromarray(page()).resize((104, 48), Image.BOX))
    lead = Reading([Word("8", tuple(v * 0.4 for v in BED), 0.99, "model@2x")])
    lead.image = small
    assert [w.text for w in reader.combine([lead])] == ["8"]


def test_marks_are_no_letters_or_digits():
    assert signs("(9)") == "9" and signs("–") == ""
