import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from textreader import TextReader, Word
from textreader.icons import LIMITS, IconCheck, has, look, signs
from textreader.reader import Reading


@pytest.fixture(scope="module")
def reader():
    return TextReader(keen=None)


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
    assert icon > 0.9 and digit < 0.1


def test_no_words_need_no_look():
    assert len(IconCheck().chances(page(), [])) == 0


def test_a_place_at_the_edge_and_a_large_one_can_be_looked_at():
    grey = page()[:, :, 0]
    assert all(look(grey, box).shape == (40, 80) for box in [(-5, -5, 3, 4), (250, 100, 270, 130), (0, 0, 260, 120), (30, 30, 30, 30)])


def lead_of(*words, image=None):
    lead = Reading(words)
    lead.image = page() if image is None else image
    return lead


def test_only_an_unsure_icon_that_one_reading_saw_as_a_digit_goes(reader):
    faint, eight = Word("8", BED, 0.9, "model@2x"), Word("8", EIGHT, 0.99, "model@2x")
    alone, twice = [lead_of(faint, eight), Reading()], [lead_of(faint, eight), Reading([Word("8", BED, 0.9, "model@1x")])]
    words = reader.combine(alone)
    assert [(w.text, w.box) for w in words] == [("8", EIGHT)] and not words[0].unsure
    assert [(w.text, w.box, w.unsure) for w in reader.glimpsed(alone, words)] == [("8", BED, True)]
    assert {w.box: w.unsure for w in reader.combine(twice)} == {BED: True, EIGHT: False}
    sure = [lead_of(Word("8", BED, 0.99, "model@2x"), eight), Reading()]
    assert {w.box: w.unsure for w in reader.combine(sure)} == {BED: True, EIGHT: False}                 # never lost, only marked


def test_a_reader_with_one_size_takes_nothing_out(reader):
    reader.scales, scales = (1,), reader.scales
    try:
        assert [w.text for w in reader.combine([lead_of(Word("8", BED, 0.9, "model@1x")), Reading()])] == ["8"]
    finally:
        reader.scales = scales


def test_a_word_taken_out_comes_back_though_something_fainter_lies_there(reader):
    readings = [lead_of(Word("8", BED, 0.9, "model@2x")), Reading([Word("ml", BED, 0.4, "model@1x")])]
    words = reader.combine(readings)
    assert words == [] and [w.text for w in reader.glimpsed(readings, words)] == ["8"]


def test_two_readings_with_other_text_or_another_place_are_no_two_readings():
    word = Word("8", BED, 0.9)
    assert has([Word("(8)", BED, 0.9)], word)
    assert not has([Word("3", BED, 0.9)], word) and not has([Word("8", EIGHT, 0.9)], word)


def test_a_line_that_runs_up_and_accents_are_left_alone(reader):
    lead = lead_of(Word("8", BED, 0.9, "model@2x"))
    lead.turned = [BED]
    assert reader.icons(lead.image, lead, [lead], {0}) == (set(), set())
    accent = [Word("è", BED, 0.99)]
    assert reader.icons(lead.image, accent, [accent]) == (set(), set())


def test_many_places_are_looked_at_in_parts():
    check = IconCheck()
    assert np.allclose(check.chances(page(), [BED, EIGHT] * 200), np.tile(check.chances(page(), [BED, EIGHT]), 200), atol=1e-4)


def badges():
    """Digits in rings and pills, as steps and counts are drawn, and a scale's label that runs up."""
    img = Image.new("RGB", (640, 420), "white")
    d, font = ImageDraw.Draw(img), ImageFont.load_default(22)
    for i, text in enumerate("2479"):
        y = 40 + 70 * i
        d.ellipse((100, y, 140, y + 40), outline="#333333", width=2)
        d.text((120, y + 20), text, "#333333", font, anchor="mm")
        d.text((170, y + 20), ["Choose a room", "Enter your name", "Pay the deposit", "Print the ticket"][i], "#333333", font, anchor="lm")
    label = Image.new("RGB", (220, 34), "white")
    ImageDraw.Draw(label).text((110, 17), "Weight in kg", "#333333", font, anchor="mm")
    img.paste(label.rotate(90, expand=True), (30, 60))
    return np.asarray(img)


def test_reading_a_page_loses_no_ringed_digit_or_sideways_unit(reader):
    looked = []
    check = reader.icons
    reader.icons = lambda *a: looked.append(a) or check(*a)
    try:
        words = [w.text for w in reader.read(badges())]
    finally:
        reader.icons = check
    assert looked and looked[0][0].shape == (420, 640, 3)
    reader.icons = None
    try:
        without = [w.text for w in reader.read(badges())]
    finally:
        reader.icons = check
    assert words == without and {"2", "4", "7", "9"} & set(words)


def test_the_check_can_be_left_out():
    assert TextReader(scales=(1,), keen=None, second=None, namer=None, icons=False).icons is None


def test_longer_words_and_small_print_stay(reader):
    lead = Reading([Word("bed", BED, 0.9, "model@2x")])
    lead.image = page()
    assert [w.text for w in reader.combine([lead])] == ["bed"]
    small = np.asarray(Image.fromarray(page()).resize((104, 48), Image.BOX))
    lead = Reading([Word("8", tuple(v * 0.4 for v in BED), 0.9, "model@2x")])
    lead.image = small
    assert [w.text for w in reader.combine([lead])] == ["8"]


def test_marks_are_no_letters_or_digits():
    assert signs("(9)") == "9" and signs("–") == ""


def test_the_limits_are_those_that_were_tested():
    assert (LIMITS.signs, LIMITS.out, LIMITS.doubt, LIMITS.small) == (2, 0.9, 0.5, 14)


@pytest.mark.parametrize("sure", [0.9, 0.49, 0.3, 0.11])
def test_unsure_gives_back_whatever_was_taken_out(reader, sure):
    readings = [lead_of(Word("8", BED, sure, "model@2x")), Reading()]
    words = reader.combine(readings)
    assert words == [] and [w.text for w in reader.glimpsed(readings, words)] == ["8"] == [w.text for w in reader.glimpsed(readings, words)]


def test_the_whole_rule_leaves_a_line_that_runs_up_alone(reader):
    lead = lead_of(Word("kg", BED, 0.99, "model@2x"), Word("17", EIGHT, 0.9, "model@2x"))
    lead.turned = [BED, EIGHT]
    check, reader.icons = reader.icons, reader.icons
    try:
        reader.icons = IconCheck()
        reader.icons.chances = lambda image, boxes: np.full(len(boxes), 0.99)
        assert [(w.text, w.confidence) for w in reader.combine([lead, Reading()])] == [("kg", 0.99), ("17", 0.9)]
    finally:
        reader.icons = check


@pytest.mark.parametrize("p, sure, high, more, want", [
    (0.91, 0.9, 20, False, "drop"), (0.89, 0.9, 20, False, "doubt"), (0.91, 0.99, 20, False, "doubt"), (0.91, 0.9, 13, False, "doubt"),
    (0.91, 0.9, 20, True, "doubt"), (0.51, 0.99, 20, False, "doubt"), (0.49, 0.99, 20, False, ""), (0.49, 0.5, 20, False, "")])
def test_the_rule_at_its_limits(p, sure, high, more, want):
    check, word = IconCheck(), Word("8", (20, 20, 32, 20 + high), sure)
    check.chances = lambda image, boxes: np.full(len(boxes), p)
    drop, doubt = check(None, [word], [[word], [word] if more else []])
    assert ("drop" if drop else "doubt" if doubt else "") == want
