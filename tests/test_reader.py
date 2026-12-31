import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from benchmark.pages import unlisted
from benchmark.score import score
from emojireader import Emoji
from textreader import TextReader, Word
from textreader.emojis import place
from textreader.evidence import Strip, disputed, in_marks_of, may_replace, weigh
from textreader.finder import MARGIN, PIECE, heat
from textreader.namer import Namer, combine
from textreader.reader import (
    _is_emoji,
    Reading,
    Rules,
    curl,
    gather,
    look_again,
    merge,
    plainer,
    part_notes,
    respace,
    right_way,
    second_guess,
    settle,
    spaces_between,
    split_words,
    tidy,
    together,
    whole_emojis,
)
from textreader.recognizer import Recognizer, decode
from textreader.spelling import Speller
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


def test_two_sizes_mend_each_other_with_the_word_list():
    lists = Speller(Recognizer().charset).lists

    def one(lead, helper):
        def row(words):
            return [Word(t, (x, 0, x + w, 10), c) for t, x, w, c in words]

        return [w.text for w in merge(row(lead), row(helper), Rules(), lists)]

    assert one([("Erand", 0, 50, .99)], [("Errand", 0, 50, .98)]) == ["Errand"]
    assert one([("Daryl", 0, 50, .98)], [("Dairy", 0, 50, .56)]) == ["Daryl"]                     # a name, and much less sure
    assert one([("Hms", 0, 30, .97)], [("Hes", 0, 30, .9)]) == ["Hms"]                              # too short to tell
    assert one([("PayBridge", 0, 80, .99)], [("Bridge", 0, 80, .98)]) == ["PayBridge"]
    assert one([("unkind", 0, 50, .99)], [("un-kind", 0, 50, .9)]) == ["un-kind"]
    assert one([("Willpo", 0, 60, .99), ("er", 66, 20, .99)], [("Willpower", 0, 86, .97)]) == ["Willpower"]
    assert one([("Log", 0, 30, .99), ("in", 34, 12, .99)], [("Login", 0, 46, .97)]) == ["Log", "in"]
    assert one([("dittosseppy", 0, 110, .8)], [("dittos", 0, 50, .7), ("soppy", 56, 54, .6)]) == ["dittos", "soppy"]
    assert one([], [("lasting", 0, 50, .7), ("lastlng", 60, 50, .7), ("(7)", 120, 20, .98), ("(l)", 150, 20, .98)]) == ["lasting", "(7)"]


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


def test_the_surer_name_for_an_emoji_wins():
    lead, helper = [Word("🚕", (0, 0, 20, 20), 0.55)], [Word("🚗", (1, 0, 21, 20), 0.8)]
    assert [w.text for w in merge(lead, helper, Rules())] == ["🚗"]


def test_two_emojis_cut_apart_at_one_size_are_taken_whole_from_the_other():
    pair = Word("🐝🐺", (100, 0, 140, 20), 0.7)
    left, right = Word("🐝", (100, 0, 118, 20), 0.99), Word("🐺", (122, 0, 140, 20), 0.99)
    for lead in ([left], [right], [left, right]):
        assert whole_emojis(lead, [pair], Rules()) == [pair]
        assert merge(lead, [pair], Rules()) == [pair]
    unsure, elsewhere = Word("🐝🐺", pair.box, 0.3), Word("🐝🐺", (300, 0, 340, 20), 0.9)
    assert whole_emojis([left], [unsure, elsewhere], Rules()) == [left]
    word, other = Word("bee", left.box, 0.99), Word("🦊🐸", pair.box, 0.6)
    assert whole_emojis([word], [pair], Rules()) == [word]
    assert whole_emojis([left], [other], Rules()) == [left]                      # the leader is surer, and saw another emoji


def test_found_emojis_take_their_place_among_the_words():
    def put(words, found):
        out = place(words, found, lambda *w: Word(*w), _is_emoji)
        return [w.text for w in sorted(out, key=lambda w: w.box[0])]

    def at(x, text, w=20):
        return Emoji(text, 0.97, (x, 0, x + w, 20))

    deal, both = Word("Deal", (0, 0, 40, 20), 0.99), Word("🐝🐺", (50, 0, 100, 20), 0.9)
    assert put([deal, both], [at(50, "🐝"), at(80, "🦊")]) == ["Deal", "🐝", "🦊"]                    # a space between them
    assert put([deal], [at(50, "🐝"), at(71, "🦊")]) == ["Deal", "🐝🦊"]
    assert put([deal, both], [at(52, "🐝")]) == ["Deal", "🐝", "🐺"]                                 # what only the line has stays
    assert put([deal, Word("TOP", (50, 5, 68, 15), 0.9)], [at(49, "🔝", 22)]) == ["Deal", "🔝"]
    assert put([Word("–", (50, 5, 68, 15), 0.9)], [at(49, "➖", 22)]) == ["–"]
    assert put([Word("celebrate", (0, 0, 90, 20), 0.5)], [at(35, "🎉")]) == ["celebrate", "🎉"]


def test_an_emoji_keeps_the_punctuation_beside_it():
    def put(words, found):
        return [w.text for w in sorted(place(words, found, lambda *w: Word(*w), _is_emoji), key=lambda w: w.box[0])]

    party = Emoji("🎉", 0.9, (10, 0, 30, 20))
    assert put([Word("🎉!", (10, 0, 36, 20), 0.9)], [party]) == ["🎉!"]
    assert put([Word("🎊!!!", (10, 0, 60, 20), 0.9)], [party]) == ["🎉!!!"]                            # named by the one who saw it whole
    assert put([Word("(🎊)", (2, 0, 38, 20), 0.9)], [party]) == ["(🎉)"]
    assert put([Word("🎊🎊!", (10, 0, 58, 20), 0.9)], [party, Emoji("🦊", 0.9, (31, 0, 51, 20))]) == ["🎉🦊!"]
    assert put([Word("🎊!", (10, 0, 36, 20), 0.9)], [party, Emoji("❕", 0.9, (28, 0, 36, 20))]) == ["🎉!"]
    assert put([Word("🎊❔", (10, 0, 36, 20), 0.9)], [party]) == ["🎉?"]                                # seen by the line's reading alone
    assert put([Word("🐝!🦊", (10, 0, 58, 20), 0.9)], [party]) == ["🎉!🦊"]                            # only the first was found
    assert put([Word("(🐝🐺🦊)", (0, 0, 80, 20), 0.9)], [Emoji("🎉", 0.9, (30, 0, 50, 20))]) == ["(🐝🎉🦊)"]
    assert put([Word("🐝!", (10, 0, 36, 20), 0.9)], [party, Emoji("🦊", 0.9, (36, 0, 56, 20))]) == ["🎉!", "🦊"]


def test_a_caption_and_its_large_emoji_both_stay():
    def put(text, sure, box, emoji="🎨", chance=0.9, faint=False):
        return [w.text for w in place([Word(text, box, sure)], [Emoji(emoji, chance, (0, 0, 80, 90), faint)], lambda *w: Word(*w), _is_emoji)]

    below, above, inside = (20, 74, 60, 90), (20, 0, 60, 16), (20, 36, 60, 52)
    for box in (below, above):
        assert put("Paint", 0.99, box) == put("Paint", 0.99, box, chance=0.99) == put("Paint", 0.99, box, faint=True) == ["Paint", "🎨"]
    assert put("7", 0.99, below) == ["7", "🎨"]
    assert put("Paint", 0.5, below, chance=0.99) == ["🎨"]                    # not clear: a scrap of the emoji
    assert put("l", 0.99, below, chance=0.99) == ["🎨"]                       # as is a lone letter
    assert put("Paint", 0.99, inside, chance=0.99) == ["🎨"]                  # written on it
    assert put("SOON", 0.99, below, "🔜", 0.95) == ["🔜"]


def test_a_clear_word_is_not_taken_for_an_emoji():
    def put(word, sure, emoji, chance, box=(5, 5, 35, 25)):
        out = place([Word(word, box, sure)], [Emoji(emoji, chance, (0, 0, 40, 40))], lambda *w: Word(*w), _is_emoji)
        return [w.text for w in out]

    assert put("100", 1.0, "💯", 0.99) == ["100"]
    assert put("$", 0.94, "💲", 0.74) == ["$"]
    assert put("%", 0.99, "♾", 0.9) == ["%"]
    assert put("5", 0.4, "🔴", 0.97) == ["5"]                              # written on it
    assert put("0", 0.68, "🗝", 0.93) == ["🗝"]                             # a scrap of it
    assert put("X", 0.97, "✖", 0.64) == ["X"]
    assert put("BACK", 0.97, "🔙", 0.98) == ["🔙"]
    assert put("BACK", 0.99, "🔙", 0.92) == ["🔙"]                          # written on it, so it speaks for it
    assert put("BACK", 0.99, "🔙", 0.85) == ["BACK"]
    for text, emoji in (("BEAN", "🔙"), ("bank", "🔙"), ("Send", "🔚"), ("and", "🔚"), ("tip", "🔝"), ("news", "🆕"), ("moon", "🔜"), ("A1C", "🔤"), ("NO", "🔛")):
        assert put(text, 0.99, emoji, 0.92) == [text]                       # only like what is written on it
    for sign, emoji in (("@", "🔃"), ("✓", "✅"), ("■", "🔳"), ("×", "✖")):
        assert put(sign, 0.88, emoji, 0.36) == put(sign, 0.88, emoji, 0.99) == [sign] and put(sign, 0.5, emoji, 0.99) == [sign if emoji == "✖" else emoji]
    assert put("A", 0.99, "🅰", 0.92) == ["🅰"] and put("A", 0.99, "🅱", 0.92) == ["A"]
    assert put("O", 0.4, "🔴", 0.6) == ["🔴"]
    assert put("½", 0.99, "🔆", 0.99) == ["½"]
    assert put("+", 0.92, "⛑", 0.97, (12, 12, 26, 26)) == ["⛑"]              # too small for a sign that is all there is
    three = [Word(t, (10, y, 60, y + 20), 0.9) for t, y in (("one", 10), ("two", 40), ("3", 70))]
    assert place(three, [Emoji("🧿", 0.8, (0, 0, 100, 100))], lambda *w: Word(*w), _is_emoji) == three
    for text, sure, chance, left in (("›", 0.89, 0.92, "›"), ("a", 0.4, 0.92, "a"), ("1", 0.4, 0.99, "1"), ("·", 0.4, 0.85, "🦿")):
        faint = Emoji("🦿", chance, (0, 0, 40, 40), True)
        assert [w.text for w in place([Word(text, (5, 5, 35, 25), sure)], [faint], lambda *w: Word(*w), _is_emoji)] == [left]
    for chance, left in ((0.92, "🔜"), (0.88, "SOON")):
        assert [w.text for w in place([Word("SOON", (5, 5, 35, 25), 1.0)], [Emoji("🔜", chance, (0, 0, 40, 40), True)], lambda *w: Word(*w), _is_emoji)] == [left]


def test_a_question_mark_can_be_an_emoji():
    def put(word, box, *found):
        words = [Word(word, box, 0.9)] if word else []
        return [w.text for w in place(words, list(found), lambda *w: Word(*w), _is_emoji)]

    def seen(text, chance=0.95, faint=False, x=0):
        return Emoji(text, chance, (x, 0, x + 20, 20), faint)

    assert put("❔", (0, 0, 20, 20)) == ["❔"]                                  # a word of its own, as in "❔ Maybe"
    assert put("❕", (0, 0, 20, 20), seen("❕", faint=True)) == ["❕"]
    assert put("", None, seen("❔", faint=True)) == ["❔"]
    assert put("", None, seen("❔", 0.85, True)) == []
    assert put("", None, seen("❓", 0.6)) == ["❓"]
    assert put("❗❗", (0, 0, 40, 20), seen("❗"), seen("❗", x=20)) == ["❗❗"]
    assert put("?", (5, 0, 15, 20), seen("❔", faint=True)) == ["?"]
    assert put("3+4=7", (0, 0, 60, 20), seen("🟰", 0.6, x=36)) == ["3+4=7"]
    assert put("XNo", (0, 0, 60, 20), seen("❌", 0.97)) == ["XNo", "❌"]
    assert put("Sale❗❗", (0, 0, 100, 20)) == ["Sale❗❗"]
    assert [w.text for w in place([Word("$", (5, 0, 15, 20), 0.5)], [seen("💲", 0.9, True)], lambda *w: Word(*w), _is_emoji)] == ["$"]


def test_an_empty_button_is_not_an_emoji():
    def put(sure, *found):
        return [w.text for w in place([Word("⚪", (0, 0, 20, 20), sure)], list(found), lambda *w: Word(*w), _is_emoji)]

    assert put(0.7) == [] and put(0.9) == ["⚪"]
    assert put(0.7, Emoji("⚪", 0.7, (0, 0, 20, 20))) == ["⚪"]


def test_two_opinions_on_an_emoji():
    # "Not an emoji" is the namer's call alone; between emojis both count.
    icon = combine(np.array([[.98, .01, .01]]), np.array([[.99, .01]]))
    emoji = combine(np.array([[.02, .50, .48]]), np.array([[.05, .90]]))
    assert icon.argmax() == 0 and emoji.argmax() == 2


def test_an_emoji_beside_a_number_is_a_word_of_its_own():
    chars = [("🎵", .9, 0, .2), ("4", .9, .2, .4), (".", .9, .4, .5), ("0", .8, .5, .7), (" ", 1, .7, .8), ("a", .9, .8, 1)]
    assert [w[0] for w in split_words(chars)] == ["🎵", "4.0", "a"]


def test_look_alikes_are_settled_by_their_neighbours():
    def read(text):
        return "".join(c[0] for c in tidy([(c, .9, 0, 1) for c in text]))

    assert read("give | l already, l'eau") == "give | I already, l'eau"
    assert read("Pius VIl, XIl's FlFA (1954−1978)") == "Pius VII, XII's FIFA (1954–1978)"
    assert read("World War Il.") == "World War II."
    assert read("Power Bl, a Ul kit, APls and KPls") == "Power BI, a UI kit, APIs and KPIs"
    assert read("at 4.34 PM") == "at 4:34 PM"
    assert read("the Ul Design of a Ul, Ul-based") == "the UI Design of a UI, UI-based"
    assert read("so it goes.…") == "so it goes…"
    for text in ("the opera Il Trovatore", "Al Green is Ill, all well −5", "Smith et Al.", "Al-Qaeda", "HCl, AlN and CCl4", "Il Trovatore", "10−3", "x−y", "URLs", "QWl7-XKl9", "ABl2CD3", "7XKl", "Room 215 PM", "at 1024PM", "$942 PM", "975 PM", "942 PMs", "1942 PM", "radio 740 AM", "154 pm long", "0.5 l of water", "2l", "Ul. Mokotowska", "Zia Ul Haq", "Inzamam-Ul-Haq", "Eid Ul Adha", "Eid-Ul-Fitr", "Ul Edith", "Bl 12", "Rd Bl Gn Ye", "Als", "Bls", "Pauls"):
        assert read(text) == text


def test_the_unlisted_pages_hold_no_plain_words():
    words = unlisted(["cabin", "river", "stone", "Naomi", "Oslo"], count=400)
    assert not {"cabin", "river", "stone"} & set(words) and {"Naomi", "we'll", "river-stone", "RiverStone"} <= set(words)


def test_a_dropped_word_does_not_hide_a_sure_one():
    lead, helper = [Word("diet📢💂", (0, 0, 60, 20), 0.2)], [Word("diet", (0, 0, 28, 20), 1.0)]
    assert [w.text for w in merge(lead, helper, Rules())] == ["diet"]


def test_the_namer_knows_the_recognisers_emojis_and_drops_a_plain_shape():
    recognize = Recognizer()
    name = Namer(recognize.charset)
    crop = np.full((40, 120, 3), 255, np.uint8)
    probs = np.full(len(recognize.charset) + 1, 1e-4, np.float32)
    chars = [("a", .9, 0, .2, probs), ("🚗", .9, .4, .6, probs)]
    assert [c[0] for c in name(crop, chars)] == ["a", " "]


def seen(text, charset, doubt=()):
    """What the recogniser would give for `text`; `doubt` maps a place to (other letter, its chance)."""
    index, rows = {c: i for i, c in enumerate(charset, 1)}, []
    for at, c in enumerate(text):
        row = np.full(len(charset) + 1, 1e-6)
        row[index[c]] = 1.0
        if at in doubt:
            other, chance = doubt[at]
            row[index[other]], row[index[c]] = chance, 1 - chance
        rows += [row, np.eye(len(charset) + 1)[0] + 1e-6]
    grid = np.array(rows)
    return [(c, conf, a / len(grid), (b + 1) / len(grid), None, a, b) for c, conf, a, b in decode(grid, charset)], grid


def test_a_doubtful_letter_is_settled_by_the_word_list():
    charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:"
    spell = Speller(charset)

    def read(*a):
        return "".join(c[0] for c in spell(*seen(*a)))

    assert read("the canvoys, left", charset, {5: ("o", 0.2)}) == "the convoys, left"
    assert read("CANVOYS", charset, {1: ("O", 0.2)}) == "CONVOYS"
    assert read("canvoys", charset) == "canvoys"                                            # read without doubt
    assert read("Shephards", charset, {5: ("e", 0.2)}) == "Shepherds"
    assert read("Quorvik Zorblat", charset, {9: ("a", 0.2)}) == "Quorvik Zorblat"           # no listed word fits
    assert read("the buttan is", charset, {8: ("o", 0.4)}) == "the button is"               # a double letter
    assert spell([], np.zeros((0, len(charset) + 1))) == []


def test_the_word_list_leaves_names_and_marked_words_alone():
    charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:'-0123456789"
    spell = Speller(charset)
    # The other letter always gives a listed word, and the picture leaves some room for it.
    for text, doubt in (("we'll meet", {2: ("l", 0.1)}), ("my e-mail", {4: ("m", 0.1)}), ("API", {2: ("T", 0.1)}),
                        ("iPhone", {1: ("p", 0.1)}), ("Chaim", {4: ("n", 0.1)}), ("Dana", {3: ("e", 0.1)})):
        assert "".join(c[0] for c in spell(*seen(text, charset, doubt))) == text


def test_a_settled_word_is_no_surer_than_the_picture():
    charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ "
    chars = Speller(charset)(*seen("canvoys", charset, {1: ("o", 0.2)}))
    assert "".join(c[0] for c in chars) == "convoys" and max(c[1] for c in chars) < 0.9


def test_a_line_is_read_again_when_unsure_or_with_quotes_and_dashes():
    assert not look_again([("a", 0.99, 0, 1), (" ", 0.2, 0, 1)])
    assert look_again([("a", 0.9, 0, 1)])
    assert look_again([("“", 1.0, 0, 1)])
    assert not look_again([])


def test_the_surer_of_two_readings_of_a_line_wins():
    first = [("hcllo", 0.6, 0.0, 0.3), ("wor1d", 0.9, 0.4, 0.7), ("😀", 0.4, 0.8, 0.9)]
    second = [("hello", 0.9, 0.0, 0.3), ("wold", 0.7, 0.4, 0.7), ("O", 0.99, 0.8, 0.9), ("x", 0.99, 0.95, 1.0)]
    assert [w[0] for w in settle(first, second)] == ["hello", "wor1d", "😀"]
    assert [w[0] for w in settle([("tobe", 0.7, 0.0, 0.4)], [("to", 0.9, 0.0, 0.18), ("be", 0.9, 0.22, 0.4)])] == ["to", "be"]
    assert settle(first, []) == first
    assert settle([], second) == []


def test_the_second_reading_settles_quotes_and_dashes():
    assert settle([("“Take", 1.0, 0, 1)], [('"Take', 0.8, 0, 1)]) == [('"Take', 1.0, 0, 1)]
    assert settle([("a–b", 0.9, 0, 1)], [("a-b", 0.3, 0, 1)])[0][0] == "a–b"


def test_a_listed_word_is_preferred_where_two_readings_differ():
    listed = Speller(Recognizer().charset).lists
    assert listed("gratified,") and listed("gratihed") is False and listed("$5") is None
    assert settle([("gratihed", 0.96, 0, 1)], [("gratified", 0.6, 0, 1)], listed)[0][0] == "gratified"
    assert settle([("gratified", 0.6, 0, 1)], [("gratihed", 0.9, 0, 1)], listed)[0][0] == "gratified"
    assert settle([("gratihed", 0.96, 0, 1)], [("gratified", 0.3, 0, 1)], listed)[0][0] == "gratihed"


@pytest.mark.parametrize("read, meant", [("$4.883.11", "$4,883.11"), ("$8,855,69", "$8,855.69"),
                                         ("$1.234,56", "$1.234,56"), ("#1579", "#1579"), ("#12.50", "#12.50"), ("1.234.56", "1.234.56"),
                                         ("$1,234,567.89 b", "$1,234,567.89 b"), ("#1,234.50", "#1,234.50"), ("#1.234.50", "#1.234.50")])
def test_amounts_of_money(read, meant):
    assert "".join(c[0] for c in tidy([(c, 1.0, 0, 1) for c in read])) == meant


def test_an_unsure_hash_before_an_amount_is_a_dollar_sign():
    for read, meant in (("a #1,234,567.89 b", "a $1,234,567.89 b"), ("#2.390.16", "$2,390.16"), ("#1579", "#1579")):
        assert "".join(c[0] for c in tidy([(c, 0.6 if c == "#" else 1.0, 0, 1) for c in read])) == meant


@pytest.mark.parametrize("gap, apart, ink, meant", [(12, 4, 0, "ab 66"), (3, 4, 0, "ab66"), (12, 10, 0, "ab66"), (12, 4, 232, "ab66")])
def test_a_number_that_stands_apart_from_the_word_before_it_is_parted(gap, apart, ink, meant):
    """`apart` is how far its letters are spaced, `ink` how dark they are."""
    crop = np.full((48, 120, 3), 255, np.uint8)
    chars, x = [], 0
    for c, space in zip("ab66", (apart, gap, apart, 0)):
        crop[10:38, x:x + 16] = ink
        chars.append((c, 1.0, x / 120, (x + 16) / 120))
        x += 16 + space
    assert "".join(c[0] for c in respace(chars, crop)) == meant


@pytest.mark.parametrize("read, at, other, chance, meant", [
    ("dunkedadrugs.org", 6, "@", .02, "dunked@drugs.org"), ("dunkedadrugs.org", 6, "@", .001, "dunkedadrugs.org"),
    ("dunkedadrugs", 6, "@", .02, "dunkedadrugs"), ("give | already", 5, "I", .02, "give I already"),
    ("give | already", 5, "I", .001, "give | already"), ("give |already", 5, "I", .02, "give I already"), ("Home | About", 5, "I", .02, "Home | About"),
    ("news |sport | travel", 5, "I", .02, "news |sport | travel"), ("Al tools", 1, "I", .02, "AI tools"), ("Al tools", 1, "I", .0003, "Al tools"),
    ("Al-made", 1, "I", .02, "AI-made"), ("Al Green", 1, "I", .02, "Al Green"), ("Al2O3", 1, "I", .02, "Al2O3"), ("Al 6061-T6", 1, "I", .02, "Al 6061-T6"), ("Al 2027", 1, "I", .02, "AI 2027"), ("et Al.", 4, "I", .02, "et Al.")])
def test_a_runner_up_is_taken_only_where_the_words_ask_for_it(read, at, other, chance, meant):
    charset = "@I"
    chars = [(c, 1.0, 0, 1, [0, *(chance if (k, o) == (at, other) else 0 for o in charset)]) for k, c in enumerate(read)]
    assert "".join(c[0] for c in second_guess(chars, charset)) == meant


def test_a_reading_with_an_at_sign_or_an_i_beats_one_with_an_a_or_a_bar():
    assert settle([("dunkedadrugs.org", 0.99, 0, 1)], [("dunked@drugs.org", 0.6, 0, 1)])[0][0] == "dunked@drugs.org"
    assert settle([("I", 0.6, 0, 1)], [("|", 0.9, 0, 1)])[0][0] == "I"


@pytest.mark.parametrize("read, meant", [("they'11 go", "they'll go"), ("l'1l", "I'll"), ("She’I1", "She’ll"), ("we'11.", "we'll."),
                                         ("WE'LL", "WE'LL"), ("WE'1L", "WE'1L"), ("WE'I1", "WE'LL"), ("I'11", "I'll"),
                                         ("l'11 maggio", "l'11 maggio"), ("I'll", "I'll"), ("i'll", "i'll"), ("L'11 settembre", "L'11 settembre"),
                                         ("class of '11", "class of '11"), ("rock'11", "rock'11"), ("it'112", "it'112")])
def test_a_contraction_ends_in_letters(read, meant):
    assert "".join(c[0] for c in tidy([(c, 1.0, 0, 1) for c in read])) == meant


@pytest.mark.parametrize("read, meant", [("Ox1ABE", "0x1ABE"), ("at Oxff00", "at 0xff00"), ("OxFACE", "0xFACE"), ("Oxbed", "Oxbed"), ("Oxford", "Oxford"),
                                         ("Ox 11", "Ox 11")])
def test_a_hexadecimal_number_starts_with_a_zero(read, meant):
    assert "".join(c[0] for c in tidy([(c, 1.0, 0, 1) for c in read])) == meant


@pytest.mark.parametrize("read, meant", [("59°54'48°N", "59°54'48\"N"), ("10°44'20“ E", "10°44'20\" E"), ("20° and 30°", "20° and 30°"),
                                         ("59°54'48\"N", "59°54'48\"N")])
def test_the_seconds_of_a_place_on_the_map(read, meant):
    assert "".join(c[0] for c in tidy([(c, 1.0, 0, 1) for c in read])) == meant


def test_a_lone_digit_is_not_reported_twice():
    lead, helper = [Word("7", (124, 39, 127, 56), .9)], [Word("7", (129, 41, 132, 55), .99), Word("7", (160, 41, 163, 55), .99)]
    assert len(merge(lead, helper, Rules())) == 2


def test_the_first_recogniser_settles_o_and_zero():
    assert settle([("H2O", 0.8, 0, 1)], [("H20", 0.99, 0, 1)])[0][0] == "H2O"
    assert settle([("so", 0.8, 0, 1)], [("s0", 0.99, 0, 1)])[0][0] == "so"
    for first, second in (("2o24", "2024"), ("1oo", "100"), ("Do", "DO")):
        assert settle([(first, 0.6, 0, 1)], [(second, 0.99, 0, 1)])[0][0] == second


def one_word(scale, larger, *readings, height=16, width=80, charset="abcdefghijklmnopqrstuvwxyz@-. "):
    """A strip of one word in the middle of a page's line, on which each text has the given chance."""
    probs = np.full((30, len(charset) + 1), 1e-5)
    probs[:, 0] = 1
    for text, chance in readings:
        for i, c in enumerate(text):
            probs[2 * i + 1, charset.index(c) + 1] = chance
            probs[2 * i + 1, 0] = 1e-5
    text, sure = max(readings, key=lambda r: r[1])
    size = height * scale, width * scale
    return Strip.of(probs, [(text, sure, 0.0, 1.0)], np.eye(3), size, scale, larger)


def test_the_text_that_fits_all_strips_best_wins():
    charset, word = "abcdefghijklmnopqrstuvwxyz@-. ", Word("grodx", (0, 0, 80, 16), .96)
    strips = [one_word(2, False, ("grodx", .96), ("groox", .04)), one_word(2, True, ("groox", .92), ("grodx", .001)),
              one_word(1, False, ("groox", .7), ("grodx", .3)), one_word(1, True, ("groox", .98), ("grodx", .001))]
    assert [w.text for w in weigh([word], strips, charset)] == ["groox"]
    assert weigh([word], strips[:1], charset) == [word]                                         # nobody read anything else
    assert weigh([word], [strips[0], one_word(1, False, ("groox", .6), ("grodx", .4))], charset) == [word]              # not much better
    assert weigh([word], strips, charset, skip=lambda text: True) == [word]


@pytest.mark.parametrize("old, neighbour, pieces", [
    (Word("abx", (0, 0, 27, 16), .96), None, [("a", .03, .07), ("b", .17, .2), ("xy", .3, .4)]),        # x is the end of this word, and mostly outside it
    (Word("cd", (42, 0, 80, 16), .96), Word("ab", (0, 0, 41, 16), .96), [("bcd", .4, 1)])])              # b is the last letter of the word before
def test_a_letter_between_two_words_neither_goes_nor_comes_twice(old, neighbour, pieces):
    strips = [replace(one_word(scale, True, (" ".join(p[0] for p in pieces), .99)), words=[(t, .99, a, b) for t, a, b in pieces]) for scale in (1, 2)]
    words = [old, neighbour] if neighbour else [old]
    assert weigh(words, strips, "abcdefghijklmnopqrstuvwxyz@-. ", lambda text: False) == words


def test_a_word_gives_back_the_first_letter_of_the_word_after_it():
    page = [Word("abx", (0, 0, 20, 16), .96), Word("xy", (18, 0, 27, 16), .96)]                       # "SIMPLIFIEDT TAX"
    pieces = [("ab", .03, .13), ("xy", .18, .33)]
    strips = [replace(one_word(scale, True, ("ab xy", .99)), words=[(t, .99, a, b) for t, a, b in pieces]) for scale in (1, 2)]
    letters = "abcdefghijklmnopqrstuvwxyz@-. "
    assert [w.text for w in weigh(page, strips, letters, lambda text: False)] == ["ab", "xy"]
    assert [w.text for w in weigh(page[:1], strips, letters, lambda text: False)] == ["abx"]            # nobody else has the x


def test_a_word_whose_box_starts_late_keeps_its_first_letter_when_it_is_parted():
    word, pieces = Word("abc", (13, 0, 80, 16), .96), [("a", 0, .2), ("b", .4, .6), ("c", .8, 1)]     # a lies mostly outside the box
    strips = [replace(one_word(scale, True, ("a b c", .99)), words=[(t, .99, a, b) for t, a, b in pieces]) for scale in (1, 2)]
    assert [w.text for w in weigh([word], strips, "abcdefghijklmnopqrstuvwxyz@-. ", lambda text: False)] == ["a", "b", "c"]


def test_a_typeset_mark_is_not_held_against_a_word():
    charset, word = "abcdefghijklmnopqrstuvwxyz'’ ", Word("rock’n’roll", (0, 0, 80, 16), .9)
    strips = [one_word(scale, False, ("rock'n'roll", .6), ("rock'n'oll", .3), charset=charset) for scale in (1, 2)]
    strips.append(one_word(2, True, ("rock'n'oll", .6), ("rock'n'roll", .3), charset=charset))
    assert weigh([word], strips, charset) == [word]


def test_the_larger_recogniser_is_asked_where_the_sizes_disagree():
    word, crops = Word("uenkins", (0, 0, 80, 16), .96), [np.zeros((1, 1)), np.zeros((1, 1))]
    small = [replace(one_word(2, False, ("uenkins", .96)), crop=crops[0]), replace(one_word(1, False, ("jenkins", .7)), crop=crops[1])]
    larger = replace(one_word(1, True, ("jenkins", .98)), crop=crops[1])
    assert disputed([word], [small[0]]) == []
    assert disputed([word], [*small, larger]) == [small[0]]
    assert [s.scale for s in disputed([word], small)] == [2, 1]


def test_the_reader_weighs_the_sizes_and_asks_the_larger_recogniser():
    reader = TextReader(scales=(1,), threads=1)
    charset, box, asked = reader.recognize.charset, (0, 0, 80, 16), []

    def strip(scale, larger, *readings):
        return replace(one_word(scale, larger, *readings, charset=charset), crop=np.zeros((16 * scale, 80 * scale, 3), np.uint8))

    lead = Reading([Word("grodx", box, .96)], [strip(2, False, ("grodx", .96), ("groox", .04))])
    helper = Reading([Word("groox", box, .7)], [strip(1, False, ("groox", .7), ("grodx", .3))])

    def larger(crops):
        """Reads "groox" on every line."""
        asked.append(len(crops))
        grid = np.full((30, len(charset) + 1), 1e-5)
        kept, chances = strip(1, True, ("groox", .98), ("grodx", .001)).grid
        grid[:, kept] = chances
        return [([(c, .98, i / 5, (i + 1) / 5, grid[2 * i + 1], 2 * i + 1, 2 * i + 1) for i, c in enumerate("groox")], grid)] * len(crops)

    reader.second = None
    assert [w.text for w in reader.combine([lead, helper])] == ["grodx"]
    reader.second = larger
    assert [w.text for w in reader.combine([lead, helper])] == ["groox"] and asked == [2]
    assert [w.text for w in reader.combine([list(lead), list(helper)])] == ["grodx"]


def test_a_strip_that_ran_two_words_together_has_no_say():
    charset = "abcdefghijklmnopqrstuvwxyz@-. "
    lead = [Word("bexa", (0, 0, 36, 16), .6), Word("thxee", (40, 0, 80, 16), .6)]
    assert weigh(lead, [one_word(1, True, ("betathree", .99)), one_word(1, False, ("betathree", .99))], charset) == lead


@pytest.mark.parametrize("old, new, may", [
    ("Mirand", "Miranda", True), ("51,143.35", "$1,143.35", True), ("FC0:", "FCO:", False), ("0x1ABE", "Ox1ABE", False), ("Ox1ABE", "0x1ABE", False), ("co-op’s", "c0-op's", False), ("Łukasz", "Lukasz", False), ("mödern", "modern", True), ("Lukasz", "Łukasz", True), ("oafishones.", "oafish-ones.", True), (")1662", "1662", True),
    ("FCO:", "FC0:", False), ("AI", "Al", False), ("@home", "ahome", False), ("9:42", "942", False), ("unkind-", "unkind", False),
    ("peruvian", "peruvian_", False), ("67%", "−67%", False), ("that's", "that'", False), ("Log", "Login", False), ("errand", "erxand", False),
    ("erxand", "errand", True), ("HDR", "™", False),
    ("3.50", "350", False), ("U.S.", "US", False), ("-5", "5", False), ("10", "1O", False), ("faq", "fag", False), ("hopeless.", "hopeless", True)])
def test_what_the_fit_may_decide(old, new, may):
    lists = Speller(Recognizer().charset).lists
    assert may_replace(old, new, lists) is may


@pytest.mark.parametrize("old, new, meant", [("co-ap’s", "co-op's", "co-op’s"), ("“Mlranda", "\"Miranda", "“Miranda"), ("1990–2O22", "1990-2022", "1990–2022"),
                                             ("its", "it's", "it's")])
def test_a_replacement_keeps_the_kind_of_marks(old, new, meant):
    assert in_marks_of(old, new) == meant


def test_a_narrow_crop_is_cut_at_the_right_steps():
    strip = Strip.of(np.full((6, 3), 1 / 3), [], np.eye(3), (40, 20), 1, False)
    assert len(strip.chances(0, 1, 3)) == 6


def test_a_line_reads_the_same_whatever_is_read_with_it():
    read = Recognizer()
    crops = [np.random.default_rng(i).integers(0, 255, (30, w, 3), np.uint8) for i, w in enumerate((90, 95, 300, 700))]
    together = read(crops)
    for crop, (_, probs) in zip(crops, together):
        assert np.allclose(read([crop])[0][1], probs, atol=1e-3)


def test_typeset_marks_send_a_line_to_the_second_recogniser():
    sure = lambda text: [(c, 1.0, 0, 1) for c in text]  # noqa: E731
    assert look_again(sure("it's")) and look_again(sure("9-17")) and not look_again(sure("sign-up"))


@pytest.mark.parametrize("read, at, chance, meant", [("1990-2022", 4, .1, "1990–2022"), ("1990-2022", 4, .01, "1990-2022"),
                                                     ("555-1234", 3, .9, "555-1234"), ("90210-1234", 5, .9, "90210-1234"),
                                                     ("2026-12-25", 4, .1, "2026-12-25"), ("sign-up", 4, .1, "sign-up")])
def test_a_dash_between_two_numbers_is_long_if_it_had_a_chance(read, at, chance, meant):
    charset = "@I–"
    chars = [(c, 1.0, 0, 1, [0, 0, 0, chance if k == at else 0]) for k, c in enumerate(read)]
    assert "".join(c[0] for c in second_guess(chars, charset)) == meant


@pytest.mark.parametrize("read, chances, meant", [
    ("it's", (.95, .95, .92, .3, .3), "it’s"), ("it’s", (.6, .4, .4, .05, .05), "it's"), ("it's", (.75,) * 5, "it's"), ("it's", (.75,) * 9, "it’s"),
    ("it's", (.9,) * 4, "it's"), ("f'it'", (.9,) * 5, "f'it'")])
def test_the_apostrophes_of_a_page_decide_together_which_kind_they_are(read, chances, meant):
    lines = [[(c, 1.0, 0, 1, [0, 0, chance if c in "'’" else 0]) for c in read] for chance in chances]
    curl(lines, "'’")
    assert ["".join(c[0] for c in line) for line in lines] == [meant] * len(lines)


@pytest.mark.parametrize("read, gap, sure, meant", [("67 15", 4, .6, "6715"), ("67 15", 14, .6, "67 15"), ("t: //", 4, .6, "t://"),
                                                   ("k/ ab", 4, .6, "k/ab"), ("ab cd", 4, .6, "ab cd"), ("67 15", 4, .99, "67 15")])
def test_a_doubtful_space_goes_out_of_a_number_or_an_address(read, gap, sure, meant):
    crop = np.full((48, 160, 3), 255, np.uint8)
    chars, x = [], 0
    for c in read:
        width = gap - 3 if c == " " else 16
        if c != " ":
            crop[10:38, x:x + 16] = 0
        chars.append((c, sure if c == " " else 1.0, x / 160, (x + width) / 160))
        x += width + (0 if c == " " else 3)
    assert "".join(c[0] for c in respace(chars, crop)) == meant


@pytest.mark.parametrize("read, gap, meant", [
    ("http: //t.co", 2, "http://t.co"), ("https:/ /t.co", 2, "https://t.co"), ("www.mit. edu", 2, "www.mit.edu"), ("kim@mit. edu", 2, "kim@mit.edu"), ("https://mit. edu", 2, "https://mit.edu"),
    ("http: //mit. edu", 2, "http://mit.edu"), ("https://mit. edu", 14, "https://mit. edu"),
    ("http: //t.co", 14, "http: //t.co"), ("www.mit. edu", 14, "www.mit. edu"),                                  # as wide as a real space
    ("kim_2 @mit.io", 2, "kim_2 @mit.io"), ("main.py /data", 2, "main.py /data"), ("https:// first", 2, "https:// first"),    # some fonts set real ones this tight
    ("at last. net", 2, "at last. net"), ("ask @mit.io", 2, "ask @mit.io"), ("and /or", 2, "and /or"), ("https:// ", 2, "https:// ")])
def test_a_tight_space_goes_out_of_an_address_however_sure(read, gap, meant):
    crop = np.full((48, 400, 3), 255, np.uint8)
    chars, x = [], 0
    for c in read:
        width = gap if c == " " else 16
        if c != " ":
            crop[10:38, x:x + 16] = 0
        chars.append((c, 0.99 if c == " " else 1.0, x / 400, (x + width) / 400))
        x += width + (0 if c == " " else 3)
    assert "".join(c[0] for c in respace(chars, crop)) == meant


@pytest.mark.parametrize("read, gap, meant", [("BACC", 26, "B A C C"), ("123R", 26, "1 2 3 R"), ("12 3", 26, "1 2 3"), ("BACC", 14, "BACC"),
                                             ("FOUNDATION", 26, "FOUNDATION"), ("12", 26, "1 2")])
def test_letters_and_digits_as_far_apart_as_cells_are_parted_where_another_reading_has_a_space(read, gap, meant):
    solid, wide = read.replace(" ", ""), 16 * 10 + 26 * 10
    crop = np.full((48, wide, 3), 255, np.uint8)
    chars = []
    for k, c in enumerate(solid):
        x = k * (16 + gap)
        crop[10:38, x:x + 16] = 0
        chars.append((c, 1.0, x / wide, (x + 16) / wide))
    for k in [k for k, c in enumerate(read) if c == " "]:                      # a space the recogniser is not sure of
        chars.insert(k, (" ", 0.6, chars[k - 1][3], chars[k][2]))
    def known(text):
        return text == "FOUNDATION"

    middles = [((k + 1) * (16 + gap) - gap / 2) / wide for k in range(len(solid) - 1)]
    assert "".join(c[0] for c in respace(chars, crop, known, middles)) == meant
    assert "".join(c[0] for c in respace(chars, crop, known)).replace(" R", "R") == read       # a letter after a digit has a rule of its own


def columns(first, second, gap, end):
    """Characters 16 wide and 4 apart in a strip, two groups of them `gap` apart, the last one `end` away from its end."""
    wide = 20 * len(first + second) - 8 + gap + 10 + end
    crop, chars, x = np.full((48, wide, 3), 255, np.uint8), [], 10
    for k, c in enumerate(first + second):
        x += gap - 4 if k == len(first) else 0
        crop[10:38, x:x + 16] = 0
        chars.append((c, 1.0, x / wide, min(1, (x + 16) / wide)))
        x += 20
    return chars, crop


@pytest.mark.parametrize("gap, between", [(60, " "), (40, "")])
def test_neighbours_a_column_apart_are_parted_whatever_they_are(gap, between):
    chars, crop = columns("smith@mit.edu", "£592.52", gap, 10)
    assert "".join(c[0] for c in respace(chars, crop)) == "smith@mit.edu" + between + "£592.52"


@pytest.mark.parametrize("end, sure", [(10, 1.0), (-8, 0.4)])
def test_a_letter_of_the_next_column_that_the_strip_cuts_is_no_more_than_a_guess(end, sure):
    chars, crop = columns("#10212", "7", 60, end)
    out = respace(chars, crop)
    assert "".join(c[0] for c in out) == "#10212 7" and out[-1][1] == sure and min(c[1] for c in out[:-1]) == 1.0


def test_a_number_set_wide_is_not_cut_beside_its_thin_one():
    """A till sets every digit as wide as the next, so there is much room beside a 1."""
    wide = 57 * 5
    crop = np.full((48, wide, 3), 255, np.uint8)
    chars = []
    for k, c in enumerate("91000"):
        middle, half = 57 * k + 28, 6 if c == "1" else 19
        crop[10:38, middle - half:middle + half + 1] = 0
        chars.append((c, 1.0, (middle - 4) / wide, (middle + 4) / wide))
    assert "".join(c[0] for c in respace(chars, crop)) == "91000"


def test_lone_letters_of_a_form_are_parted_where_another_reading_parts_them_but_digits_are_not():
    grid = np.zeros((10, 4))
    line = Strip.of(grid, [], np.eye(3, dtype=np.float32), (20, 200), 1, True)
    others = [Word(t, (50 * k + 20, 0, 50 * k + 30, 20), 1.0) for k, t in enumerate("ABCD")]
    def chars(text):
        return [(c, 1.0, (50 * k + 15) / 200, (50 * k + 35) / 200) for k, c in enumerate(text)]
    assert np.allclose(spaces_between(chars("ABCD"), line, others), [0.25, 0.5, 0.75])
    assert np.allclose(spaces_between(chars("12CD"), line, others), [0.5, 0.75])
    assert spaces_between(chars("ABCD"), line, []) == [] == spaces_between(chars("ABCD"), line, [Word("ABCD", (10, 0, 190, 20), 1.0)])


def test_a_faint_number_beside_a_black_dot_stays_whole():
    wide = 400
    crop = np.full((48, wide, 3), 250, np.uint8)
    crop[16:32, 4:20] = 0
    crop[10:38, 50:130] = 235                                                   # what a blur leaves between letters
    chars = [("•", 1.0, 4 / wide, 20 / wide), (" ", 1.0, 20 / wide, 50 / wide)]
    for k, c in enumerate("1831"):
        crop[10:38:4, 52 + 20 * k:56 + 20 * k] = 200
        chars.append((c, 1.0, (50 + 20 * k) / wide, (66 + 20 * k) / wide))
    chars += [(c, 1.0, (140 + 20 * k) / wide, (156 + 20 * k) / wide) for k, c in enumerate("ab")]
    crop[10:38, 140:176] = 0
    assert "".join(c[0] for c in respace(chars, crop, lambda text: False)).startswith("• 1831")


def test_a_blurred_code_is_not_cut_between_a_letter_and_a_digit():
    wide = 300
    crop = np.full((48, wide, 3), 250, np.uint8)
    chars = []
    for k, c in enumerate("DCT2He"):
        x = 20 + 40 * k
        crop[10:38:4, x:x + 32] = 100 if k else 20
        crop[10:38:4, x + 32:x + 40] = 195 if k == 2 else 170                   # the blur joins them, though more faintly here
        chars.append((c, 1.0, x / wide, (x + 32) / wide))
    assert "".join(c[0] for c in respace(chars, crop, lambda text: False)) == "DCT2He"


def test_the_clear_finder_leads_unless_it_leaves_out_ink():
    def quad(x0, x1):
        return np.float32([[x0, 10], [x1, 10], [x1, 30], [x0, 30]])

    image = np.full((40, 300, 3), 255, np.uint8)
    for x in (10, 40, 110, 140):
        image[12:28, x:x + 16] = 0
    cells, row, word = [quad(8, 58), quad(108, 158)], quad(8, 158), quad(200, 260)

    def spans(clear, blurred):
        return sorted((int(q[0, 0]), int(q[1, 0])) for q in together(clear, blurred, image))

    assert spans(cells, [row]) == [(8, 58), (108, 158)]
    assert spans(cells[:1], [row]) == [(8, 158)]                             # the clear one lost half of the line
    assert spans([row], cells) == [(8, 158)]
    page = np.float32([[0, 0], [300, 0], [300, 41], [0, 41]])
    assert spans([page], [row, word]) == [(8, 158), (200, 260)]              # one box around all, as it draws in a heavy blur
    assert spans([], [row, word]) == [(8, 158), (200, 260)] and spans([word], []) == [(200, 260)]


def test_the_raised_cents_of_a_price_stay_when_both_finders_see_them():
    def quad(x0, y0, x1, y1):
        return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    image = np.full((180, 320, 3), 255, np.uint8)
    for x in (20, 90, 160):
        image[50:130, x:x + 50] = 0
    for x in (222, 246):
        image[52:76, x:x + 18] = 0
    price, cents = quad(12, 42, 270, 138), quad(216, 46, 270, 82)                # the box of the price reaches over the cents
    kept = together([price, cents], [price + 2, cents + 1], image)
    assert any(np.array_equal(q, price) for q in kept) and any(np.array_equal(q, cents) for q in kept)
    assert len(kept) == 2


def test_an_upright_line_of_one_finder_covers_the_pieces_of_the_other():
    image = np.full((300, 60, 3), 255, np.uint8)
    for y in range(20, 260, 30):
        image[y:y + 20, 14:34] = 0
    line = np.float32([[10, 270], [10, 12], [38, 12], [38, 270]])
    half = np.float32([[10, 130], [10, 12], [38, 12], [38, 130]])
    assert len(together([half], [line], image)) == 1 and np.array_equal(together([half], [line], image)[0], line)
    assert np.array_equal(together([line], [half], image)[0], line)


@pytest.mark.parametrize("read, at, meant", [("819x301", 3, "819x301"), ("kim88@mit.io", 2, "kim88@mit.io"), ("kim88", 2, "kim 88")])
def test_a_size_or_an_address_is_not_parted_at_a_digit(read, at, meant):
    crop = np.full((48, 300, 3), 255, np.uint8)
    chars, x = [], 0
    for k, c in enumerate(read):
        crop[10:38, x:x + 16] = 0
        chars.append((c, 1.0, x / 300, (x + 16) / 300))
        x += 16 + (12 if k == at else 3)
    assert "".join(c[0] for c in respace(chars, crop)) == meant


def test_the_spaces_of_a_date_stay_though_a_narrow_digit_stands_as_far_from_the_next():
    crop = np.full((48, 300, 3), 255, np.uint8)
    chars, x = [], 0
    for c in "26 2026 11:15":
        thin = c in "1:"
        if c != " ":
            crop[10:38, x + 5 * thin:x + (9 if thin else 14)] = 0
        chars.append((c, 0.97 if c == " " else 1.0, x / 300, (x + (9 if c == " " else 14)) / 300))
        x += 9 if c == " " else 16
    assert "".join(c[0] for c in respace(chars, crop)) == "26 2026 11:15"


@pytest.mark.parametrize("read, gap, meant", [("Ialready", 12, "I already"), ("Ialready", 5, "Ialready"), ("Illness", 12, "Illness"),
                                             ("Ireland", 12, "Ireland"), ("Iran", 12, "Iran"), ("Ikea", 12, "Ikea"), ("Iranian", 12, "Iranian")])
def test_an_i_is_parted_from_the_word_it_ran_into(read, gap, meant):
    crop = np.full((48, 200, 3), 255, np.uint8)
    chars, x = [], 0
    for k, c in enumerate(read):
        crop[10:38, x:x + 16] = 0
        chars.append((c, 1.0, x / 200, (x + 16) / 200))
        x += 16 + (gap if k == 0 else 3)
    listed = Speller([*map(chr, range(65, 91)), *map(chr, range(97, 123)), "'"]).lists
    assert "".join(c[0] for c in respace(chars, crop, listed)) == meant


@pytest.mark.parametrize("read, foot, meant", [("Europa,19", 22, "Europa, 19"), ("Europa,19", 38, "Europa,19"), ("Europa,19", 32, "Europa,19"),
                                              ("km2", 22, "km2"), ("Type99b", 22, "Type99b")])
def test_a_footnotes_raised_number_is_parted_from_its_word(read, foot, meant):
    crop = np.full((48, 200, 3), 255, np.uint8)
    chars = []
    for k, c in enumerate(read):
        crop[10:foot if c.isdigit() else 46 if c == "p" else 38, 20 * k:20 * k + 16] = 0
        chars.append((c, 1.0, k / 10, (20 * k + 16) / 200))
    assert "".join(c[0] for c in part_notes(chars, crop)) == meant


@pytest.mark.parametrize("read, meant", [("Richarď's", "Richard's"), ("Roberť’s", "Robert’s"), ("loď", "loď"), ("ťuk", "ťuk")])
def test_an_apostrophe_is_not_read_into_the_letter_before_it_too(read, meant):
    assert "".join(c[0] for c in tidy([(c, 1.0, 0, 1) for c in read])) == meant


def test_a_turned_picture_is_read_the_right_way_up():
    from textreader.turn import turned_back, turns_needed
    image = Image.new("RGB", (420, 160), "white")
    font = ImageFont.load_default(24)
    for i, line in enumerate(("The invoice was paid", "Quarterly report 2026", "Meeting notes attached")):
        ImageDraw.Draw(image).text((20, 15 + 45 * i), line, "black", font)
    upright = np.asarray(image)
    reader = TextReader(namer=None, second=None)
    want = {w.text: w.box for w in reader.read(upright)}
    assert {"invoice", "Quarterly", "2026", "attached"} <= set(want)
    for quarter in (1, 2, 3):
        turned = np.ascontiguousarray(np.rot90(upright, quarter))
        assert turns_needed(turned, lambda p: reader.find_lines(p, 2), reader.recognize) == 4 - quarter
        words = {w.text: w.box for w in reader.read(turned)}
        assert set(words) == set(want)
        for text, box in words.items():                         # the boxes are places in the turned picture
            back = turned_back(box, quarter, upright.shape)      # turning it by `quarter` made it, so this undoes that
            assert np.allclose(back, want[text], atol=3)


def test_a_picture_without_text_is_not_turned():
    from textreader.turn import turns_needed
    reader = TextReader(namer=None, second=None)
    noise = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    for picture in (np.full((300, 200, 3), 255, np.uint8), noise):
        assert turns_needed(picture, lambda p: reader.find_lines(p, 2), reader.recognize) == 0


def test_a_table_with_a_long_label_up_its_side_is_not_turned():
    from textreader.turn import turns_needed
    font, image = ImageFont.load_default(24), Image.new("RGB", (560, 640), "white")
    draw = ImageDraw.Draw(image)
    for row in range(12):
        for column in range(6):
            draw.text((90 + 75 * column, 20 + 50 * row), str(37 * (6 * row + column + 1) % 90 + 10), "black", font)
    label = Image.new("RGB", (600, 32), "white")
    ImageDraw.Draw(label).text((5, 1), "Number of patients seen in every ward by week", "black", font)
    image.paste(label.rotate(90, expand=True), (20, 20))
    reader = TextReader(namer=None, second=None, keen=None)
    assert turns_needed(np.asarray(image), lambda p: reader.find_lines(p, 2), reader.recognize) == 0


def reads(sure):
    """A recogniser that is as sure of a crop as its colour says: `sure` gives the chance for each colour. Numbers have two letters."""
    return lambda crops: [([("8", sure[int(c[2, 2, 0])], 0, 1)] * (30 if c.shape[1] > 100 else 2), None) for c in crops]


@pytest.mark.parametrize("over, up, turns", [(0.95, 0.99, 2), (0.99, 0.95, 0), (0.97, 0.97, 0)])
def test_numbers_that_read_well_upside_down_do_not_keep_a_page_on_its_head(over, up, turns):
    from textreader.turn import turns_needed
    page, quads = np.full((400, 400, 3), 255, np.uint8), []
    for i in range(12):                                         # three long lines, then nine numbers, each with a mark at both ends
        x, y, w = (20, 20 + 30 * i, 300) if i < 3 else (20 + 60 * (i % 3), 120 + 30 * (i // 3), 30)
        page[y:y + 20, x:x + w // 2], page[y:y + 20, x + w // 2:x + w] = (10, 20) if i < 3 else (30, 40)
        quads.append(np.float32([[x, y], [x + w, y], [x + w, y + 20], [x, y + 20]]))
    chances = {10: 0.80, 20: 0.99, 30: over, 40: up}            # the end that a crop begins with tells which way up it is
    assert turns_needed(page, lambda p: quads if (p == page).all() else [], reads(chances)) == turns


@pytest.mark.parametrize("size", [(9000, 2), (2, 9000), (3, 3)])
def test_a_picture_a_few_pixels_thin_is_not_turned(size):
    from textreader.turn import turns_needed
    assert turns_needed(np.full((*size, 3), 255, np.uint8), None, None) == 0


def test_a_tight_column_of_digits_is_not_a_turned_line():
    """On its side "80808" makes as much sense."""
    reader = TextReader(scales=(1,), threads=1, second=None, keen=None)
    column = [Word(c, (12, 10 + 20 * i, 28, 28 + 20 * i), 1.0, "model@2x") for i, c in enumerate("80808")]
    helper = Reading([Word("80808", (10, 8, 30, 110), 0.99, "third@1x")])
    helper.turned.append((10, 8, 30, 110))
    readings = [Reading(column), helper]
    assert [w.text for w in reader.combine(readings)] == list("80808") and not reader.glimpsed(readings, reader.combine(readings))


def test_a_letter_read_across_a_turned_line_goes():
    reader = TextReader(namer=None, second=None, turn=False)
    lead, helper = Reading([Word("T", (12, 40, 28, 60), 0.9), Word("2008", (100, 40, 150, 60), 0.99)]), Reading()
    helper.turned.append((10, 10, 30, 110))
    assert [w.text for w in reader.combine([lead, helper])] == ["2008"]


def page_of(*rows):
    return [Word(t, (90 * j, 40 * i, 90 * j + 80, 40 * i + 30), 0.99) for i, row in enumerate(rows) for j, t in enumerate(row.split())]


def test_a_receipt_confirms_its_sums_and_points_at_a_wrong_digit():
    from textreader.checks import check
    rows = ["Tea 1 15,000", "Rice 2 24,400", "Subtotal 39,400", "Tax 3,940", "Total 43,340", "Cash 50,000", "Change 6,660"]
    assert {c.kind: c.holds for c in check(page_of(*rows))} == {"change": True, "total": True, "lines": True}
    words = page_of(*[r.replace("24,400", "21,400") for r in rows])
    wrong = [c for c in check(words) if not c.holds]
    assert [c.kind for c in wrong] == ["lines"] and "21,400" in {words[i].text for i in wrong[0].doubtful}
    # A till that rounds is no wrong digit, and neither is a sum that fails in more than one.
    for change in (("43,340", "43,341"), ("Tax 3,940", "Tax 1,000")):
        assert all(c.holds for c in check(page_of(*[r.replace(*change) for r in rows[:5]])))


def test_check_digits_put_a_misread_number_in_doubt():
    from textreader.checks import check
    good = {"card": "4111 1111 1111 1111", "book": "978-0-306-40615-7", "iban": "GB82 WEST 1234 5698 7654 32"}
    for kind, text in good.items():
        assert [(c.kind, c.holds) for c in check(page_of("Number " + text))] == [(kind, True)]
        words = page_of("Number " + text.replace("1", "7", 1).replace("306", "806"))
        assert [(c.kind, c.holds, len(c.doubtful)) for c in check(words)] == [(kind, False, len(text.split()))]
    assert check(page_of("Order 1234 5678 9012", "Call 555 123 4567")) == []
    assert [(c.kind, c.holds) for c in check(page_of("DE89 3704 0044 0532 0130 00"))] == [("iban", True)]     # no card number in its middle
    assert [(c.kind, c.holds, len(c.words)) for c in check(page_of("ES91 2100 0418 4502 0005 1332 EUR"))] == [("iban", True, 6)]
    assert check(page_of("Call 978 555 1234 978 555 9876")) == []


def test_the_command_line_marks_unsure_words(tmp_path):
    picture = tmp_path / "page.png"
    image = Image.new("RGB", (420, 80), "white")
    ImageDraw.Draw(image).text((20, 20), "Invoice 2026", "black", ImageFont.load_default(30))
    image.save(picture)
    run = subprocess.run([sys.executable, "-m", "textreader", str(picture), "--unsure", "--json"], capture_output=True, text=True, check=True)
    assert [(w["text"], w["unsure"]) for w in json.loads(run.stdout)] == [("Invoice", False), ("2026", False)]


def test_a_price_with_a_letter_in_it_is_doubtful():
    from textreader.checks import letters
    rows = ["Tea 12.00", "Rice 114.0C", "Milk 55.DC", "Oil S0.46", "Salt 1.50", "Total 1,382.96", "Box B12.5 v1.22 A4 USB3.00"]
    words = page_of(*rows)
    assert [words[c.words[0]].text for c in letters(words)] == ["114.0C", "55.DC", "S0.46"]
    assert not letters(page_of("Water 36.5C", "Oven 20.0C", "Tea 12.00"))


def test_unsure_words_are_given_only_when_asked_for_and_numbers_must_be_surer():
    from textreader.checks import best_of, hard_to_read
    def word(text, sure):
        return Word(text, (0, 0, 9, 9), sure)
    assert [w.unsure for w in (word("Total", 0.96), word("Total", 0.9), word("43.50", 0.96), word("43.50", 0.99))] == [False, True, True, False]
    assert hard_to_read([word("a", 0.5), word("b", 0.99), word("c", 0.99)]) and not hard_to_read([word("a", 0.99)] * 5 + [word("b", 0.5)])
    assert best_of([[word("invoice", 0.8)], [word("invoice", 0.99)], [word("it", 0.99)]]) == 1
    reader = TextReader(namer=None, second=None, turn=False)
    lines = [Word("faint", (0, 0, 50, 20), 0.3), Word("clear", (0, 40, 50, 60), 0.99), Word("smudge", (0, 80, 50, 99), 0.02)]
    assert [w.text for w in reader.combine([lines])] == ["clear"]
    assert [w.text for w in reader.glimpsed([lines], lines[1:2])] == ["faint"]
    assert reader.glimpsed([lines], [Word("feint", (0, 0, 48, 20), 0.6)]) == []
    helped = [lines, [Word("21", (90, 0, 120, 20), 0.72), Word("cleat", (0, 40, 50, 60), 0.7)]]              # only a helper saw this number
    assert [w.text for w in reader.combine(helped)] == ["clear"]
    assert [w.text for w in reader.glimpsed(helped, lines[1:2])] == ["faint", "21"]
    reader.readings = lambda image: helped
    page = np.full((120, 200, 3), 255, np.uint8)
    assert [w.text for w in reader.read(page)] == ["clear"] and [w.text for w in reader.read(page, unsure=True)] == ["clear", "faint", "21"]


def test_large_letters_that_both_sizes_miss_are_read_from_a_smaller_picture():
    img = Image.new("RGB", (2200, 1200), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "TOTAL 31.000", fill="black", font=ImageFont.load_default(size=200))
    draw.text((40, 700), "small print", fill="black", font=ImageFont.load_default(size=30))
    reader = TextReader(tesseract=False, keen=None)
    find = reader.find_lines
    reader.find_lines = lambda image, scale=1: [] if scale >= 1 else find(image, scale)         # as on a photographed receipt
    assert [w.text for w in reader.read(img)] == ["TOTAL", "31.000"]
    reader.find_lines = find
    assert sorted(w.text for w in reader.read(img)) == ["31.000", "TOTAL", "print", "small"]


def test_a_large_picture_seen_in_pieces_fits_together_and_skips_empty_ones():
    image = np.random.default_rng(0).integers(0, 255, (PIECE[0] + 96, PIECE[1] + 64, 3), np.uint8)
    seen = []

    def session(x):
        seen.append(x.shape)
        return x[:, :1]

    whole = image[:, :, 0].astype(np.float32)
    assert np.array_equal(heat(session, lambda x: x, image)[0, 0], whole)
    assert len(seen) == 4 and max(h * w for *_, h, w in seen) <= (PIECE[0] + 2 * MARGIN) * (PIECE[1] + 2 * MARGIN)
    image[:PIECE[0] + MARGIN, :PIECE[1] + MARGIN] = 255
    seen.clear()
    heat(session, lambda x: x, image)
    assert len(seen) == 0                                                          # every piece here is as good as white


@pytest.mark.parametrize("size,doubled", [(20, True), (60, False)])
def test_a_large_picture_is_doubled_only_for_small_letters(size, doubled):
    img = Image.new("RGB", (2400, 1600), "white")
    draw = ImageDraw.Draw(img)
    for y in (100, 1400):
        draw.text((1500, y), "Total amount due", fill="black", font=ImageFont.load_default(size=size))
    reader, seen = TextReader(tesseract=False), []
    find = reader.find_lines
    reader.find_lines = lambda image, scale=1: seen.append(image.shape[1]) or find(image, scale)
    assert [w.text for w in sorted(reader.read(img), key=lambda w: (w.box[1] > 800, w.box[0]))] == ["Total", "amount", "due"] * 2
    assert (4800 in seen) is doubled


def test_an_amount_cut_at_its_comma_is_taken_whole_from_the_other_size():
    whole = Word("35,000", (0, 0, 60, 20), 0.99)
    for lead in ([("35", 0, 20), ("5,000", 14, 60)], [("35", 0, 20), ("5,000", 18, 60)], [(",000", 22, 60)], [("35", 0, 20), ("000", 26, 60)]):
        words = [Word(t, (a, 0, b, 20), 1.0) for t, a, b in lead]
        assert merge(words, [whole], Rules()) == [whole]
        assert merge(words, [replace(whole, confidence=0.8)], Rules()) == words                  # not when the other is unsure
    other = Word("36,000", whole.box, 1.0)
    assert merge([other], [whole], Rules()) == [other]


def test_a_whole_amount_is_not_glued_to_the_number_beside_it():
    two = [Word("8", (0, 0, 10, 20), 1.0), Word("15,884.60", (18, 0, 100, 20), 1.0)]
    assert merge(two, [Word("815,884.60", (0, 0, 100, 20), 0.99)], Rules()) == two
    assert merge(two[::-1], [Word("815,884.60", (0, 0, 100, 20), 0.99)], Rules()) == two[::-1]
    assert merge(two, [Word("315,884.60", (0, 0, 100, 20), 0.99)], Rules()) == two
    cents = [two[0], Word("884.60", (18, 0, 100, 20), 1.0)]
    assert merge(cents, [Word("8,884.60", (0, 0, 100, 20), 0.99)], Rules()) == cents
    for lead, meant in ((("1,250", "000"), "1,250,000"), (("1", ",234.50"), "1,234.50"), (("$1", "234.50"), "$1,234.50")):
        words = [Word(lead[0], (0, 0, 40, 20), 1.0), Word(lead[1], (44, 0, 90, 20), 1.0)]
        whole = Word(meant, (0, 0, 90, 20), 0.99)
        assert merge(words, [whole], Rules()) == [whole]
        words[1] = replace(words[1], box=(56, 0, 90, 20))                                 # further apart than a comma
        assert merge(words, [whole], Rules()) == words
    one = [Word("5,000", (12, 0, 60, 20), 1.0)]
    assert merge(one, [Word("15,000", (0, 0, 60, 20), 0.98)], Rules()) == one


def test_a_line_that_reads_both_ways_up_goes_by_the_others_or_is_left_out():
    def sure(line):
        return sum(len(w[0]) for w in line)

    clear, turnable, same = ([("ASPHERICAL",)], []), ([("009",)], [("600",)]), ([("808",)], [("808",)])
    here, beside, far = (0, 0, 20, 100), (30, 0, 50, 100), (900, 0, 920, 100)
    assert right_way([clear, turnable], [here, beside], sure) == [0, 0]
    assert right_way([clear[::-1], turnable], [here, beside], sure) == [1, 1]
    assert right_way([clear, turnable], [here, far], sure) == [0, None]
    assert right_way([clear, clear[::-1], turnable], [here, here, beside], sure) == [0, 1, None]
    assert right_way([turnable, same], [here, beside], sure) == [None, 0]
    unsure = [("600", 0.8)], [("009", 1.0)]                                         # 600 may just be harder to read here
    assert right_way([unsure], [here], lambda line: 3 * (line[0][1] > 0.9)) == [None]
    assert right_way([([("20116", 0.8)], [("2016", 1.0)])], [here], lambda line: 4 * (line[0][1] > 0.9)) == [1]


def test_a_turned_number_is_never_read_in_part_or_upside_down():
    img = Image.new("RGB", (700, 400), "white")
    font = ImageFont.load_default(size=24)
    for text, x, way in (("600", 60, 90), ("8,000", 120, 90), ("Growth rate", 600, 270)):
        side = Image.new("RGB", (int(font.getlength(text)) + 12, 36), "white")
        ImageDraw.Draw(side).text((6, 2), text, fill="black", font=font)
        img.paste(side.rotate(way, expand=True), (x, 100))
    words = [w.text for w in TextReader(tesseract=False).read(img)]
    assert set(words) <= {"600", "8,000", "Growth", "rate"} and {"8,000", "Growth", "rate"} <= set(words)


def test_a_long_thin_line_is_read_whole():
    text = "Order 80461 of 12 March: 3 boxes at 15.90, paid by card 2291 on delivery"
    font = ImageFont.load_default(size=22)
    img = Image.new("RGB", (int(font.getlength(text)) + 20, 30), "white")
    ImageDraw.Draw(img).text((10, 1), text, fill="black", font=font)
    assert img.width > 24 * img.height
    assert [w.text for w in sorted(TextReader(tesseract=False).read(img), key=lambda w: w.box[0])] == text.split()


def test_a_very_wide_strip_gets_a_margin_before_it_is_read_in_pieces(monkeypatch):
    seen = []

    def pieces(finder, image):
        seen.append(image.shape)
        return [[[0, 700], [900, 700], [900, 800], [0, 800]]]

    monkeypatch.setattr("textreader.reader.find", pieces)
    quad, = TextReader(tesseract=False).find_lines(np.zeros((200, 10000, 3), np.uint8), 2)
    assert seen == [(2500, 10000, 3)] * 2 and quad[:, 1].tolist() == [-450, -450, -350, -350]


@pytest.mark.parametrize("size", [(3, 3), (20, 3000), (3000, 20), (900, 60)])
def test_thin_and_tiny_pictures(size):
    assert TextReader(tesseract=False).read(Image.new("RGB", size, "white")) == []


def test_a_sign_only_the_donor_knows_makes_the_letters_beside_it_unsure():
    reader = TextReader(threads=1).third
    known, probs = len(reader.columns), np.zeros((1, 6, reader.columns.max() + 2), np.float32)
    strange = next(k for k in range(1, probs.shape[2]) if k not in set(reader.columns))
    one, two, three = (reader.columns[reader.charset.index(c) + 1] for c in "123")
    for t, k in enumerate((one, strange, two, reader.columns[reader.charset.index(" ") + 1], three, 0)):
        probs[0, t, k] = 1
    reader.session = type("Session", (), {"run": lambda *_: [probs]})()
    (chars, grid), = reader([np.zeros((48, 48, 3), np.uint8)])
    assert [(c[0], c[1]) for c in chars] == [("1", 0), ("2", 0), (" ", 1), ("3", 1)] and grid.shape[1] == known


def test_a_lone_digit_that_the_first_recogniser_leaves_out_is_taken_from_the_larger_one():
    image, quad = np.zeros((40, 40, 3), np.uint8), np.float32([[0, 0], [20, 0], [20, 32], [0, 32]])
    reader = TextReader(scales=(1,), threads=1)
    empty = np.zeros((10, len(reader.recognize.charset) + 1), np.float32)
    said = {}
    reader.recognize, charset = lambda crops: [([], empty)] * len(crops), reader.recognize.charset
    reader.recognize.charset = charset
    reader.second = lambda crops: [([(c, 0.99, 0.2, 0.6, empty[0], 2, 5) for c in said["text"]], empty)] * len(crops)
    for text, words in (("0", ["0"]), ("±", []), ("10", [])):
        said["text"] = text
        assert [w.text for w in reader.read_once(image, 1, [quad])] == words


@pytest.mark.parametrize("way,options", [(90, {}), (270, {}), (90, {"keen": None})])
def test_a_line_that_runs_up_or_down_is_read(way, options):
    img = Image.new("RGB", (900, 700), "white")
    side = Image.new("RGB", (420, 60), "white")
    ImageDraw.Draw(side).text((10, 5), "ASPHERICAL", fill="black", font=ImageFont.load_default(size=44))
    img.paste(side.rotate(way, expand=True), (100, 100))
    ImageDraw.Draw(img).text((400, 300), "Total 1", fill="black", font=ImageFont.load_default(size=40))
    words = {w.text: w.box for w in TextReader(tesseract=False, **options).read(img)}
    assert sorted(words) == ["1", "ASPHERICAL", "Total"]
    x0, y0, x1, y1 = words["ASPHERICAL"]
    assert 95 < x0 < x1 < 165 and 95 < y0 < y1 < 525 and y1 - y0 > 200


def test_the_third_recogniser_gives_chances_in_our_order_of_characters():
    reader = TextReader(scales=(1,), threads=1)
    assert reader.third.charset == reader.recognize.charset
    img = Image.new("RGB", (330, 60), "white")
    ImageDraw.Draw(img).text((10, 5), "Total 31.50", fill="black", font=ImageFont.load_default(size=44))
    (chars, grid), = reader.third([np.asarray(img)])
    assert [w[0] for w in split_words(chars)] == ["Total", "31.50"]
    assert grid.shape[1] == len(reader.recognize.charset) + 1
    assert grid[:, reader.recognize.charset.index("⛹") + 1].max() == 0                   # one that it doesn't know


def test_a_line_that_only_the_third_reading_finds_is_filled_in():
    img = Image.new("RGB", (500, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "Total 31.50", fill="black", font=ImageFont.load_default(size=30))
    draw.text((40, 200), "Thank you", fill="black", font=ImageFont.load_default(size=30))
    reader = TextReader()
    find = reader.find_lines
    reader.find_lines = lambda image, scale=1: [q for q in find(image, scale) if scale == "keen" or q[:, 1].max() < image.shape[0] / 2]
    assert [w.text for w in reader.read(img)] == ["Total", "31.50", "Thank", "you"]
    assert TextReader(keen=None).third is None


def spread(text, step=40, high=30, y=0):
    """Its letters as words, `step` apart. A space takes most of a step."""
    out, x = [], 0
    for c in text:
        if c != " ":
            out.append(Word(c, (x, y, x + 5, y + high), 0.9))
        x += step if c != " " else 0.8 * step
    return out


def test_letters_set_far_apart_are_joined_to_listed_words_only():
    lists = Speller(Recognizer().charset).lists
    assert [w.text for w in gather(spread("NEW ARR|VALS"), lists)] == ["NEW", "ARRIVALS"]
    assert [w.text for w in gather(spread("SP⭕RT"), lists)] == ["SPORT"]
    whole = gather(spread("MENU"), lists)[0]
    assert whole.box == (0, 0, 125, 30) and whole.confidence == 0.9
    for text, step in (("MTWTFSS", 40), ("ABCDEF", 40), ("MENU", 90), ("ABC", 40), ("menu", 40),      # a calendar, a keyboard, a table
                       ("JFMAMJJASOND", 40), ("PWDL", 40), ("010200301RHE", 40), ("NO12345OK", 40), ("BACCAC", 40)):
        words = spread(text, step)
        assert gather(words, lists) == words
    sizes = [Word(t, (40 * k, 0, 40 * k + 20, 30), 0.9) for k, t in enumerate(["XS", "S", "M", "L", "XL"])]
    assert gather(sizes, lists) == sizes
    assert gather(spread("MENU"), lambda text: None) == spread("MENU")                               # without a word list


def test_unsure_accents_go_from_a_page_without_sure_ones():
    lists = Speller(Recognizer().charset).lists
    page = [Word("JALAN", (0, 0, 9, 9), 1.0)] * 20
    unsure = [Word("TEBRÁU", (0, 0, 9, 9), 0.6), Word("Ťax", (0, 0, 9, 9), 0.95), Word("café", (0, 0, 9, 9), 0.95), Word("Paraná", (0, 0, 9, 9), 0.9)]
    assert [w.text for w in plainer(page + unsure, lists)[20:]] == ["TEBRAU", "Tax", "café", "Paraná"]
    assert plainer([*page, Word("Kraków", (0, 0, 9, 9), 1.0), *unsure], lists)[21:] == unsure


def test_merge_adds_no_digit_that_the_word_beside_it_already_ends_with():
    rules, five = Rules(), Word("5", (103, 84, 108, 116), 1.0, "third@1x")
    lead = [Word("l=5", (46, 85, 104, 117), 0.99, "model@2x")]                   # its box stops short of the 5
    assert [(w.text, w.box) for w in merge(lead, [five], rules)] == [("l=5", (46, 85, 108, 117))]
    first = Word("5", (40, 84, 46, 116), 1.0, "third@1x")
    assert [w.text for w in merge([Word("5+x", (47, 85, 104, 117), 0.99, "model@2x")], [first], rules)] == ["5+x"]
    apart = Word("5", (113, 84, 118, 116), 1.0, "third@1x")                       # "15 5", with a space between them
    assert [w.text for w in merge([Word("15", (46, 85, 104, 117), 0.99, "model@2x")], [apart], rules)] == ["15", "5"]
    other = Word("6", (103, 84, 108, 116), 1.0, "third@1x")                       # a digit that the word lacks
    assert [w.text for w in merge(lead, [other], rules)] == ["l=5", "6"]


def test_a_word_that_replaces_one_of_the_leaders_takes_its_pieces_along():
    lead = [Word("www", (401, 138, 423, 155), 1.0, "model@2x"), Word("nrk.no/docs/v2", (431, 138, 517, 155), 0.75, "model@2x")]
    whole = Word("www.nrk.no/docs/v2", (398, 136, 515, 158), 0.95, "model@1x")
    assert merge(lead, [whole], Rules()) == [whole]
    lead = [Word("24.5Z", (327, 1480, 389, 1514), 0.8, "model@2x"), Word("7", (382, 1478, 388, 1511), 1.0, "model@2x")]
    amount = Word("24.52", (327, 1480, 389, 1514), 0.99, "model@1x")
    assert merge(lead, [amount], Rules()) == [amount, lead[1]]                   # a 7 isn't a piece of it
    lead = [Word("2", (60, 10, 70, 30), 1.0, "model@2x"), Word("2,50O", (74, 10, 130, 30), 0.7, "model@2x")]
    price = Word("2,500", (58, 9, 131, 31), 0.99, "model@1x")
    assert [w.text for w in merge(lead, [price], Rules())] == ["2", "2,500"]     # a quantity before the price


def test_half_a_number_does_not_take_the_place_of_the_whole():
    whole = Word("-11.8%", (1199, 922, 1257, 950), 0.61, "model@2x")
    one, rest = Word("-1", (1197, 923, 1215, 951), 0.79, "model@1x"), Word("1.8%", (1224, 923, 1257, 951), 0.95, "model@1x")
    assert merge([whole], [one, rest], Rules()) == [replace(whole, confidence=0.79)]
    assert merge([replace(whole, confidence=0.3)], [one, rest], Rules()) == [replace(whole, confidence=0.79)]
    assert merge([whole], [replace(one, box=(1192, 923, 1215, 951)), rest], Rules())[0].text == "-11.8%"     # a few pixels don't matter
    assert merge([whole], [one, replace(rest, text="7.8%")], Rules()) == [whole]       # nor half of another reading
    assert merge([whole], [replace(one, text="-I"), rest], Rules()) == [whole]         # nor if the other half is misread
    assert merge([whole], [replace(one, text="-7"), rest], Rules()) == [whole]         # also as another digit
    short, tail = Word("12", (0, 0, 20, 20), 0.99, "model@1x"), Word("6", (22, 0, 31, 20), 0.6, "model@1x")
    assert merge([Word("125", (0, 0, 32, 20), 0.6, "model@2x")], [short, tail], Rules())[0].text == "125"        # "12" lacks a digit
    glued, mark = Word("1256", (0, 0, 40, 20), 0.7, "model@2x"), Word("8", (32, 0, 39, 20), 0.5, "model@1x")
    assert merge([glued], [Word("125", (0, 0, 30, 20), 0.99, "model@1x"), mark], Rules()) == [glued]   # the price: a footnote's digit stays, unsure
    assert merge([glued], [Word("125", (0, 0, 30, 20), 0.99, "model@1x")], Rules())[0].text == "125"   # without a digit beside it the surer one wins
    sign, amount = Word("-", (1198, 930, 1206, 940), 0.6, "model@1x"), Word("11.8%", (1210, 923, 1257, 951), 0.99, "model@1x")
    assert merge([whole], [sign, amount], Rules())[0].text == "-11.8%"                 # a sign counts too


def test_a_cut_word_does_not_shut_out_better_readings():
    joined = Word("815,884.60", (100, 10, 200, 30), 0.7, "model@2x")                    # two columns, run together
    few, many = Word("8", (100, 10, 108, 30), 0.96, "model@1x"), Word("15,884.60", (117, 10, 200, 30), 0.99, "model@1x")
    out = merge([joined], [few, many], Rules())
    assert out[0].confidence < Rules().unsure
    out = merge(out, [replace(few, confidence=0.99, source="third@1x"), replace(many, source="third@1x")], Rules())
    assert {w.text for w in out} == {"8", "15,884.60"}
    apart = replace(few, box=(95, 10, 103, 30)), replace(many, box=(125, 10, 200, 30))
    assert merge([joined], [*apart], Rules())[0].text == "15,884.60"                   # too wide a gap for one number
    wrong, right = Word("1,234,667I", (0, 0, 100, 20), 0.79, "model@2x"), Word("1,234,567", (0, 0, 90, 20), 0.96, "model@1x")
    assert merge([wrong], [right, Word("I", (94, 0, 98, 20), 0.96, "model@1x")], Rules()) == [right]          # a scrap beside it
    wrong, right = Word("2,50O", (0, 0, 60, 20), 0.7, "model@2x"), Word("2,500", (0, 0, 60, 20), 0.99, "model@1x")
    assert right in merge([wrong], [right, Word("Tota", (0, 14, 45, 34), 0.8, "model@1x")], Rules())           # the next line
    for text, better, speck in (("1,234,667", "1,234,567", "1"), ("1,25O.00", "1,250.00", "."), ("2026-12-3O", "2026-12-30", "-")):
        wrong, right = Word(text, (0, 0, 100, 20), 0.7, "model@2x"), Word(better, (0, 0, 92, 20), 0.99, "model@1x")
        assert merge([wrong], [right, Word(speck, (95, 0, 99, 20), 0.6, "model@1x")], Rules()) == [right]
    wrong, right = Word("12O.50", (0, 0, 60, 20), 0.7, "model@2x"), Word("120.50", (0, 0, 58, 20), 0.99, "model@1x")
    assert right in merge([wrong], [right, Word("50Total", (20, 0, 99, 20), 0.6, "model@1x")], Rules())        # a longer word across it
