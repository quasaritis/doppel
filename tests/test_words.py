import pytest

from doppel import listen, words


def heard(text, gap=0.3):
    return [(w, i * gap, i * gap + gap * 0.9) for i, w in enumerate(text.split())]


@pytest.mark.parametrize(
    "token, spoken",
    [
        ("₹1,299", "one thousand two hundred ninety nine rupees"),
        ("₹1,50,000.", "one lakh fifty thousand rupees."),
        ("$20", "twenty dollars"),
        ("50%", "fifty percent"),
        ("2026,", "twenty twenty six,"),
        ("3.5", "three point five"),
        ("2nd", "second"),
        ("21st", "twenty first"),
        ("4K", "four K"),
        ("10k", "ten thousand"),
        ("B2B", "B2B"),
    ],
)
def test_numbers_are_spelled_out(token, spoken):
    assert words.say(token) == spoken


def test_script_is_cleaned():
    assert (
        words.clean("Hey 👋 so **this** isn't me — wow! See https://x.com #ai [smiles]")
        == "Hey so this isn't me, wow! See."
    )


def test_script_is_cut_into_whole_sentences():
    lines = words.cut(
        "Hello there. This is my first video and I made it at home.\nIt took ten minutes to make the whole thing. So, be honest. Did you notice?"
    )
    assert [x.text for x in lines] == [
        "Hello there. This is my first video and I made it at home.",
        "It took ten minutes to make the whole thing. So, be honest.",
        "Did you notice?",
    ] or all(x.text[-1] in ".?!" for x in lines)
    assert [x.text for x in words.cut("So, be honest. Did you notice?")] == ["So, be honest. Did you notice?"]
    assert all(x.seconds <= 9 for x in lines)


def test_long_sentences_are_split_for_short_shots():
    lines = words.cut(
        "I made this whole thing on my old laptop at home, without a graphics card, and it only took about ten minutes from start to finish.",
        longest=5.5,
    )
    assert len(lines) > 1 and max(x.seconds for x in lines) <= 6.5


def test_captions_keep_the_written_form():
    line = words.cut("It costs ₹1,299 today.")[0]
    assert line.show[2] == "₹1,299" and "rupees" in line.text
    assert {i for i in line.owner} == {0, 1, 2, 3} and line.owner.count(2) == 7


@pytest.mark.parametrize(
    "script, said",
    [
        ("for about twenty seconds, anyone can", "For about 20 seconds any one can"),
        ("Snapseed is an app", "snap seed is an app"),
        ("It costs ₹1,299", "it costs one thousand two hundred and ninety nine rupees"),
    ],
)
def test_the_same_words_written_differently_pass(script, said):
    assert words.compare(words.cut(script)[0].text, heard(said)).faults == 0


@pytest.mark.parametrize(
    "script, said, wrong, extra, tail",
    [
        ("So this isn't really me.", "So this isn't truly me", ["really"], [], False),
        ("Someone uploaded a short clip today.", "If someone uploaded a short clip today", [], ["if"], True),
        (
            "Someone typed a few lines and pressed one button.",
            "Someone typed a few lines and pressed one buh",
            ["button"],
            [],
            False,
        ),
        ("Every word was checked.", "", ["every", "word", "was", "checked"], [], False),
    ],
)
def test_real_mistakes_are_caught(script, said, wrong, extra, tail):
    c = words.compare(script, heard(said))
    assert (c.wrong, c.extra, c.tail) == (wrong, extra, tail)


def test_prices_heard_in_pieces_are_put_back_together():
    pieces = [
        ("It", 0, 0.1),
        ("costs", 0.1, 0.4),
        ("1", 0.4, 0.6),
        (",299", 0.6, 1.4),
        ("rupees", 1.4, 1.8),
        ("or", 1.8, 2.0),
        ("50", 2.0, 2.4),
        ("%", 2.4, 2.8),
    ]
    heard_whole = listen.whole(pieces)
    assert [w for w, _, _ in heard_whole] == ["It", "costs", "1,299", "rupees", "or", "50%"]
    assert words.compare(words.cut("It costs ₹1,299 or 50%")[0].text, heard_whole).faults == 0


def test_every_word_gets_a_time():
    c = words.compare("one two three four", [("one", 0.0, 0.3), ("three", 0.8, 1.0), ("four", 1.0, 1.3)])
    assert c.wrong == ["two"] and len(c.times) == 4
    assert c.times[1][0] >= c.times[0][1] and c.times[1][1] <= c.times[2][0] + 1e-6
