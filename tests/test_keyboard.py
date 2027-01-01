import numpy as np
import pytest

from neuromirror.keyboard import (DELETE, LAYOUTS, PHRASES, SPACE, TypingTask, characters_per_minute, check_typing,
                                  clean_phrase, key_grid, phrase_order)
from neuromirror.simulator import START, Calibration, Session, Timeline, rebuild
from neuromirror.tasks import bitrate
from test_closed_loop import tuned_encoder


@pytest.fixture(scope="module")
def calibration():
    return Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)


def task(*phrases, layout="qwerty", **options):
    return TypingTask(phrases, layout, **options)


def press(t, label, steps=None):
    at = t.targets[t.labels.index(label)]
    for _ in range(t.hold_steps if steps is None else steps):
        out = t.step(at)
    return out


def leave(t):
    t.step(np.array([0.0, 0.0001]))


def write(t, *labels):
    for label in labels:
        leave(t)
        press(t, label)


def test_every_layout_has_each_letter_once_and_fits_the_workspace():
    for layout in LAYOUTS:
        labels, centers, halves, size = key_grid(layout)
        letters = [x for x in labels if x not in (SPACE, DELETE)]
        assert sorted(letters) == list("abcdefghijklmnopqrstuvwxyz")
        assert labels.count(SPACE) == labels.count(DELETE) == (2 if layout == "opti-ii" else 1)
        assert np.all(centers - halves >= [-0.06 - 1e-12, 0.0 - 1e-12]) and np.all(centers + halves <= [0.06 + 1e-12, 0.12 + 1e-12])
        for i in range(len(labels)):
            for j in range(i):
                gap = np.abs(centers[i] - centers[j]) - halves[i] - halves[j]
                assert gap.max() > -1e-9
    assert key_grid("qwerty")[3] == pytest.approx(0.012) and key_grid("opti-ii")[3] == pytest.approx(0.02)
    assert key_grid("opti-ii", 0.012)[3] == 0.012


def test_the_keys_are_where_they_are_on_the_real_keyboards():
    at = lambda layout: dict(zip(*key_grid(layout)[:2]))
    q = at("qwerty")
    assert q["q"][0] < q["w"][0] < q["p"][0] and q["q"][1] == q["p"][1] > q["a"][1] > q["z"][1] > q[SPACE][1]
    assert q["a"][0] - q["q"][0] == pytest.approx(0.006) and q["z"][0] - q["q"][0] == pytest.approx(0.018)
    assert q[SPACE][0] < q[DELETE][0]
    labels, centers, _, _ = key_grid("opti-ii")
    rows = [[labels[i] for i in range(r * 6, r * 6 + 6)] for r in range(5)]
    assert rows == [list("qkcgvj"), [DELETE, "s", "i", "n", "d", SPACE], list("wtheam"),
                    [SPACE, "u", "o", "r", "l", DELETE], list("zbfypx")]
    assert centers[0][1] > centers[29][1]


def test_a_key_is_pressed_after_an_unbroken_hold():
    t = task("hi")
    h = t.targets[t.labels.index("h")]
    for _ in range(21):
        assert t.step(h) is None
    t.step(np.array([0.05, 0.005]))
    for _ in range(21):
        assert t.step(h) is None
    assert t.progress == pytest.approx(21 / 22)
    assert t.step(h) == t.labels.index("h") and t.typed == "h" and t.wanted == "i"


def test_staying_on_a_key_repeats_it_only_after_the_longer_wait():
    t = task("hello")
    write(t, "h", "e", "l")
    at = t.targets[t.labels.index("l")]
    assert t.wanted == "l" and t.labels[t.target_index] == "l"
    for _ in range(49):
        assert t.step(at) is None
    t.step(at)
    assert t.typed == "hell" and t.wanted == "o"
    quick = task("hello", repeat=0.1)
    press(quick, "h", 22 + 5)
    assert quick.typed == "hh"


def test_a_wrong_key_asks_for_delete_until_the_text_is_right_again():
    t = task("cat", "dog")
    write(t, "c", "x", "y")
    assert t.typed == "cxy" and t.errors == 2 and t.wanted == DELETE and t.labels[t.target_index] == DELETE
    write(t, DELETE)
    assert t.typed == "cx" and t.errors == 1 and t.wanted == DELETE
    write(t, DELETE, "a", "t")
    assert t.index == 1 and t.typed == "" and t.phrase == "dog" and t.wanted == "d"
    s = t.score()
    assert (s["selections"], s["deletes"], s["correct"], s["wrong"], s["phrases"]) == (7, 2, 5, 2, 1)
    assert s["characters per minute"] == pytest.approx(60 * 3 / (t.steps * 0.02))


def test_delete_on_an_empty_line_is_a_wrong_press_that_costs_time():
    t = task("a")
    write(t, DELETE)
    assert t.typed == "" and t.wanted == "a" and t.score()["wrong"] == 1
    assert t.score()["characters per minute"] == 0.0


def test_either_of_two_space_keys_counts_and_the_nearer_one_is_the_target():
    t = task("a b", layout="opti-ii")
    spaces = [i for i, label in enumerate(t.labels) if label == SPACE]
    write(t, "a")
    near = min(spaces, key=lambda i: np.hypot(*(t.targets[i] - t.targets[t.labels.index("a")])))
    assert t.target_index == near
    other = next(i for i in spaces if i != near)
    leave(t)
    for _ in range(22):
        t.step(t.targets[other])
    assert t.typed == "a " and t.trials[-1]["selected"] == t.trials[-1]["target"] == other


def test_after_the_other_delete_key_the_next_delete_is_the_one_under_the_cursor():
    t = task("a", layout="opti-ii")
    write(t, "x", "y")
    first = t.target_index
    other = next(i for i, label in enumerate(t.labels) if label == DELETE and i != first)
    leave(t)
    for _ in range(22):
        t.step(t.targets[other])
    assert t.typed == "x" and t.wanted == DELETE and t.target_index == other


def test_after_the_last_phrase_nothing_more_is_typed():
    t = task("hi")
    write(t, "h", "i")
    assert t.done and t.trials[1]["steps"] == 23
    write(t, "a")
    assert len(t.trials) == 2 and t.typed == "" and t.held == 0


def test_bits_per_second_counts_the_different_keys_not_the_copies(calibration):
    session = Session(calibration, typing={"layout": "opti-ii", "phrase": "hi"})
    for _ in range(9000):
        frame = session.step()
    score = frame["score"]
    assert score["correct"] > score["wrong"]
    assert score["bits_per_second"] == bitrate(28, score["correct"], score["wrong"], session.steps * 0.02)


def test_a_session_uses_its_hold_and_repeat_and_scores_the_last_minute(calibration):
    session = Session(calibration, typing={"layout": "opti-ii", "hold": 0.3, "repeat": 0.9})
    assert (session.task.hold_steps, session.task.repeat_steps) == (15, 45)
    for _ in range(3000):
        frame = session.step()
    assert session.task.deletes > 0
    assert frame["score"]["recent_characters_per_minute"] == frame["score"]["characters_per_minute"]


def test_the_score_is_the_published_formula():
    assert characters_per_minute(50, 10, 60) == 30 and characters_per_minute(10, 8, 60) == 0
    assert characters_per_minute(5, 0, 0) == 0.0


def test_phrases_are_cleaned_or_refused():
    assert clean_phrase("  Hello   World ") == "hello world"
    for bad in ("", "   ", "a1", "don't", "é", "a" * 81, None, 5, ["a"]):
        with pytest.raises(ValueError):
            clean_phrase(bad)
    for bad in ([], "qwerty", {"layout": "dvorak"}, {"layout": ["qwerty"]}, {"speed": 1}, {"hold": 0}, {"hold": True},
                {"repeat": float("nan")}, {"phrase": "1"}):
        with pytest.raises(ValueError):
            check_typing(bad)
    assert check_typing({"phrase": "Hi"}) == {"layout": "qwerty", "phrase": "hi", "hold": 0.44, "repeat": 1.0}
    assert all(clean_phrase(p) == p for p in PHRASES)


def test_phrases_come_in_a_seeded_order_without_back_to_back_repeats():
    order = phrase_order(3, 700)
    assert order == phrase_order(3, 700) != phrase_order(4, 700)
    assert all(a != b for a, b in zip(order, order[1:])) and {order.count(p) for p in PHRASES} == {100}


def test_a_simulated_user_types_and_fixes_its_mistakes(calibration):
    session = Session(calibration, typing={"layout": "opti-ii", "phrase": "the cat sat"})
    frames = [session.step() for _ in range(15000)]
    s = session.task.score()
    assert s["phrases"] >= 1 and s["characters per minute"] > 5
    assert frames[-1]["score"]["characters_per_minute"] == s["characters per minute"]
    typed = ""
    for f in frames:
        key = f["typing"]["pressed"]
        if key is None:
            assert f["outcome"] is None
            continue
        typed = typed[:-1] if key == DELETE else typed + (" " if key == SPACE else key)
        typed = "" if typed == "the cat sat" else typed
        assert f["typing"]["typed"] == typed
        assert f["outcome"] == ("correct" if f["ended"] == session.task.labels.index(key) or
                                session.task.labels[f["ended"]] == key else "wrong")
    assert any(f["typing"]["wanted"] == DELETE for f in frames)


def test_typing_sessions_rebuild_and_rewind_exactly(calibration):
    setup = {"layout": "qwerty"}
    timeline = Timeline(Session(calibration, typing=setup), every=100)
    frames = []
    for k in range(700):
        if k == 150:
            timeline.command({"type": "fault", "id": "missed-spikes", "on": True, "strength": 0.2})
        frames.append(timeline.step())
    assert timeline.frames(250, 700) == frames[250:]
    timeline.rewind(333)
    assert timeline.step() == frames[333]
    session = rebuild(calibration, "wiener", False, timeline.session.commands, 334, typing=setup)
    assert session.step() == frames[334]


def test_the_key_under_the_starting_cursor_waits_longer_and_then_works():
    t = task("hi", layout="opti-ii")
    under = t.labels[t.cell]
    assert under in "he"
    pressed = [t.step(np.array(START)) for _ in range(50)]
    assert pressed[:49] == [None] * 49 and t.labels[pressed[49]] == under


def test_a_person_can_type(calibration):
    session = Session(calibration, driver="human", typing={"phrase": "to be", "layout": "opti-ii"})
    task = session.task
    for _ in range(12000):
        gap = task.target - session.loop.cursor
        away = np.hypot(*gap)
        move = gap / max(away, 1e-9) * min(0.3, 6 * away) * 0.02
        session.command({"type": "hand", "move": [float(move[0]), float(move[1])]})
        frame = session.step()
    assert frame["driver"] == "human" and frame["typing"]["phrases"] >= 1 and frame["belief"] is None
    assert frame["score"]["characters_per_minute"] > 5


def test_a_grid_session_has_no_typing(calibration):
    frame = Session(calibration).step()
    assert "typing" not in frame and "characters_per_minute" not in frame["score"]
    assert np.allclose(Session(calibration).loop.cursor, START)


def test_a_cursor_pushed_against_the_edge_still_presses_the_edge_key():
    t = task("pa")
    assert t.labels[t.locate(np.array([0.06, t.targets[t.labels.index("p")][1]]))] == "p"
    assert t.locate(np.array([0.0, 0.119])) is None and t.locate(np.array([np.nan, 0.0])) is None
