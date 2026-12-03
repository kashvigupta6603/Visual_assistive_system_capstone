import numpy as np

from assistive.ocr_match import suggest_for_unclear
from src.vqa.ocr_enhance import UNCLEAR, correct_word, read_enhanced, set_vocab

IMG = np.zeros((100, 200, 3), np.uint8)


def box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class FakeReader:
    def __init__(self, first, later=None):
        self.first, self.later, self.calls = first, list(later or []), 0

    def readtext(self, img, **kw):
        self.calls += 1
        return self.first if self.calls == 1 else (self.later.pop(0) if self.later else [])


def texts(reader, **kw):
    return [l["text"] for l in read_enhanced(reader, IMG, second_pass=kw.pop("second_pass", False), **kw)]


def test_unreadable_middle_word_becomes_unclear_not_nonsense():
    r = FakeReader([(box(0, 100, 200, 140), "COMPUTER", 0.9), (box(230, 100, 300, 140), "Lxb#", 0.1),
                    (box(330, 100, 360, 140), "3", 0.9)])
    assert texts(r) == ["COMPUTER [unclear] 3"]


def test_edge_junk_is_dropped_and_lines_come_in_reading_order():
    r = FakeReader([(box(0, 300, 100, 340), "EXIT", 0.9), (box(0, 100, 100, 140), "LAB", 0.9),
                    (box(120, 100, 150, 140), "3", 0.9), (box(200, 100, 230, 140), "~~", 0.2)])
    assert texts(r) == ["LAB 3", "EXIT"]


def test_known_sign_word_is_corrected_numbers_never_touched():
    set_vocab(["reception"])
    r = FakeReader([(box(0, 100, 200, 140), "RECEPTlON", 0.4), (box(220, 100, 260, 140), "8", 0.4)])
    assert texts(r) == ["RECEPTION"]                       # weak trailing "8" is dropped, never "fixed"
    assert correct_word("L4B2", 0.3, {"reception"}) == ("L4B2", False)
    assert correct_word("8", 0.3, {"reception"}) == ("8", False)


def test_second_pass_rereads_small_weak_word():
    r = FakeReader([(box(10, 10, 60, 30), "L4B", 0.3)], later=[[(box(0, 0, 30, 10), "LAB", 0.9)]])
    out = read_enhanced(r, IMG, second_pass=True)
    assert [l["text"] for l in out] == ["LAB"] and r.calls == 2


def test_suggestion_only_when_exactly_one_known_phrase_fits():
    ph = ["Computer Lab 3", "Computer Lab 2", "HOD Office"]
    assert suggest_for_unclear(f"COMPUTER {UNCLEAR} 3", ph) == "Computer Lab 3"
    assert suggest_for_unclear(f"COMPUTER {UNCLEAR}", ph) is None            # word count differs
    assert suggest_for_unclear(f"COMPUTER LAB {UNCLEAR}", ph) is None        # never guess a number
    assert suggest_for_unclear(f"COMPUTER {UNCLEAR} 9", ph) is None          # no phrase has 9
    assert suggest_for_unclear(f"{UNCLEAR} {UNCLEAR} 3", ph) is None