from types import SimpleNamespace as N

from assistive.ocr_match import match_places

NODES = [N(id="lab3", name="Computer Lab 3", aliases=["lab three"]), N(id="lab2", name="Computer Lab 2", aliases=[]),
         N(id="hod", name="HOD Office", aliases=[]), N(id="rec", name="Reception", aliases=[]),
         N(id="lift", name="Lift", aliases=[])]


def ids(text):
    return [n.id for n in match_places(text, NODES)]


def test_door_plate_matches_full_name_with_number():
    assert ids("LAB 3") == ["lab3"]
    assert ids("LAB 2") == ["lab2"]


def test_numbers_must_agree_and_unknown_room_matches_nothing():
    assert ids("LAB 5") == []
    assert ids("Computer Lab 3") == ["lab3"]


def test_single_word_or_generic_text_does_not_match():
    assert ids("OFFICE") == [] and ids("LAB") == [] and ids("Welcome to the department") == []


def test_full_name_and_ocr_typo():
    assert ids("HOD OFFICE") == ["hod"]
    assert ids("RECEPTlON") == ["rec"]


def test_lines_joined_by_bars_are_matched_separately():
    assert set(ids("Silence please | LAB 3 | Exit")) == {"lab3"}