from types import SimpleNamespace as N
from navigation.guidance.corridor_text import corridor_text

def nd(i, x, y=0, name=None):
    return N(id=i, x=x, y=y, floor=2, name=name or i)

p3, p4, p5, p6 = nd("a_p03", 17.2), nd("a_p04", 20.5), nd("a_p05", 23.9), nd("a_p06", 27.2)
wash = nd("a_washroom", 23.9, -2.51, "A Wing Washroom")
cool = nd("a_water_cooler", 20.5, -2.29, "Water Cooler")

def test_fresh_scan_destination_ahead_is_plain():
    t = corridor_text(None, p4, p5, 3.4)
    assert t.startswith("Walk straight") and "turn" not in t.lower()

def test_fresh_scan_destination_behind_says_turn_around():
    assert "Turn around" in corridor_text(None, p6, p5, 3.4)

def test_left_when_walking_to_far_end():
    assert "Turn left" in corridor_text(p4, p5, wash, 2.5)

def test_flips_when_walking_back():
    assert "Turn right" in corridor_text(p5, p4, cool, 2.3)

def test_continue_straight():
    assert corridor_text(p3, p4, p5, 3.4).startswith("Walk straight")