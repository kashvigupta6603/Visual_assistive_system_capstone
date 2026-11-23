from navigation.destinations import normalize

def test_gurmukhi_not_shredded():
    assert normalize("ਲੈਬ") == "ਲੈਬ"

def test_devanagari_not_shredded():
    assert normalize("वापस") == "वापस"

def test_punctuation_and_case():
    assert normalize("  Lab-3!  ") == "lab 3"

def test_empty():
    assert normalize(None) == ""