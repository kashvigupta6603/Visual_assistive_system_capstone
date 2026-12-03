from assistive.conversation import ConversationMemory

def test_slots_expire_and_context_text():
    t = [0.0]
    m = ConversationMemory(clock=lambda: t[0])
    m.add_turn("who is that", "face", "Gurjot", "en", {"person": "Gurjot"})
    assert m.slot("person") == "Gurjot"
    assert "person=Gurjot" in m.context_for_llm()
    t[0] = 200
    assert m.slot("person") is None

def test_max_turns_and_clear():
    m = ConversationMemory(max_turns=3)
    for i in range(5):
        m.add_turn(f"u{i}", "x", "r")
    assert len(m.recent(10)) == 3
    m.clear()
    assert m.context_for_llm() == ""