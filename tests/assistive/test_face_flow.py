from assistive.commands import ParsedCommand
from tests.assistive.conftest import jpeg, tag_image


class FakeFaces:
    available = True
    error = None

    def __init__(self):
        self.enrolling, self.started, self.forgot = False, None, []

    def identify(self, frame):
        return [{"name": "Amrit", "position": "left", "distance": 40.0}]

    def start_enroll(self, n):
        self.started, self.enrolling = n, True
        return True

    def cancel(self): self.enrolling = False
    def feed(self, frame): return None
    def forget(self, n): self.forgot.append(n); return True
    def forget_all(self): return 2


def llm_cmd(system, d):
    return system._dispatch_llm(d, ParsedCommand("unknown", "x"))


def test_who_is_this_uses_the_camera_frame(system):
    system.faces = FakeFaces()
    system.process_frame(jpeg(tag_image(3)))
    r = system.handle_command("ਇਹ ਕੌਣ ਹੈ")
    assert "Amrit" in r["message"] and "can be wrong" in r["message"]


def test_remember_needs_consent_then_starts(system):
    system.faces = FakeFaces()
    r = llm_cmd(system, {"intent": "remember_face", "person": "Amrit"})
    assert r.needs_clarification and "aware" in r.message and system.faces.started is None
    system.handle_command("yes")
    assert system.faces.started == "Amrit"


def test_no_to_consent_saves_nothing(system):
    system.faces = FakeFaces()
    llm_cmd(system, {"intent": "remember_face", "person": "Amrit"})
    system.handle_command("no")
    assert system.faces.started is None and system._pending_enroll is None


def test_forget_one_and_everyone(system):
    system.faces = FakeFaces()
    assert "deleted the saved face of Amrit" in llm_cmd(system, {"intent": "forget_face", "person": "Amrit"}).message
    assert "all saved faces" in llm_cmd(system, {"intent": "forget_face", "person": "everyone"}).message
    assert not llm_cmd(system, {"intent": "forget_face", "person": None}).ok

def test_relationship_word_is_not_a_name(system):
    system.faces = FakeFaces()
    r = llm_cmd(system, {"intent": "remember_face", "person": "ਦੋਸਤ"})
    assert not r.ok and "name" in r.message.lower() and system._pending_enroll is None    