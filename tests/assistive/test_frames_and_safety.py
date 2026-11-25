"""Frame pipeline: real AprilTag images, bad input, perception + safety."""
import numpy as np
import pytest

from assistive.config import AssistiveConfig
from assistive.contracts import Detection
from assistive.service import AssistiveSystem, FrameError
from tests.assistive.conftest import FakeClock, FakePerception, jpeg, tag_image


def test_real_tag_image_localizes_through_jpeg(system):
    r = system.process_frame(jpeg(tag_image(3)))
    assert r["tags"][0]["tag_id"] == 3 and r["tags"][0]["known"]
    assert r["localization"]["node"]["id"] == "corridor"
    assert r["localization"]["source"] == "camera" and not r["localization"]["simulated"]
    assert 0 <= r["tags"][0]["center"][0] <= 1
    assert r["perception"]["available"] is False


def test_pending_destination_starts_from_camera_tag(system):
    system.handle_command("take me to lab 2")
    r = system.process_frame(jpeg(tag_image(3)))
    assert system.state()["navigation"]["state"] == "navigating"
    assert any("Route to Computer Lab 2" in e["text"] for e in r["events"])


def test_unregistered_tag_is_ignored_and_reported(system):
    r = system.process_frame(jpeg(tag_image(99)))
    assert r["unknown_tags"] == [99]
    assert r["localization"]["state"] == "none"


def test_undecodable_frame_raises(system):
    with pytest.raises(FrameError):
        system.process_frame(b"not an image")
    with pytest.raises(FrameError):
        system.process_frame(b"")


def test_dark_frame_warns_once_and_only_without_tag(system):
    dark = np.full((480, 640, 3), 8, np.uint8)
    r = system.process_frame(jpeg(dark))
    assert r["quality"]["low_light"] and r["warnings"][0]["code"] == "low_light"
    assert system.process_frame(jpeg(dark))["warnings"] == []      # cooldown
    # a visible tag in a dim frame is not worth a warning
    dim_tag = (tag_image(3) * 0.2).astype(np.uint8)
    assert system.process_frame(jpeg(dim_tag))["warnings"] == []


def make_system(dets):
    cfg = AssistiveConfig(); cfg.mode = "lite"
    clock = FakeClock()
    return AssistiveSystem(cfg, perception=FakePerception(dets), clock=clock), clock


def det(label="chair", pos="center", dist="very close", h=0.6, conf=0.9):
    return Detection(label, conf, [0.3, 0.2, 0.6, 0.2 + h], pos, dist)


def test_first_fresh_frame_gives_caution_not_stop():
    """One frame can be a flicker, so the first warning is a caution."""
    s, clock = make_system([det()])
    r = s.process_frame(jpeg(tag_image(3)))
    w = r["warnings"]
    assert w and w[0]["code"] == "risk_caution" and not w[0]["urgent"]
    assert "chair" in w[0]["text"] and "very close" in w[0]["text"] and "ahead" in w[0]["text"]
    assert not any("clear" in x["text"].lower() for x in w)


def test_stop_on_second_fresh_frame():
    s, clock = make_system([det()])
    s.process_frame(jpeg(tag_image(3)))
    clock.advance(1); s._perception_at = -1e9
    w = s.process_frame(jpeg(tag_image(3)))["warnings"]
    assert w and w[0]["code"] == "risk_stop" and w[0]["urgent"]


def test_close_object_gives_caution():
    s, _ = make_system([det(dist="close")])
    w = s.process_frame(jpeg(tag_image(3)))["warnings"]
    assert w and w[0]["code"] == "risk_caution"


@pytest.mark.parametrize("d", [
    det(h=0.1), det(conf=0.2), det(label="book"), det(dist="far"),
])
def test_no_warning_when_evidence_is_weak(d):
    s, _ = make_system([d])
    assert s.process_frame(jpeg(tag_image(3)))["warnings"] == []


def test_warning_cooldown_then_repeat():
    s, clock = make_system([det()])
    s.process_frame(jpeg(tag_image(3)))                     # caution
    clock.advance(1); s._perception_at = -1e9
    s.process_frame(jpeg(tag_image(3)))                     # stop spoken
    clock.advance(1); s._perception_at = -1e9
    assert s.process_frame(jpeg(tag_image(3)))["warnings"] == []   # cooldown
    clock.advance(6); s._perception_at = -1e9
    assert s.process_frame(jpeg(tag_image(3)))["warnings"] != []   # repeats


def test_perception_is_rate_limited_and_stale_results_not_presented_as_fresh():
    s, clock = make_system([det(dist="far")])
    p = s.perception
    s.process_frame(jpeg(tag_image(3)))
    r = s.process_frame(jpeg(tag_image(3)))
    assert p.calls == 1 and r["perception"]["fresh"] is False
    clock.advance(1)
    assert s.process_frame(jpeg(tag_image(3)))["perception"]["fresh"] is True
    assert p.calls == 2
    clock.advance(10)
    s.perception.available = False
    assert s.process_frame(jpeg(tag_image(3)))["detections"] == []


def test_scene_query_uses_latest_detections():
    s, clock = make_system([det(label="chair", pos="left", dist="close")])
    s.process_frame(jpeg(tag_image(3)))
    assert "chair on the left" in s.handle_command("is there a chair")["message"]
    assert "cannot see a table" in s.handle_command("is there a table")["message"]
    clock.advance(30)
    assert "no recent camera image" in s.handle_command("what is around me")["message"].lower()


def test_concurrent_frames_are_safe(system):
    """Flask is threaded: the tag detector must survive parallel requests."""
    import threading
    errors, imgs = [], [jpeg(tag_image(t)) for t in (1, 2, 3, 6)]

    def worker(k):
        try:
            for i in range(15):
                r = system.process_frame(imgs[(k + i) % 4])
                assert r["ok"] and r["tags"]
        except Exception as exc:                      # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert not errors, errors