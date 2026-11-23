import io

from tests.assistive.conftest import jpeg, tag_image


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Indoor Guide" in r.data


def test_frame_multipart_and_raw_and_errors(client):
    img = jpeg(tag_image(2))
    r = client.post("/frame", data={"frame": (io.BytesIO(img), "f.jpg")})
    assert r.status_code == 200 and r.json["localization"]["node"]["id"] == "reception"
    assert client.post("/frame", data=img, content_type="image/jpeg").status_code == 200
    bad = client.post("/frame", data={"frame": (io.BytesIO(b"junk"), "f.jpg")})
    assert bad.status_code == 400 and bad.json["error"] == "invalid_frame"
    assert client.post("/frame").status_code == 400


def test_state_map_destinations(client):
    s = client.get("/api/state").json
    assert s["mode"] == "lite" and s["navigation"]["state"] == "idle"
    assert not s["capabilities"]["object_detection"]["ok"]
    m = client.get("/api/map").json
    assert [f["floor"] for f in m["floors"]] == [0, 1] and len(m["tags"]) == 20
    d = client.get("/api/destinations").json["destinations"]
    assert any(x["node_id"] == "lab3" for x in d)


def test_command_flow_and_events_since(client):
    client.post("/api/simulate/tag", json={"tag_id": 1})
    r = client.post("/api/command", json={"text": "take me to reception"}).json
    assert r["ok"] and r["events"]
    since = r["last_seq"]
    client.post("/api/simulate/tag", json={"tag_id": 2})
    ev = client.get(f"/api/events?since={since}").json
    assert any("arrived at Reception" in e["text"] for e in ev["events"])
    assert client.get("/api/events?since=abc").status_code == 200


def test_navigate_by_node_and_validation(client):
    client.post("/api/simulate/tag", json={"tag_id": 1})
    assert client.post("/api/navigate", json={"node_id": "lab1"}).json["ok"]
    assert client.post("/api/navigate", json={"node_id": "nope"}).json["ok"] is False
    assert client.post("/api/navigate", json={}).status_code == 400
    assert client.post("/api/command", json={"text": "  "}).status_code == 400
    assert client.post("/api/simulate/tag", json={"tag_id": "x"}).status_code == 400
    assert client.post("/api/simulate/tag", json={"tag_id": 999}).status_code == 400


def test_stop_repeat_reset(client):
    client.post("/api/simulate/tag", json={"tag_id": 1})
    client.post("/api/navigate", json={"node_id": "lab1"})
    assert "Route" in client.post("/api/repeat").json["message"] or client.post("/api/repeat").json["ok"]
    assert client.post("/api/stop").json["message"] == "Navigation stopped."
    assert client.post("/api/reset").json["localization"]["state"] == "none"


def test_voice_unavailable_is_explicit_503(client):
    r = client.post("/api/voice", data=b"\x00\x01" * 8000, content_type="application/octet-stream")
    assert r.status_code == 503 and r.json["intent"] == "voice_unavailable"
    assert client.post("/api/voice").status_code == 400
    assert client.post("/api/voice", data=b"\x00" * (16000 * 2 * 21)).status_code == 400


def test_team1_compat_endpoints(client):
    assert client.get("/status").json["status"] == "ok"
    assert client.get("/output.jpg").status_code == 204
    client.post("/frame", data=jpeg(tag_image(3)), content_type="image/jpeg")
    r = client.get("/output.jpg")
    assert r.status_code == 200 and r.data[:2] == b"\xff\xd8"
