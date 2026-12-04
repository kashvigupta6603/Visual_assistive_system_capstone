"""Generates navigation/maps/tiet/hostel_g (A wing, floor 2) and checks it."""
import json, pathlib, math

IN = 0.0254
OUT = pathlib.Path("navigation/maps/tiet/hostel_g")
OUT.mkdir(parents=True, exist_ok=True)
m = lambda inches: round(inches * IN, 2)
LEFT = -1     # y sign for the LEFT wall when walking mirror -> pillars. Flip to +1 if "turn left" is spoken as right.

nodes, edges, tags = [], [], []
pos = {}

def node(id_, name, typ, x_in, y_in, ctx=(), lm=(), acc=True):
    pos[id_] = (x_in, y_in)
    nodes.append({"id": id_, "name": name, "type": typ,
                  "coordinates": {"x": m(x_in), "y": m(y_in)}, "accessible": acc,
                  "context": list(ctx), "landmarks": list(lm)})

def edge(a, b, typ="corridor"):
    (x1, y1), (x2, y2) = pos[a], pos[b]
    d = round(math.hypot(x1 - x2, y1 - y2) * IN, 2)
    edges.append({"source": a, "destination": b, "distance": d,
                  "type": typ, "bidirectional": True})

STAIRS_X = 132
P = [STAIRS_X + 280 + 132 * i for i in range(13)]        # pillars a_p01..a_p13 (x, inches)
ROOM_W = 189                                              # inches per room (from A305 -80 and A309 at pillar 3)

node("a_mirror305", "A-305 Mirror", "corridor", 0, 0,
     ["Mirror on the side wall next to room A-305."], ["Mirror"])
node("a_stairs", "A Wing Staircase", "stairs", STAIRS_X, -LEFT * 99,
     ["The staircase is on your right. Use the handrail."], ["Staircase"], acc=False)
for i, x in enumerate(P, 1):
    node(f"a_p{i:02d}", f"A Wing Pillar {i}", "corridor", x, 0,
         [f"Pillar {i} of the A wing corridor."])
node("a_water_cooler", "Water Cooler", "room", P[3], LEFT * 90,
     ["The water cooler is on your left."], ["Water Cooler"])
node("a_washroom", "A Wing Washroom", "room", P[4], LEFT * 99,
     ["The washroom entrance is on your left, between rooms A-310 and A-311."],
     ["Washroom", "Green dustbin"])

rooms = {}
for n in range(305, 317):
    x = -80 + ROOM_W * (n - 305)
    rid = f"a_{n}"
    rooms[rid] = n
    node(rid, f"Room A-{n}", "room", x, LEFT * 99,
         [f"Room A-{n} is on your left."], [])

# corridor spine
edge("a_mirror305", "a_p01")                     # direct, not via the stairs
edge("a_mirror305", "a_stairs")
edge("a_stairs", "a_p01")
for i in range(1, 13):
    edge(f"a_p{i:02d}", f"a_p{i+1:02d}")
edge("a_p04", "a_water_cooler")
edge("a_p05", "a_washroom")
# rooms hang off the nearest spine node
spine = ["a_mirror305"] + [f"a_p{i:02d}" for i in range(1, 14)]
for rid in rooms:
    near = min(spine, key=lambda s: abs(pos[s][0] - pos[rid][0]))
    edge(near, rid)

tags.append({"id": 101, "node": "a_mirror305", "floor": 2})
tags.append({"id": 102, "node": "a_stairs", "floor": 2})
for i in range(1, 14):
    tags.append({"id": 102 + i, "node": f"a_p{i:02d}", "floor": 2})

aliases = {
    "a_mirror305": ["mirror"],
    "a_stairs": ["stairs", "staircase", "stairs a", "सीढ़ी", "ਪੌੜੀਆਂ"],
    "a_water_cooler": ["water cooler", "cooler", "drinking water", "पानी", "ਪਾਣੀ"],
    "a_washroom": ["washroom", "toilet", "restroom", "bathroom", "वॉशरूम", "ਵਾਸ਼ਰੂਮ"],
}
for rid, n in rooms.items():
    aliases[rid] = [f"room {n}", f"a {n}", f"a-{n}", f"a{n}"]

building = {"building": {
    "id": "hostel_g", "name": "Hostel G", "short_name": "Hostel G", "campus": "TIET",
    "country": "India", "type": "hostel",
    "floors": [{"id": 2, "name": "Second Floor", "file": "floor2.json"}],
    "default_floor": 2, "main_entrance": "a_stairs", "vertical_connections": [],
    "navigation": {"default_algorithm": "dijkstra", "supports_multifloor": False,
                   "supports_rerouting": True, "supports_landmarks": True,
                   "supports_context_messages": True},
    "accessibility": {"wheelchair_accessible": False, "has_elevator": False, "has_stairs": True},
    "metadata": {"version": "0.2.0", "author": "Team 2",
                 "description": "Hostel G floor 2, A wing only. Measurements approximate."}}}

files = {"building.json": building,
         "floor2.json": {"floor": {"id": 2, "name": "Second Floor", "nodes": nodes, "edges": edges}},
         "apriltags.json": {"family": "tag36h11", "tags": tags},
         "aliases.json": {"aliases": aliases}}
for name, data in files.items():
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

ids = {n["id"] for n in nodes}
assert len(ids) == len(nodes)
assert all(e["source"] in ids and e["destination"] in ids for e in edges)
assert len({t["id"] for t in tags}) == len(tags) and all(t["node"] in ids for t in tags)
assert all(a in ids for a in aliases)
print(f"OK: {len(nodes)} nodes, {len(edges)} edges, {len(tags)} tags -> {OUT}")