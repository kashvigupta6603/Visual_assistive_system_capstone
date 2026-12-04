"""Blind-friendly wording for the straight Hostel G corridor. Deterministic.
A tag is readable only from one side, so a fresh scan means the user faces FACING_AT_TAG."""
STEP_M = 0.7
PREFIXES = ("a_",)
FACING_AT_TAG = 1      # +1: user faces the far end when a tag is read; -1: faces the mirror end


def _applies(a, b):
    return a.id.startswith(PREFIXES) and b.id.startswith(PREFIXES) and a.floor == b.floor


def _axis(a, b):
    dx, dy = b.x - a.x, b.y - a.y
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else -1
    return 0


def corridor_text(prev, cur, nxt, distance):
    if nxt is None or not _applies(cur, nxt):
        return None
    m = max(1, round(distance))
    s = max(1, round(distance / STEP_M))
    walk = f"{m} meters, about {s} steps"
    h = _axis(prev, cur) if prev is not None and _applies(prev, cur) else 0
    if h == 0:
        h = FACING_AT_TAG
    ax = _axis(cur, nxt)

    if ax != 0:
        if h == ax:
            return f"Walk straight for {walk}."
        end = "the mirror end" if ax < 0 else "the far end"
        return f"Turn around and walk back toward {end} for {walk}."

    left = (nxt.y - cur.y < 0) == (h > 0)
    return f"Turn {'left' if left else 'right'} and walk {walk} to {nxt.name}."