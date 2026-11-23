"""
Generate printable tag36h11 AprilTags for every tag in apriltags.json.

    python tools/make_tags.py            # writes tags/tag_<id>.png + tags/sheet.png

Print at a known size (e.g. 15 cm black square) on matte paper and stick each
tag at about eye / camera height next to the place it names.  The white border
is part of the tag - do not crop it.  Label printed under each tag is for
humans only.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAGS = ROOT / "navigation/maps/tiet/csed/apriltags.json"
OUT = ROOT / "tags"
SIZE, BORDER, LABEL_H = 600, 120, 90


def make(tag_id: int, label: str) -> np.ndarray:
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(ad, tag_id, SIZE)
    img = np.full((SIZE + 2 * BORDER + LABEL_H, SIZE + 2 * BORDER), 255, np.uint8)
    img[BORDER:BORDER + SIZE, BORDER:BORDER + SIZE] = tag
    text = f"{tag_id}  {label}"
    cv2.putText(img, text, (BORDER, SIZE + BORDER + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)
    return img


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tags = json.loads(TAGS.read_text())["tags"]
    imgs = []
    for t in tags:
        img = make(t["id"], f'{t["node"]} (floor {t["floor"]})')
        cv2.imwrite(str(OUT / f'tag_{t["id"]:02d}.png'), img)
        imgs.append(cv2.resize(img, (300, int(300 * img.shape[0] / img.shape[1]))))
    cols = 5
    rows = [np.hstack(imgs[i:i + cols] + [np.full_like(imgs[0], 255)] * (cols - len(imgs[i:i + cols])))
            for i in range(0, len(imgs), cols)]
    cv2.imwrite(str(OUT / "sheet.png"), np.vstack(rows))
    print(f"wrote {len(tags)} tags + sheet.png to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
