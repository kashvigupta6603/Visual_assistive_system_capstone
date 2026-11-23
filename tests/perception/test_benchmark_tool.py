import csv
import types

import cv2
import numpy as np

from src.perception.fake import FakePipeline
from tools.benchmark_perception import run, score


def test_run_then_score_roundtrip(tmp_path, capsys):
    imgs = tmp_path / "imgs"; imgs.mkdir()
    for i in range(3):
        cv2.imwrite(str(imgs / f"p{i}.jpg"), np.full((240, 320, 3), 100 + i, np.uint8))
    out = tmp_path / "out"
    run(types.SimpleNamespace(images=str(imgs), out=str(out), conf=0.4), pipeline=FakePipeline())
    rows = list(csv.reader(open(out / "review.csv")))
    assert rows[0][-1] == "correct" and len(rows) == 1 + 3 * 2          # fake gives 2 detections per image
    assert (out / "annotated" / "p0.jpg").exists()

    body = rows[1:]
    for r in body:
        r[-1] = "1" if r[2] == "person" else "0"                         # all persons right, all chairs wrong
    csv.writer(open(out / "review.csv", "w", newline="")).writerows([rows[0]] + body)
    open(out / "missed.csv", "a").write("p0.jpg,person,1\n")
    res = score(types.SimpleNamespace(out=str(out)))
    assert res["tp"] == {"person": 3} and res["fp"] == {"chair": 3} and res["missed"] == {"person": 1}
    text = capsys.readouterr().out
    assert "overall precision: 50.0%" in text and "75%" in text           # person recall 3/(3+1)
