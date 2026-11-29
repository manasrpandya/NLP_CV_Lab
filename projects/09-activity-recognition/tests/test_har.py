from pathlib import Path

import numpy as np
import pytest
import torch
from har.constants import dim, labels
from har.data import manifest, midpoint
from har.export import export
from har.metrics import score
from har.models import deployable, models
from har.train import vote


def test_midpoints_and_short_clips():
    assert midpoint(8, 4).tolist() == [1, 3, 5, 7]
    assert midpoint(3, 8).tolist() == [0, 0, 0, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        midpoint(0, 8)


def test_manifest_keeps_the_official_test_split():
    rows = [
        {"label": lbl, "subset": sub, "video_path": f"{lbl}/{sub}_{i}.avi"}
        for lbl in labels
        for sub, n in ((0, 4), (1, 70), (2, 30))
        for i in range(n)
    ]
    out = manifest(rows)
    assert out == manifest(list(reversed(rows)))
    for i in range(len(labels)):
        fold = [r for r in out if r["y"] == i]
        assert [sum(r["split"] == s for r in fold) for s in ("train", "val", "test")] == [58, 12, 30]
        assert all(Path(r["path"]).name.startswith("2_") == (r["split"] == "test") for r in fold)


def test_vote_prefers_count_and_breaks_ties_with_probabilities():
    x = torch.tensor([[[0.0, 2.0, 0.0], [0.0, 3.0, 0.0], [20.0, 0.0, 0.0]]])
    assert vote(x).argmax().item() == 1
    assert vote(x[:, 1:]).argmax().item() == 0


def test_scores_confusion_orientation():
    z = np.eye(len(labels))[[1, 1, 0]]
    r = score(z, np.array([0, 1, 1]), 4.0)
    assert r["top1"] == pytest.approx(1 / 3)
    assert r["top5"] == 1
    assert r["confusion"][0][1] == 1
    assert r["per_class"][:2] == [0, 0.5]


@pytest.mark.parametrize("key", deployable)
def test_export_accepts_each_dynamic_frame_count(key, tmp_path):
    torch.manual_seed(9)
    mdl = models[key]().eval()
    x = torch.randn(3, 8, dim)
    info = export(mdl, tmp_path / f"{key}.onnx", x)
    assert len(info["max_abs"]) == 8
    assert info["changed_top1"] == 0
