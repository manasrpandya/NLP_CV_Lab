import numpy as np
import pytest
import torch
from lmk.data import annotation_box, crop, flip, split_idx, square
from lmk.metrics import ear, iou, match_eyes, point_errors, scores
from lmk.model import HeatmapNet, decode, loss


def test_box_repair_and_projection():
    xy = np.array([[8, 60], [16, 76]])
    b, repaired = annotation_box([7, 59, 10, -19], xy, (100, 32, 3))
    assert repaired
    np.testing.assert_array_equal(b, [7, 60, 17, 76])
    good, repaired = annotation_box([7, 59, 10, 20], xy, (100, 32, 3))
    assert not repaired
    np.testing.assert_array_equal(good, [7, 59, 17, 79])
    x, y, s = square(b)
    uv = (xy - [x, y]) / s
    np.testing.assert_allclose(uv * s + [x, y], xy)
    im = np.full((100, 32, 3), 17, np.uint8)
    np.testing.assert_equal(crop(im, (0, 0, 32), 32)[1:-1, 1:-1], 17)


def test_validation_groups_do_not_split_faces_from_same_photo():
    names = np.repeat([str(i) for i in range(100)], 2)
    tr, va = split_idx(names)
    assert len(va) == 12
    assert not set(names[tr]) & set(names[va])
    np.testing.assert_equal(flip[flip], np.arange(98))


def test_subpixel_heatmap_decode():
    y, x = np.indices((32, 32), dtype=np.float32)
    a = -((x - 11.25) ** 2 + (y - 17.65) ** 2) / 2
    xy = decode(a[None, None])[0, 0]
    np.testing.assert_allclose(xy, [11.75 / 32, 18.15 / 32], atol=1e-6)
    edge = decode((-(x**2 + y**2))[None, None])
    np.testing.assert_allclose(edge, 0.5 / 32)


def test_net_and_loss():
    torch.set_num_threads(2)
    mdl = HeatmapNet().eval()
    x = torch.full((1, 3, 128, 128), 120.0)
    pred = mdl(x)
    assert pred.shape == (1, 98, 32, 32)
    labels = torch.full((1, 98, 2), 0.5)
    assert torch.isfinite(loss(pred, labels))
    assert loss(pred, labels - 1).item() == 0.0


def test_metrics_use_outer_corners_and_count_misses():
    xy = np.zeros((1, 98, 2))
    xy[0, 72, 0] = 10
    assert np.all(point_errors(xy + [1, 0], xy) == 0.1)
    got = scores([0, 0.05, 0.1, 0.15])
    assert got == pytest.approx({"n": 4, "nme": 0.075, "failure": 0.25, "auc": 0.375})
    ref = np.array([[0, 0, 2, 2], [3, 0, 5, 2]])
    assert iou(ref[0], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    np.testing.assert_equal(match_eyes([ref[0], ref[0]], ref), [1, 0])


def test_ear_invariant_to_rotation_and_scale():
    xy = np.zeros((98, 2))
    ring = [[0, 0], [1, 0.5], [2, 0.5], [3, 0.5], [4, 0], [3, -0.5], [2, -0.5], [1, -0.5]]
    xy[60:68] = ring
    xy[68:76] = np.array(ring) + [8, 0]
    rot = np.array([[0.6, -0.8], [0.8, 0.6]])
    np.testing.assert_allclose(ear(xy), [0.25, 0.25])
    np.testing.assert_allclose(ear(xy @ rot * 4 + [40, 13]), [0.25, 0.25])
