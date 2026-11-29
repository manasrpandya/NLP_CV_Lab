import pytest
from veh.track import Counter, Tracker, counts, iou


def det(x, y, score=0.9, cls=0):
    return {"box": [x - 0.07, y - 0.12, x + 0.07, y], "cls": cls, "score": score}


def test_counter_counts_once_and_uses_finite_segment():
    c = Counter(((0.2, 0.5), (0.8, 0.5)))
    for k, x, cls, ys in [
        (1, 0.5, 2, (0.4, 0.501, 0.55, 0.4)),
        (2, 0.9, 1, (0.4, 0.6)),
        (3, 0.6, 3, (0.6, 0.4)),
    ]:
        for t, y in enumerate(ys):
            c.update(k, cls, det(x, y)["box"], t)
    assert counts(c.events) == [[0, 0], [0, 0], [0, 1], [1, 0]]
    with pytest.raises(ValueError, match="distinct"):
        Counter(((0.5, 0.5), (0.5, 0.5)))


def test_low_scores_extend_but_do_not_start_tracks():
    tr = Tracker()
    assert tr.update([det(0.5, 0.45, 0.15)], 0) == []
    assert tr.update([det(0.5, 0.45)], 0.1)[0].id == 1
    observation = tr.update([det(0.5, 0.48, 0.15, 3)], 0.2)[0]
    assert (observation.id, observation.cls, observation.hits) == (1, 0, 2)
    assert tr.update([det(0.5, 0.48)], 1.1)[0].id == 2


def test_iou():
    assert iou([0, 0, 1, 1], [0.5, 0, 1.5, 1]) == pytest.approx(1 / 3)
