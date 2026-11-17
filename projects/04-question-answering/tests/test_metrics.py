import numpy as np
from qa import metrics as m


def test_norm_and_em():
    assert m.norm("The  Eiffel-Tower!") == "eiffeltower"
    assert m.em("a Cat", "cat") == 1.0
    assert m.em("cats", "cat") == 0.0


def test_f1_overlap():
    assert np.isclose(m.f1("the red cat", "a black cat"), 0.5)
    assert m.f1("dog", "cat") == 0.0
    assert m.f1("", "") == 1.0
    assert m.f1("", "cat") == 0.0


def test_best_over_golds_and_unanswerable():
    assert m.best(m.f1, "paris", ["lyon", "paris"]) == 1.0
    assert m.best(m.em, "", []) == 1.0
    assert m.best(m.em, "paris", []) == 0.0


def test_summary_splits():
    r = m.summary(["paris", "", "x"], [["paris"], [], []])
    assert np.isclose(r["em"], 200 / 3)
    assert r["has_f1"] == 100.0
    assert r["no_acc"] == 50.0


def test_pick_and_tune_thr():
    best = ["a", "b", "c", "d"]
    gold = [["a"], [], ["c"], []]
    # answerable ones have a clearly higher span-vs-null difference
    d = np.array([3.0, -2.0, 2.5, -1.0])
    thr, f = m.tune_thr(best, d, gold)
    assert -1.0 < thr < 2.5
    assert f == 100.0
    assert m.pick(best, d, thr) == ["a", "", "c", ""]


def test_tune_thr_all_answerable_never_abstains():
    d = np.array([1.0, 2.0, 3.0])
    thr, f = m.tune_thr(["a", "b", "c"], d, [["a"], ["b"], ["c"]])
    assert thr < 1.0 and f == 100.0


def test_ece_perfect_and_bad():
    p = np.array([0.1] * 10 + [0.9] * 10)
    y = np.array([0] * 9 + [1] + [1] * 9 + [0])
    assert m.ece(p, y) < 1e-9
    assert m.ece(np.ones(4), np.zeros(4)) == 1.0
