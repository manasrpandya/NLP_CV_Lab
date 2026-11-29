import pytest
from vqa.metrics import Prior, consistency, credit, normalize, vqa_score


@pytest.mark.parametrize(("votes", "score"), [(0, 0), (1, 0.3), (2, 0.6), (3, 0.9), (4, 1), (10, 1)])
def test_leave_one_out(votes, score):
    assert credit(votes) == pytest.approx(score)


def test_reference_normalization_follows_vqa_evaluator():
    assert normalize("The 1,000! two dogs aren't here.") == "1000 2 dogs aren't here"
    assert vqa_score("two", ["2"] * 2 + ["3"] * 8) == pytest.approx(0.6)
    assert vqa_score("two", ["2"] * 10) == 0


def test_prior_uses_question_prefix_and_falls_back():
    train = [{"question": "What color is the car?", "answers": ["red"] * 10}] * 2
    train += [{"question": "Is it raining?", "answers": ["no"] * 10}] * 3
    model = Prior(train, min_support=2)
    assert model("What color is the shirt?") == "red"
    assert model("Is anybody there?") == "no"
    assert model("When will it stop?") == "no"


def test_rephrasing_agreement_counts_wrong_answers_separately():
    rows = [{"group": 1, "variant": i, "answers": ["red"] * 10} for i in range(4)]
    res = consistency(rows[::-1], ["blue"] * 4)
    assert res["pair_agreement"] == 1
    assert res["all_agree"] == 1
    assert res["all_correct"] == 0
