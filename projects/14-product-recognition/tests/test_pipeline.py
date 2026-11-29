import torch
from prod.data import fold
from prod.language import cider, consistency, guarded, lexicon
from prod.models import Title, TitleStep
from prod.recognise import retrieval


def test_split_title_normalization():
    assert fold("ACME Men's Blue Shirt!") == fold("acme   MEN'S blue shirt")


def test_mention_prefers_longest_colour_and_handles_conflicts():
    labels = [["Clothes"], ["Tshirts"], ["Blue", "Navy Blue"], ["Men", "Women"], ["Casual"]]
    res = consistency(["women's navy blue tee", "men blue tees"], [[0, 0, 1, 1, 0]] * 2, labels)
    assert res == {"contradiction": 0.5, "mention": 1.0, "attribute_coverage": 4 / 6}


def test_cider_rewards_matching_distinct_titles():
    ref = ["one large red shoe", "two small green socks"]
    assert cider(ref, ref) == 10
    assert cider(ref[::-1], ref) == 0


def test_recall_divides_by_all_relevant_catalogue_items():
    train = torch.eye(10)
    labels = torch.zeros(10, 5, dtype=torch.long)
    res = retrieval(train, train[:1], labels, labels[:1])
    assert res["hit@4"] == 1
    assert abs(res["recall@4"] - 0.4) < 1e-6


def test_title_first_step_matches_training():
    torch.manual_seed(14)
    model = Title([4, 5], 9)
    attrs, token = torch.tensor([[1, 2]]), torch.tensor([[1]])
    logits, state = TitleStep(model)(attrs, token, torch.zeros(1, 1, 128), torch.ones(1, 1, 1))
    expected, expected_state = model(attrs, token)
    torch.testing.assert_close(logits, expected[:, 0, :])
    torch.testing.assert_close(state, expected_state)



def test_grounded_title_keeps_matching_phrases_and_strips_brand():
    labels = [["Clothes"], ["Tshirts", "Shirts"], ["Blue"], ["Women"], ["Casual"]]
    attrs = [0, 0, 0, 0, 0]
    lex = lexicon(labels)
    assert guarded("brand women's blue tee", attrs, labels, lex) == "women's blue tee"
    assert guarded("women blue shirt", attrs, labels, lex) == "Women Blue Tshirts"
