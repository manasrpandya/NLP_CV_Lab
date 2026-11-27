import pytest
import torch
from mt.data import clean, norm, pad
from mt.eval import metrics, take
from mt.models import build

torch.set_num_threads(1)


def test_cleaning_preserves_hindi_and_filters_empty_rows():
    assert norm("  ए\tक शब्द  ") == "ए क शब्द"
    assert clean("Save your file.", "अपनी फ़ाइल सहेजें।") == ("Save your file.", "अपनी फ़ाइल सहेजें।")
    assert clean("Good morning", "Good morning") is None
    assert clean("Save", "") is None
    assert clean("one two three four five six seven", "एक दो") is None


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_models_return_causal_logits_and_mask_source_padding(kind):
    mdl = build(kind, 24, 16).eval()
    x = torch.tensor([[4, 6, 2, pad], [5, 7, 8, 2]])
    y = torch.tensor([[1, 11, 9], [1, 11, 10]])
    z = y.clone()
    z[:, -1] = 14
    a = mdl(x, y)
    assert a.shape == (2, 3, 24)
    torch.testing.assert_close(a[:, :2], mdl(x, z)[:, :2])
    enc = mdl.encode(x)
    attn = mdl.step(enc, enc[-1], y[:, 0])[-1][:, None] if kind == "gru" else mdl.decode(enc, y, True)[1]
    assert torch.all(attn[0, :, -1] == 0)
    torch.testing.assert_close(attn.sum(-1), torch.ones_like(attn.sum(-1)))
    a.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in mdl.parameters() if p.grad is not None)


def test_metrics_and_deterministic_sampling():
    rows = [str(i) for i in range(30)]
    assert take(rows, 10) == take(rows, 10)
    assert take(rows, None) is rows
    text = ["यह एक पूरा वाक्य है।", "यह दूसरा पूरा वाक्य है।"]
    s, signatures = metrics(text, text)
    assert s == pytest.approx({"bleu": 100, "chrf": 100, "ratio": 1})
    assert "nw:2" in signatures["chrf"]
