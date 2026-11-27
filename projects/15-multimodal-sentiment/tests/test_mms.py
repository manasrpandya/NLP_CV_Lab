import numpy as np
import torch
from mms.data import caption_key, duplicate_groups, pooled, tweet_input
from mms.model import Early, Fusion


def test_labels():
    assert [pooled(i, j) for i in range(3) for j in range(3)] == [
        0,
        0,
        None,
        0,
        1,
        2,
        None,
        2,
        2,
    ]


def test_duplicate_groups_are_transitive():
    rows = [
        {"im_hash": "a", "caption_key": "first"},
        {"im_hash": "a", "caption_key": "second"},
        {"im_hash": "b", "caption_key": "second"},
        {"im_hash": "c", "caption_key": ""},
        {"im_hash": "d", "caption_key": ""},
    ]
    ids = duplicate_groups(rows)
    assert np.unique(ids[:3]).size == 1
    assert np.unique(ids).size == 3


def test_caption_cleanup():
    assert caption_key("RT @name: Great news! https://example.com/1") == "great news"
    assert tweet_input("  saw @name: today\nhttps://example.com/1 ") == "saw @user today http"


def test_fusion_mixes_logits_and_keeps_batch_axis():
    mdl = Fusion().eval()
    xs = [torch.randn(4, n) for n in (512, 512, 3)]
    with torch.no_grad():
        t, i, z, w = mdl(*xs)
        assert w.shape == (4, 1)
        torch.testing.assert_close(w, torch.full_like(w, 0.5))
        torch.testing.assert_close(z, (t + i) / 2)
        for f in (Early(), Early(with_tweet=True)):
            assert f(*xs).shape == (4, 3)
