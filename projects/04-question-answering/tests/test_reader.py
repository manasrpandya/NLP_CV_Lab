import numpy as np
from qa import reader

ctx = "paris is the capital of france and it is a big old city in europe and it has people"


def toy_logits(fs, pos):
    # one-hot start / end logits at the given (feature index -> (start, end)) token positions
    out = []
    for i, f in enumerate(fs):
        s = np.full(len(f["ids"]), -5.0)
        e = np.full(len(f["ids"]), -5.0)
        if i in pos:
            s[pos[i][0]], e[pos[i][1]] = 5.0, 5.0
        out.append((s, e))
    return out


def test_windows_and_offsets(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx], ml=16, st=4)
    assert len(fs) > 1
    assert all(f["ex"] == 0 and len(f["ids"]) <= 16 for f in fs)
    # question tokens and special tokens have no offsets, context tokens map back to the text
    f = fs[0]
    assert f["offs"][0] is None
    ok = [o for o in f["offs"] if o]
    assert ctx[ok[0][0] : ok[0][1]] == "paris"


def test_decode_span_text(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx])
    assert len(fs) == 1
    f = fs[0]
    k = [i for i, o in enumerate(f["offs"]) if o]
    # context words: paris=k[0] is=k[1] the=k[2] capital=k[3] of=k[4] france=k[5]
    out = reader.decode(fs, toy_logits(fs, {0: (k[3], k[5])}), [ctx], 1)[0]
    assert out["best"] == "capital of france"
    assert out["score"] == 10.0


def test_decode_respects_max_len_and_order(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx])
    k = [i for i, o in enumerate(fs[0]["offs"]) if o]
    # end before start is never a span
    out = reader.decode(fs, toy_logits(fs, {0: (k[5], k[1])}), [ctx], 1)[0]
    assert out["score"] < 10.0
    # a span longer than max_ans tokens is dropped
    s = np.full(len(fs[0]["ids"]), -5.0)
    e = s.copy()
    s[k[0]], e[k[-1]] = 9.0, 9.0
    assert len(k) > 5
    assert max(sc for _, sc in reader.spans(fs[0], s, e, ctx, ma=len(k))) == 18.0
    assert max(sc for _, sc in reader.spans(fs[0], s, e, ctx, ma=5)) < 18.0


def test_null_score_and_diff(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx])
    z = toy_logits(fs, {})
    z[0][0][0], z[0][1][0] = 4.0, 4.0
    out = reader.decode(fs, z, [ctx], 1)
    assert out[0]["null"] == 8.0
    assert reader.diff(out)[0] < 0


def test_null_is_min_over_windows(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx], ml=16, st=4)
    z = toy_logits(fs, {})
    for i, (s, e) in enumerate(z):
        s[0], e[0] = float(i), float(i)
    out = reader.decode(fs, z, [ctx], 1)
    assert out[0]["null"] == 0.0


def test_nbest_dedup_across_windows(tok):
    fs = reader.featurize(tok, ["what is the capital of france"], [ctx], ml=16, st=4)
    assert len(fs) > 1
    z = []
    for f in fs:
        s = np.full(len(f["ids"]), -5.0)
        e = s.copy()
        ks = [i for i, o in enumerate(f["offs"]) if o and ctx[o[0] : o[1]] == "paris"]
        if ks:
            s[ks[0]], e[ks[0]] = 3.0, 3.0
        z.append((s, e))
    out = reader.decode(fs, z, [ctx], 1)[0]
    assert out["best"] == "paris"
    assert [t for t, _ in out["nb"]].count("paris") == 1
