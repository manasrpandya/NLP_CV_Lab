from qa import retrieve as r

doc = (
    "Paris is the capital of France. It sits on the Seine. " * 3
    + "Berlin is the capital of Germany. It is big and old. " * 3
    + "Whales are large marine mammals that breathe air. " * 3
)


def test_chunk_covers_text_with_overlap():
    cs = r.chunk(doc, w=20, st=10)
    assert cs[0]["start"] == 0 and cs[-1]["end"] == len(doc.rstrip())
    assert all(doc[c["start"] : c["end"]] == c["text"] for c in cs)
    assert cs[1]["start"] < cs[0]["end"]
    assert r.chunk("", 10, 5) == []
    assert len(r.chunk("one two three", w=50, st=25)) == 1


def test_bm25_picks_the_right_chunk():
    cs = r.chunk(doc, w=18, st=18)
    b = r.bm25([c["text"] for c in cs])
    top = r.top_k(b.score("what is the capital of germany"), 1)[0]
    assert "Berlin" in cs[top]["text"]
    assert "whales" not in cs[top]["text"].lower()


def test_bm25_unknown_terms_score_zero():
    b = r.bm25(["a b c", "d e f"])
    assert b.score("zzz").sum() == 0


def test_recall_at_k():
    cs = [{"start": 0, "end": 10}, {"start": 10, "end": 20}, {"start": 20, "end": 30}]
    qs = [{"spans": [(12, 15)]}, {"spans": [(25, 28)]}, {"spans": []}]
    ranked = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    out = r.recall(ranked, [cs] * 3, qs, [1, 2, 3])
    # the unanswerable question is skipped, the others hit at rank 2 and 3
    assert out == {1: 0.0, 2: 0.5, 3: 1.0}


def test_covers_needs_full_span():
    assert not r.covers({"start": 0, "end": 10}, [(8, 12)])
    assert r.covers({"start": 0, "end": 10}, [(8, 10)])


def test_sents():
    t = "One is here. Two follows! Three?\n\nFour."
    ss = [t[a:b] for a, b in r.sents(t)]
    assert ss == ["One is here.", "Two follows!", "Three?", "Four."]
