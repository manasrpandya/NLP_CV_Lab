import pytest
from gec.data import Row, detok, parse_m2
from gec.metrics import correction, edits_dict, token_metrics
from gec.models import word_starts


def test_m2_edits_keep_positions_and_annotators():
    (row,) = parse_m2(
        "S She eat banana .\n"
        "A 1 2|||R:VERB:SVA|||eats|||REQUIRED|||-NONE-|||0\n"
        "A 2 2|||M:DET|||a|||REQUIRED|||-NONE-|||0\n"
        "A 3 4|||U:PUNCT||||||REQUIRED|||-NONE-|||0\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1\n"
    )
    assert row.source == "She eat banana."
    assert row.target() == "She eats a banana"
    assert row.target(1) == row.source
    assert row.labels() == [0, 1, 1, 1]
    assert detok(["I", "do", "n't", "think", "so", "!"]) == "I don't think so!"


def test_first_subword_and_terminal_insertion():
    assert list(word_starts([None, 0, 0, 1, 1, None])) == [(1, 0), (3, 1)]
    row = Row(["Hello", "world"], {0: [(2, 2, "M:PUNCT", ".")]})
    assert row.labels() == [0, 1]
    assert token_metrics([row], [[0.3]], 0.5)["fn"] == 1


def test_gate_counts_suppressed_true_and_false_edits():
    edit = (1, 2, "R:VERB:SVA", "eats")
    bad = Row(["She", "eat", "."], {0: [edit]})
    clean = Row(["He", "eats", "."], {0: []})
    pred = ["She eats.", "They eat."]
    hypotheses = [edits_dict([edit]), edits_dict([(0, 2, "R:OTHER", "They eat")])]
    raw = correction([bad, clean], pred, hypotheses)
    assert raw["p"] == pytest.approx(0.5)
    assert raw["overcorrection"] == 1
    gate = correction([bad, clean], pred, hypotheses, [True, False])
    assert gate["f05"] == 1
    assert gate["overcorrection"] == 0
    assert gate["types"]["VERB:SVA"]["tp"] == 1
