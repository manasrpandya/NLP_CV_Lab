import numpy as np
import pytest
from sign.metrics import errors, iou, match
from sign.ocr import Region, components, ctc, reading_order, rectangle, subwords
from sign.translate import extract, translation_input


def test_quadrilateral_match_excludes_ignore_and_duplicate_hits():
    box = rectangle(0, 0, 20, 10)
    ignored = rectangle(30, 0, 50, 10)
    valid, keep, pairs = match(
        [Region(box, "Hi"), Region(ignored, "###")],
        [Region(box), Region(box), Region(ignored)],
    )
    assert valid == [0]
    assert keep == [0, 1]
    assert len(pairs) == 1
    assert iou(box, rectangle(10, 0, 30, 10)) == pytest.approx(1 / 3)


def test_ctc_repeats_and_word_boundaries():
    logits = np.eye(4)[[0, 1, 1, 0, 1, 2, 3, 3, 0]]
    events = ctc(logits, ["", "a", " ", "b"])
    words = subwords(Region(rectangle(0, 0, 90, 15)), events, 9)
    assert [word.text for word in words] == ["aa", "b"]
    assert np.allclose(words[0].quad[1], [55, 0])
    assert np.array_equal(words[0].quad[1], words[1].quad[0])


def test_connected_components_and_reading_order():
    prob = np.zeros((32, 32), np.float32)
    prob[7:12, 3:24] = 0.9
    prob[20:24, 10:20] = 0.45
    [box] = components(prob)
    assert np.allclose(box.mean(0), [13, 9], atol=0.1)
    left, right = Region(rectangle(4, 0, 16, 11), "left"), Region(rectangle(20, 1, 36, 12), "right")
    assert [word.text for word in reading_order([right, left])[0]] == ["left", "right"]
    assert extract({"pred": [{"quad": right.quad.tolist(), "text": "right"}]}, [0, 0, 10, 10]) == ""


def test_cer_uses_nfc_and_keeps_devanagari_marks():
    assert errors(" À  B ", "a\u0300 b") == (1, 0, 3)
    assert errors("का", "क") == (0, 1, 2)


def test_uppercase_sign_text_only_changes_for_english_translation():
    assert translation_input("EXIT at MRT", "en") == "exit at MRT"
    assert translation_input("EXIT की ओर", "hi") == "EXIT की ओर"
