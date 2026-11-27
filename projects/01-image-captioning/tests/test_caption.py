import json

import torch
from cap.data import Captions, key, photo_id, rows, vocab
from cap.export import Decoder
from cap.generate import block_trigrams, choose, describe, generate
from cap.metrics import diversity
from cap.model import CnnLstm, decode
from transformers import GPT2Config, GPT2LMHeadModel, VisionEncoderDecoderModel, ViTConfig, ViTModel


def test_caption_labels():
    x = torch.zeros(1, 3, 96, 96)
    samples = [{"tokens": [["a", "dog"], ["a", "cat"]]}]
    words = vocab(samples)
    ds = Captions(x, samples, words, length=6)
    im, seq = ds[0]
    assert im.shape == (3, 96, 96)
    assert seq.tolist() == [1, 4, 3, 2, 0, 0]
    assert describe([4, 3, 2, 4], words) == "a"
    assert key(["Dog runs.", "a cat"]) == key(["A CAT!", "dog runs"])


def test_soft_attention_and_decoding():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    mdl = CnnLstm(16, dim=32).eval()
    x = mdl.encode(torch.zeros(2, 3, 96, 96))
    logits, heat = decode(mdl, x, torch.ones((2, 3), dtype=torch.long), maps=True)
    assert logits.shape == (2, 3, 16)
    assert heat.shape == (2, 3, 36)
    torch.testing.assert_close(heat.sum(-1), torch.ones(2, 3))
    for mode in ["greedy", "beam", "nucleus"]:
        gen = generate(mdl, x, mode, steps=4)
        assert gen.shape[0] == 2
        assert (gen[:, 0] == 1).all()
        assert (gen[:, 1:3] >= 4).all()


def test_nucleus_cutoff_keeps_crossing_token():
    gen = torch.Generator().manual_seed(15)
    p = torch.tensor([[0.45, 0.35, 0.15, 0.05]]).log().repeat(100, 1)
    output = choose(p, gen, temperature=1, top_p=0.7)
    assert set(output.tolist()) == {0, 1}
    assert diversity(["a cat", "a dog"]) == {"vocab": 3, "distinct1": 0.75, "distinct2": 1.0, "unique": 1.0}


def test_export_decoder_matches_gpt2():
    enc = ViTModel(
        ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64),
        add_pooling_layer=False,
    )
    dec = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=13,
            n_embd=32,
            n_head=4,
            n_layer=2,
            is_decoder=True,
            add_cross_attention=True,
            attn_implementation="eager",
        )
    )
    mdl = VisionEncoderDecoderModel(encoder=enc, decoder=dec).eval()
    inputs = torch.tensor([[1, 4, 5], [1, 6, 8]])
    feats = torch.randn(2, 5, 32)
    with torch.inference_mode():
        logits, attn = decode(mdl, feats, inputs, maps=True)
        got, maps = Decoder(mdl)(inputs, feats)
    torch.testing.assert_close(got, logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(maps, attn, atol=1e-6, rtol=1e-5)


def test_blocks_repeated_trigrams():
    scores = torch.zeros(1, 8)
    block_trigrams(scores, torch.tensor([[1, 4, 5, 6, 4, 5]]))
    assert scores[0, 6].isneginf()
    assert scores[0, 7] == 0


def test_transfer_uses_disjoint_photo_ids(tmp_path):
    (tmp_path / "test.json").write_text(json.dumps([{"image": "100.jpg"}, {"image": "200.jpg"}]))
    assert rows(tmp_path, "test", exclude={photo_id("100_abc.jpg")}) == [{"image": "200.jpg"}]
