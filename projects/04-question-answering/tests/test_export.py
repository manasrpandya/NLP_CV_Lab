import numpy as np
import torch
from labcore import parity
from qa import export
from transformers import RobertaConfig, RobertaForQuestionAnswering


def test_tiny_onnx_parity(tmp_path):
    torch.manual_seed(0)
    cfg = RobertaConfig(
        vocab_size=800,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
    )
    mdl = RobertaForQuestionAnswering(cfg).eval()
    mdl.save_pretrained(tmp_path / "m")
    p = export.to_onnx(tmp_path / "m", tmp_path / "o")
    assert p.name == "model.onnx" and p.parent.name == "onnx"
    ids = torch.randint(3, 800, (2, 12))
    am = torch.ones_like(ids)
    am[1, 9:] = 0
    with torch.no_grad():
        r = mdl(input_ids=ids, attention_mask=am)
    ref = [r.start_logits.numpy(), r.end_logits.numpy()]
    f = {"input_ids": ids.numpy(), "attention_mask": am.numpy()}
    ok, errs = parity(ref, p, f, atol=1e-4)
    assert ok, errs

    # the session wrapper gives the same logits through the torch-style call
    o = export.ort_qa(p, threads=1)(ids, am)
    assert np.allclose(o.start_logits.numpy(), ref[0], atol=1e-4)

    q = export.quantize(p)
    assert q.stat().st_size < p.stat().st_size
    ok, errs = parity(ref, q, f, atol=0.5)
    assert ok, errs
