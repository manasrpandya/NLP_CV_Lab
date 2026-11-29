import torch
from vqa.clip import Head
from vqa.train import targets


def test_head_shape_norm_and_temperature():
    gen = torch.Generator().manual_seed(11)
    ims, qs = (torch.randn(3, 512, generator=gen) for _ in range(2))
    head = Head(4).eval()
    with torch.inference_mode():
        baseline = head(ims, qs)
        assert baseline.shape == (3, 4)
        torch.testing.assert_close(head(2 * ims, 5 * qs), baseline)
        head.temperature.fill_(2)
        torch.testing.assert_close(head(ims, qs), baseline / 2)


def test_targets_keep_mass_of_in_vocab_votes():
    rows = [{"answers": ["two"] * 4 + ["3"] * 3 + ["a horse"] * 3}]
    torch.testing.assert_close(targets(rows, ["2", "horse"]), torch.tensor([[0.4, 0.3]]))
