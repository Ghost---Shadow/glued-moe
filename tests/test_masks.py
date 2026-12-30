"""Each tier's mask has the right block structure."""
import torch

from glued_moe.model import tier_mask

H, N = 96, 16
h = H // N


def test_block_structure():
    for g, nb in ((1, 16), (2, 8), (4, 4), (16, 1)):
        m = tier_mask(H, N, g)
        w = g * h
        assert m.sum() == nb * w * w
        for i in range(nb):
            assert m[i * w:(i + 1) * w, i * w:(i + 1) * w].all()
        idx = torch.arange(H) // w
        assert torch.equal(m, idx[:, None] == idx[None, :])


def test_masks_nest():
    s, md, lg, d = (tier_mask(H, N, g) for g in (1, 2, 4, 16))
    assert torch.all(s <= md) and torch.all(md <= lg) and torch.all(lg <= d)
    assert d.all()


def test_pairs_and_quads():
    md = tier_mask(H, N, 2)
    assert md[0, h].item() and md[h, 0].item()  # sub-experts 0-1 glued
    assert not md[0, 2 * h].item()  # 0-2 not glued at medium
    lg = tier_mask(H, N, 4)
    assert lg[0, 3 * h].item() and not lg[0, 4 * h].item()
