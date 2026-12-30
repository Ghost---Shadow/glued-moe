"""Zero cross-blocks => a glued expert's output equals the sum of its members' outputs."""
import torch
import torch.nn.functional as F

from glued_moe.model import GluedMoE, ModelConfig, tier_mask

CFG = ModelConfig(d_model=64, n_layer=2, n_head=4, vocab=100, ctx=16)


def make(init_g=1, seed=0):
    torch.manual_seed(seed)
    m = GluedMoE(CFG).double()
    m.init_weights(init_g, CFG.n_layer)
    return m


def sub_expert(m, k, x):
    h = m.h
    a = F.gelu(x @ m.W1[k].t())
    b = F.gelu(a @ m.W2_full[k * h:(k + 1) * h, k * h:(k + 1) * h].t())
    return b @ m.W3[k].t()


def glued_expert(m, members, x):
    rows = torch.cat([torch.arange(k * m.h, (k + 1) * m.h) for k in members])
    W1 = torch.cat([m.W1[k] for k in members])
    W3 = torch.cat([m.W3[k] for k in members], dim=1)
    return F.gelu(F.gelu(x @ W1.t()) @ m.W2_full[rows][:, rows].t()) @ W3.t()


def test_glued_equals_sum_when_cross_blocks_zero():
    m = make(init_g=1)
    x = torch.randn(10, CFG.d_model, dtype=torch.double)
    for g in (2, 4, 16):
        for e in range(16 // g):
            members = list(range(e * g, (e + 1) * g))
            want = sum(sub_expert(m, k, x) for k in members)
            torch.testing.assert_close(glued_expert(m, members, x), want)


def test_dense_mode_equals_sum_of_all_sub_experts():
    m = make(init_g=1)
    x = torch.randn(10, CFG.d_model, dtype=torch.double)
    y, _, _ = m(x, "dense")
    torch.testing.assert_close(y, sum(sub_expert(m, k, x) for k in range(16)))


def test_routed_forward_matches_reference():
    """The grouped-matmul forward equals gate * glued expert of the chosen group."""
    for init_g in (1, 4):
        m = make(init_g=init_g, seed=1)
        x = torch.randn(40, CFG.d_model, dtype=torch.double)
        for mode, g in (("small", 1), ("medium", 2), ("large", 4)):
            y, aux, choice = m(x, mode)
            probs = (x @ m.router.weight.t()).view(40, 16 // g, g).mean(-1).softmax(-1)
            for i in range(40):
                e = int(choice[i])
                ref = probs[i, e] * glued_expert(m, list(range(e * g, (e + 1) * g)), x[i:i + 1])[0]
                torch.testing.assert_close(y[i], ref)
            assert aux.item() > 0


def test_glued_differs_once_cross_blocks_nonzero():
    m = make(init_g=2)  # pair cross-blocks random
    x = torch.randn(5, CFG.d_model, dtype=torch.double)
    want = sub_expert(m, 0, x) + sub_expert(m, 1, x)
    assert not torch.allclose(glued_expert(m, [0, 1], x), want)


def test_permuted_grouping():
    m = make(init_g=1, seed=2)
    perm = torch.tensor([3, 7, 0, 12, 1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15])
    m.set_perm(perm)
    m.unlocked_g = 2
    with torch.no_grad():
        m.W2_full.add_(torch.randn_like(m.W2_full))
    m.enforce_mask()
    assert torch.equal(m.W2_full != 0, tier_mask(m.H, 16, 2, perm))
    x = torch.randn(30, CFG.d_model, dtype=torch.double)
    y, _, choice = m(x, "medium")
    logits = (x @ m.router.weight.t())[:, perm]
    probs = logits.view(30, 8, 2).mean(-1).softmax(-1)
    for i in range(30):
        e = int(choice[i])
        members = perm[2 * e:2 * e + 2].tolist()
        torch.testing.assert_close(y[i], probs[i, e] * glued_expert(m, members, x[i:i + 1])[0])


def test_gradients_flow_only_to_used_blocks():
    m = make(init_g=1, seed=3).float()
    x = torch.randn(64, CFG.d_model)
    y, aux, _ = m(x, "small")
    (y.square().sum() + aux).backward()
    g = m.W2_full.grad
    assert torch.all(g[~tier_mask(m.H, 16, 1)] == 0)
    assert m.router.weight.grad.abs().sum() > 0
