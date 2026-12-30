"""Decoder-only transformer whose FFN is a GluedMoE layer.

Every MoE layer holds N_SUB=16 sub-experts. Each expert has two hidden layers,
    y = W3 . gelu( W2 . gelu( W1 . x ) )
and the second-layer weights of all sub-experts live in one H x H matrix
``W2_full``. Its diagonal h x h blocks belong to single sub-experts; the
off-diagonal blocks are the "glue" (cross-connections) between sub-experts
that only a glued tier uses.

Tiers (group size g): small=1, medium=2, large=4, dense=16 (no router).
Extra mode ``top4``: the no-glue baseline, top-4 of 16 sub-experts with only the
block-diagonal W2.

Sub-expert grouping goes through a per-layer permutation ``perm`` (identity by
default). Group e at tier g is the sub-experts perm[e*g:(e+1)*g]. Re-paired
gluing (experiment 6) only changes ``perm``; the weights and optimizer state stay
where they are.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_SUB = 16
TIER_G = {"small": 1, "medium": 2, "large": 4, "dense": 16, "top4": 1}
ROUTED = ("small", "medium", "large")


@dataclass
class ModelConfig:
    vocab: int = 50257
    ctx: int = 512
    d_model: int = 1536
    n_layer: int = 14
    n_head: int = 12
    n_sub: int = N_SUB
    ffn_mult: int = 4
    grad_ckpt: bool = True

    @property
    def H(self) -> int:
        return self.ffn_mult * self.d_model

    @property
    def h(self) -> int:
        return self.H // self.n_sub


def tier_mask(H: int, n_sub: int, g: int, perm: torch.Tensor | None = None, device=None) -> torch.Tensor:
    """Boolean H x H mask of the W2_full entries a tier with group size g may use.

    With the identity permutation this is block-diagonal with blocks of g*h.
    """
    h = H // n_sub
    if perm is None:
        perm = torch.arange(n_sub, device=device)
    pos = torch.empty_like(perm)
    pos[perm] = torch.arange(n_sub, device=perm.device)  # position of each sub-expert in perm
    gid = (pos // g).repeat_interleave(h)  # group id of every hidden unit
    return gid[:, None] == gid[None, :]


class GluedMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, H, n, h = cfg.d_model, cfg.H, cfg.n_sub, cfg.h
        self.d, self.H, self.n, self.h = d, H, n, h
        self.W1 = nn.Parameter(torch.empty(n, h, d))
        self.W2_full = nn.Parameter(torch.zeros(H, H))
        self.W3 = nn.Parameter(torch.empty(n, d, h))
        self.router = nn.Linear(d, n, bias=False)
        self.register_buffer("perm", torch.arange(n), persistent=True)
        self.unlocked_g = 1  # largest group size whose blocks may be non-zero
        self.perm_is_identity = True

    def set_perm(self, perm: torch.Tensor):
        self.perm.copy_(perm.to(self.perm.device))
        self.perm_is_identity = bool((self.perm.cpu() == torch.arange(self.n)).all())

    # ---------------------------------------------------------------- init
    @torch.no_grad()
    def init_weights(self, init_g: int, n_layer: int):
        nn.init.normal_(self.W1, std=0.02)
        nn.init.normal_(self.W3, std=0.02 / math.sqrt(2 * n_layer))
        nn.init.normal_(self.router.weight, std=0.02)
        w = init_g * self.h  # fan-in of the blocks that start random
        self.W2_full.normal_(std=1.0 / math.sqrt(w))
        self.W2_full.mul_(tier_mask(self.H, self.n, init_g, self.perm))
        self.unlocked_g = init_g

    @torch.no_grad()
    def enforce_mask(self):
        """Zero every W2 block outside the unlocked tier (no-op once dense is unlocked)."""
        if self.unlocked_g < self.n:
            self.W2_full.mul_(tier_mask(self.H, self.n, self.unlocked_g, self.perm))

    # ------------------------------------------------------------- helpers
    def _rows(self, g):
        """Hidden-unit indices of every group, shape (n_groups, g*h), following perm."""
        ng = self.n // g
        sub = self.perm.view(ng, g)
        return (sub[:, :, None] * self.h + torch.arange(self.h, device=sub.device)).reshape(ng, g * self.h)

    def _grouped(self, g):
        """Weights of every glued expert at group size g, gathered once per forward."""
        ng, w = self.n // g, g * self.h
        if self.perm_is_identity:
            W1g = self.W1.reshape(ng, w, self.d)  # free view
            W3g = self.W3.view(ng, g, self.d, self.h).permute(0, 2, 1, 3).reshape(ng, self.d, w)
            # diagonal w x w blocks of W2_full: [e, i, j] = W2_full[e*w + i, e*w + j]
            W2g = self.W2_full.view(ng, w, ng, w).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
        else:
            sub = self.perm.view(ng, g)
            W1g = self.W1[sub].reshape(ng, w, self.d)
            W3g = self.W3[sub].permute(0, 2, 1, 3).reshape(ng, self.d, w)
            rows = self._rows(g)
            W2g = self.W2_full[rows[:, :, None], rows[:, None, :]]
        return W1g, W2g, W3g

    def _experts(self, x, tok, expert, gate, g):
        """Run token rows x[tok] through glued experts `expert`, scale by gate, scatter-add back."""
        ng = self.n // g
        W1g, W2g, W3g = self._grouped(g)
        order = torch.argsort(expert, stable=True)
        tok_s, gate_s = tok[order], gate[order]
        counts = torch.bincount(expert, minlength=ng).tolist()
        xs = x[tok_s]
        outs, start = [], 0
        W1u, W2u, W3u = W1g.unbind(0), W2g.unbind(0), W3g.unbind(0)
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = xs[start:start + c]
            a = F.gelu(xe @ W1u[e].t())
            b = F.gelu(a @ W2u[e].t())
            outs.append(b @ W3u[e].t())
            start += c
        ys = torch.cat(outs) * gate_s[:, None].to(x.dtype)
        return torch.zeros_like(x).index_add(0, tok_s, ys)

    # ------------------------------------------------------------- forward
    def forward(self, x, mode: str):
        """x: (N, d). Returns y (N, d), aux loss (scalar), choice (N,) or None."""
        N = x.shape[0]
        if mode == "dense":
            W1 = self.W1.reshape(self.H, self.d)
            W3 = self.W3.permute(1, 0, 2).reshape(self.d, self.H)
            y = F.gelu(F.gelu(x @ W1.t()) @ self.W2_full.t()) @ W3.t()
            return y, x.new_zeros((), dtype=torch.float32), None

        logits = self.router(x).float()[:, self.perm]  # (N, 16) in perm order
        tok_all = torch.arange(N, device=x.device)
        if mode == "top4":
            probs = logits.softmax(-1)
            topv, topi = probs.topk(4, dim=-1)
            f = torch.bincount(topi.flatten(), minlength=self.n).float() / (4 * N)
            aux = self.n * (f * probs.mean(0)).sum()
            y = self._experts(x, tok_all.repeat_interleave(4), topi.flatten(), topv.flatten(), 1)
            return y, aux, topi[:, 0]

        g = TIER_G[mode]
        ng = self.n // g
        probs = logits.view(N, ng, g).mean(-1).softmax(-1)  # group logit = mean of members
        gate, choice = probs.max(-1)
        f = torch.bincount(choice, minlength=ng).float() / N
        aux = ng * (f * probs.mean(0)).sum()  # Switch load-balancing loss
        y = self._experts(x, tok_all, choice, gate, g)
        return y, aux, choice


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_head = cfg.n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.moe = GluedMoE(cfg)

    def forward(self, x, mode: str):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, d // self.n_head).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        y, aux, choice = self.moe(self.ln2(x).reshape(B * T, d), mode)
        if choice is None:
            choice = torch.full((B * T,), -1, dtype=torch.long, device=x.device)
        return x + y.view(B, T, d), aux, choice


class GluedMoETransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab, cfg.d_model)
        self.wpe = nn.Embedding(cfg.ctx, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)

    @torch.no_grad()
    def init_weights(self, init_g: int):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.wte.weight, std=0.02)
        nn.init.normal_(self.wpe.weight, std=0.01)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layer))
            b.moe.init_weights(init_g, self.cfg.n_layer)

    def moes(self):
        return [b.moe for b in self.blocks]

    def set_unlocked(self, g: int):
        for m in self.moes():
            m.unlocked_g = max(m.unlocked_g, g)

    @torch.no_grad()
    def enforce_masks(self):
        for m in self.moes():
            m.enforce_mask()

    def forward(self, idx, targets=None, mode: str = "small", return_choices: bool = False):
        """Returns (sum CE over tokens or None, mean aux loss, choices (L, B*T) or None)."""
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        aux_total = x.new_zeros((), dtype=torch.float32)
        choices = []
        use_ckpt = self.cfg.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            if use_ckpt:
                x, aux, ch = checkpoint(b, x, mode, use_reentrant=False)
            else:
                x, aux, ch = b(x, mode)
            aux_total = aux_total + aux
            if return_choices:
                choices.append(ch)
        x = self.ln_f(x)
        loss = None
        if targets is not None:
            loss = chunked_ce(x.view(B * T, -1), targets.view(-1), self.wte.weight, use_ckpt)
        ch = torch.stack(choices) if return_choices else None
        return loss, aux_total / len(self.blocks), ch

    def per_token_loss(self, idx, targets, mode):
        """Per-token CE (B*T,) and choices, no grad. Used by eval."""
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        choices = []
        for b in self.blocks:
            x, _, ch = b(x, mode)
            choices.append(ch)
        x = self.ln_f(x).view(B * T, -1)
        losses = []
        for s in range(0, B * T, 2048):
            losses.append(F.cross_entropy((x[s:s + 2048] @ self.wte.weight.t()).float(),
                                          targets.view(-1)[s:s + 2048], reduction="none"))
        return torch.cat(losses), torch.stack(choices)


def _ce_chunk(h, t, W):
    return F.cross_entropy((h @ W.t()).float(), t, reduction="sum")


def chunked_ce(h, t, W, use_ckpt, chunk=2048):
    """Summed CE with a tied head, computed in chunks so full fp32 logits never sit in memory."""
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk):
        if use_ckpt:
            total = total + checkpoint(_ce_chunk, h[s:s + chunk], t[s:s + chunk], W, use_reentrant=False)
        else:
            total = total + _ce_chunk(h[s:s + chunk], t[s:s + chunk], W)
    return total
