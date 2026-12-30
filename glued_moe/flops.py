"""Analytic parameter and FLOP counts per tier.

Active parameters count the token embedding (tied with the LM head), as in the
README table. Training FLOPs per token use the standard 6*N + 6*L*T*d estimate
(forward 2N + attention scores, backward 2x forward), where N is the active
matmul parameter count (LM head included, embedding lookup and position table
excluded). Gradient-checkpointing recompute is not counted: these are model
FLOPs, not hardware FLOPs.
"""
from __future__ import annotations

from .model import ModelConfig, TIER_G


def layer_params(cfg: ModelConfig):
    d, h = cfg.d_model, cfg.h
    attn = 4 * d * d
    ln = 4 * d
    router = d * cfg.n_sub
    return attn, ln, router, d * h, h * h  # attn, layernorms, router, W1/W3 per sub-expert, W2 diag block


def active_params(cfg: ModelConfig, mode: str) -> int:
    """Active parameters per token (token embedding included, position table excluded)."""
    d, L = cfg.d_model, cfg.n_layer
    attn, ln, router, w13, w2 = layer_params(cfg)
    if mode == "dense":
        ffn = 2 * cfg.H * d + cfg.H * cfg.H
        router = 0
    elif mode == "top4":
        ffn = 4 * (2 * w13 + w2)
    else:
        g = TIER_G[mode]
        ffn = g * 2 * w13 + (g * cfg.h) ** 2
    return L * (attn + ln + router + ffn) + cfg.vocab * d + 2 * d


def total_params(cfg: ModelConfig) -> int:
    d, L = cfg.d_model, cfg.n_layer
    attn, ln, router, _, _ = layer_params(cfg)
    ffn = 2 * cfg.H * d + cfg.H * cfg.H
    return L * (attn + ln + router + ffn) + cfg.vocab * d + cfg.ctx * d + 2 * d


def train_flops_per_token(cfg: ModelConfig, mode: str) -> float:
    n = active_params(cfg, mode)  # embedding counted once = the tied LM head matmul
    return 6.0 * n + 6.0 * cfg.n_layer * cfg.ctx * cfg.d_model


if __name__ == "__main__":
    cfg = ModelConfig()
    print(f"d_model={cfg.d_model} layers={cfg.n_layer} H={cfg.H} h={cfg.h}")
    print(f"total params: {total_params(cfg) / 1e6:.1f}M (incl. {cfg.ctx * cfg.d_model / 1e6:.2f}M learned positions)")
    for m in ("small", "medium", "large", "top4", "dense"):
        print(f"  {m:6s} active={active_params(cfg, m) / 1e6:7.1f}M  train GFLOP/token={train_flops_per_token(cfg, m) / 1e9:.2f}")
