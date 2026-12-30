"""Train one experiment config: phases, tier sampling, 8-bit optimizer, logging.

    python -m glued_moe.train configs/progressive.yaml
    python -m glued_moe.train --smoke          # timing/memory of every run type
    python -m glued_moe.train --all            # the whole suite, then the analysis
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import yaml

from . import data as D
from .eval import eval_loss, final_eval, repair_perms
from .flops import active_params, total_params, train_flops_per_token
from .model import TIER_G, GluedMoETransformer, ModelConfig

ROOT = D.ROOT
DEVICE = "cuda"
SUITE = ["dense", "progressive", "progressive_mixed", "scratch_small", "scratch_medium", "scratch_large",
         "noglue", "progressive_repaired"]


def load_cfg(path: str | None, overrides: dict | None = None) -> dict:
    with open(os.path.join(ROOT, "configs", "base.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    cfg.update(overrides or {})
    return cfg


def build_model(cfg: dict) -> GluedMoETransformer:
    mc = ModelConfig(**cfg["model"])
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(DEVICE):
        model = GluedMoETransformer(mc)
        model.init_weights(cfg["init_g"])
    torch.set_default_dtype(torch.float32)
    return model


def make_optimizer(model, cfg):
    import bitsandbytes as bnb

    return bnb.optim.AdamW8bit(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95),
                               eps=1e-8, weight_decay=cfg["weight_decay"])


def lr_at(step, n_steps, cfg):
    warm = max(1, int(cfg["warmup_frac"] * n_steps))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    p = (step - warm) / max(1, n_steps - warm)
    return cfg["lr"] * (cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * p)))


def phase_bounds(cfg, n_steps):
    fr = np.array([p["frac"] for p in cfg["phases"]], dtype=float)
    ends = np.round(np.cumsum(fr) / fr.sum() * n_steps).astype(int)
    return ends.tolist()


def train(cfg: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    tier_rng = random.Random(seed + 1)
    streams, arts, topics, areas = D.build()
    mc = ModelConfig(**cfg["model"])
    model = build_model(cfg)
    model.train()
    opt = make_optimizer(model, cfg)
    mb, ctx = cfg["micro_batch"], mc.ctx
    tok_per_step = mb * ctx * cfg["accum"]
    n_steps = cfg["token_budget"] // tok_per_step
    ends = phase_bounds(cfg, n_steps)
    eval_steps = set(np.unique(np.round(np.linspace(0, n_steps, cfg["n_evals"] + 1)[1:]).astype(int) - 1).tolist())
    sampler = D.TrainSampler(streams["train_tok"], ctx, seed)
    val = D.eval_windows(streams["val_tok"], streams["val_art"], ctx)
    eval_tiers = cfg.get("eval_tiers", ["small", "medium", "large"])

    print(f"[{cfg['name']}] params={total_params(mc) / 1e6:.1f}M steps={n_steps} tokens/step={tok_per_step} "
          f"phase ends={ends}", flush=True)
    log_f = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "phase", "tokens", "flops", "lr", "loss", "aux", "tiers", "step_s", "opt_s"])
    ev_f = open(os.path.join(out_dir, "eval_log.csv"), "w", newline="")
    evw = csv.writer(ev_f)
    evw.writerow(["step", "phase", "tokens", "flops", "tier", "val_loss"])

    tokens, flops, train_time, opt_time = 0, 0.0, 0.0, 0.0
    tier_tokens: dict[str, int] = {}
    seen_tiers: list[str] = []
    phase, perms = -1, None
    torch.cuda.reset_peak_memory_stats()
    for step in range(n_steps):
        new_phase = next(i for i, e in enumerate(ends) if step < e)
        if new_phase != phase:
            phase = new_phase
            ph = cfg["phases"][phase]
            if cfg.get("repair") and phase == 1 and perms is None:
                perms = repair_perms(model, streams, arts, ctx)
                for m, p in zip(model.moes(), perms):
                    m.set_perm(p)
                model.enforce_masks()
                print(f"  re-paired sub-experts, layer 0 perm={perms[0].tolist()}", flush=True)
            for t in ph["tiers"]:
                if t not in seen_tiers:
                    seen_tiers.append(t)
            avail = seen_tiers if cfg.get("mixed") else ph["tiers"]
            model.set_unlocked(max(TIER_G[t] if t != "top4" else 1 for t in seen_tiers))
            print(f"  phase {phase}: tiers={avail} unlocked_g={model.moes()[0].unlocked_g} from step {step}", flush=True)
        lr = lr_at(step, n_steps, cfg)
        for gr in opt.param_groups:
            gr["lr"] = lr
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss_acc, aux_acc, used = 0.0, 0.0, []
        for _ in range(cfg["accum"]):
            tier = tier_rng.choice(avail)
            used.append(tier)
            x, y = sampler.batch(mb)
            x = torch.from_numpy(x).to(DEVICE)
            y = torch.from_numpy(y).to(DEVICE)
            ce_sum, aux, _ = model(x, y, mode=tier)
            ce = ce_sum / y.numel()
            ((ce + cfg["aux_coef"] * aux) / cfg["accum"]).backward()
            loss_acc += ce.item() / cfg["accum"]
            aux_acc += aux.item() / cfg["accum"]
            ntok = y.numel()
            tokens += ntok
            flops += train_flops_per_token(mc, tier) * ntok
            tier_tokens[tier] = tier_tokens.get(tier, 0) + ntok
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.enforce_masks()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        train_time += t2 - t0
        opt_time += t2 - t1
        log.writerow([step, phase, tokens, f"{flops:.4e}", f"{lr:.3e}", f"{loss_acc:.4f}", f"{aux_acc:.4f}",
                      "|".join(sorted(set(used))), f"{t2 - t0:.3f}", f"{t2 - t1:.3f}"])
        log_f.flush()
        if step % cfg["print_every"] == 0 or step == n_steps - 1:
            print(f"  step {step:4d} ph{phase} {'/'.join(sorted(set(used))):18s} loss {loss_acc:.3f} aux {aux_acc:.3f} "
                  f"lr {lr:.1e} {t2 - t0:.2f}s (opt {t2 - t1:.2f}s) {tokens / train_time:.0f} tok/s "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)
        if step in eval_steps:
            tiers = eval_tiers
            for t in tiers:
                vl = eval_loss(model, val, t, mb)
                evw.writerow([step, phase, tokens, f"{flops:.4e}", t, f"{vl:.4f}"])
            ev_f.flush()
            model.train()
    log_f.close()
    ev_f.close()
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    meta = {
        "name": cfg["name"], "cfg": cfg, "n_steps": n_steps, "tokens": tokens, "flops": flops,
        "train_time_s": train_time, "opt_time_s": opt_time, "tokens_per_s": tokens / train_time,
        "s_per_step": train_time / n_steps, "peak_mem_alloc_gb": peak_alloc, "peak_mem_reserved_gb": peak_res,
        "passes": tokens / len(streams["train_tok"]), "tier_tokens": tier_tokens,
        "perms": [m.perm.tolist() for m in model.moes()],
        "active_params": {t: active_params(mc, t) for t in ("small", "medium", "large", "top4", "dense")},
    }
    print(f"  train done: {train_time:.0f}s, {meta['tokens_per_s']:.0f} tok/s, peak {peak_alloc:.2f}G alloc / "
          f"{peak_res:.2f}G reserved", flush=True)
    t0 = time.perf_counter()
    meta["final"] = final_eval(model, streams, arts, ctx, cfg.get("final_tiers"), mb, out_dir)
    meta["final_eval_s"] = time.perf_counter() - t0
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"  final eval ({meta['final_eval_s']:.0f}s): " +
          " ".join(f"{t}={v['val_loss']:.3f}" for t, v in meta["final"].items()), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return meta


def smoke(cfg: dict, steps: int = 2):
    """A few full-size optimizer steps of every run type: tok/s, s/step, peak memory."""
    streams, *_ = D.build()
    mc = ModelConfig(**cfg["model"])
    print(f"torch {torch.__version__} cuda {torch.version.cuda} available={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0)} mem={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}G")
    model = build_model(dict(cfg, init_g=1))
    model.set_unlocked(16)
    opt = make_optimizer(model, cfg)
    sampler = D.TrainSampler(streams["train_tok"], mc.ctx, 0)
    mb = cfg["micro_batch"]
    res = {}
    for mode in ("small", "medium", "large", "top4", "dense"):
        torch.cuda.reset_peak_memory_stats()
        times, opts = [], []
        for s in range(steps + 1):  # first step is warm-up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(cfg["accum"]):
                x, y = (torch.from_numpy(a).to(DEVICE) for a in sampler.batch(mb))
                ce, aux, _ = model(x, y, mode=mode)
                ((ce / y.numel() + 0.01 * aux) / cfg["accum"]).backward()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if s:
                times.append(t2 - t0)
                opts.append(t2 - t1)
        tps = mb * mc.ctx * cfg["accum"] / np.mean(times)
        res[mode] = dict(tok_s=tps, s_step=float(np.mean(times)), opt_s=float(np.mean(opts)),
                         peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                         reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                         tflops=tps * train_flops_per_token(mc, mode) / 1e12)
        print(f"{mode:6s} {tps:7.0f} tok/s  {np.mean(times):.2f} s/step (opt {np.mean(opts):.2f}s)  "
              f"peak {res[mode]['peak_gb']:.2f}G (reserved {res[mode]['reserved_gb']:.2f}G)  "
              f"{res[mode]['tflops']:.1f} model TFLOP/s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--micro_batch", type=int)
    ap.add_argument("--accum", type=int)
    a = ap.parse_args()
    ov = {k: v for k, v in (("token_budget", a.budget), ("micro_batch", a.micro_batch), ("accum", a.accum)) if v}
    cfg = load_cfg(a.config, ov)
    if a.smoke:
        smoke(cfg)
    elif a.all:
        t0 = time.perf_counter()
        for name in SUITE:
            c = load_cfg(os.path.join(ROOT, "configs", f"{name}.yaml"), ov)
            train(c, os.path.join(ROOT, "results", "runs", name))
            print(f"suite elapsed {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        from .eval import main as analyse

        analyse()
    else:
        train(cfg, os.path.join(ROOT, "results", "runs", cfg["name"]))
