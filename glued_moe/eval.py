"""Per-tier loss, routing logs, specialization metrics (NMI / purity) and plots.

Training calls ``eval_loss``, ``final_eval`` and ``repair_perms``.
After all runs:  python -m glued_moe.eval   -> results/summary.csv + results/*.png
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch

from . import data as D
from .model import N_SUB, ROUTED, TIER_G

DEVICE = "cuda"
RESULTS = os.path.join(D.ROOT, "results")


# ============================================================ model-side eval
@torch.no_grad()
def _run(model, win, mode, bsz, want_choices):
    x, y, xa, ya = win
    model.eval()
    losses, chs = [], []
    for i in range(0, len(x), bsz):
        xb = torch.from_numpy(x[i:i + bsz]).to(DEVICE)
        yb = torch.from_numpy(y[i:i + bsz]).to(DEVICE)
        l, ch = model.per_token_loss(xb, yb, mode)
        losses.append(l.float().cpu())
        if want_choices:
            chs.append(ch.cpu())
    loss = torch.cat(losses).numpy()
    ok = ya.reshape(-1) >= 0
    ch = torch.cat(chs, dim=1).numpy() if want_choices else None  # (L, n*ctx)
    return float(loss[ok].mean()), ch


def eval_loss(model, win, mode, bsz=8):
    return _run(model, win, mode, bsz, False)[0]


def train_subset(streams, ctx, n=32):
    """n evenly spaced ctx windows of the train stream (for end-of-run train loss)."""
    x, y, xa, ya = D.eval_windows(streams["train_tok"], streams["train_art"], ctx)
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return x[idx], y[idx], xa[idx], ya[idx]


def final_eval(model, streams, arts, ctx, tiers, bsz, out_dir):
    """Loss of every tier on train subset / val / unseen; routing of every val/unseen token."""
    tiers = tiers or ["small", "medium", "large", "dense"]
    wins = {"train": train_subset(streams, ctx),
            "val": D.eval_windows(streams["val_tok"], streams["val_art"], ctx),
            "unseen": D.eval_windows(streams["unseen_tok"], streams["unseen_art"], ctx)}
    out, save = {}, {}
    for split, w in wins.items():
        ok = w[2].reshape(-1) >= 0
        save[f"{split}_tok"] = w[0].reshape(-1)[ok].astype(np.int32)
        save[f"{split}_art"] = w[2].reshape(-1)[ok].astype(np.int16)
    for t in tiers:
        routed = t != "dense"
        out[t] = {}
        for split, w in wins.items():
            loss, ch = _run(model, w, t, bsz, routed)
            out[t][f"{split}_loss"] = loss
            if routed:
                ok = w[2].reshape(-1) >= 0
                save[f"{split}_{t}"] = ch[:, ok].astype(np.uint8)
    np.savez_compressed(os.path.join(out_dir, "routing.npz"), **save)
    model.train()
    return out


def _greedy_pairs(S):
    """Greedy max-similarity perfect matching on a symmetric matrix."""
    n = len(S)
    S = S.copy().astype(float)
    np.fill_diagonal(S, -np.inf)
    free, pairs = set(range(n)), []
    for i, j in sorted(((i, j) for i in range(n) for j in range(i + 1, n)), key=lambda p: -S[p]):
        if i in free and j in free:
            pairs.append((i, j))
            free -= {i, j}
    return pairs


def _cos(P):
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
    return Pn @ Pn.T


@torch.no_grad()
def repair_perms(model, streams, arts, ctx, n_windows=64):
    """Experiment 6: reorder sub-experts so similar Small routing profiles become glue partners.

    Profile of a sub-expert = distribution over topics of the train tokens routed to it at
    Small. Greedy-match the 16 sub-experts into 8 pairs, then the pairs into 4 quads.
    """
    win = train_subset(streams, ctx, n_windows)
    _, ch = _run(model, win, "small", 8, True)
    _, topic, _ = D.label_arrays(win[2].reshape(-1), arts)
    ok = topic >= 0
    perms = []
    for l in range(ch.shape[0]):
        P = np.zeros((N_SUB, 16))
        np.add.at(P, (ch[l, ok], topic[ok]), 1)
        P = P / (P.sum(1, keepdims=True) + 1e-9)
        pairs = _greedy_pairs(_cos(P))
        PP = np.stack([P[a] + P[b] for a, b in pairs])
        quads = _greedy_pairs(_cos(PP))
        perm = [k for qa, qb in quads for k in (*pairs[qa], *pairs[qb])]
        perms.append(torch.tensor(perm))
    model.train()
    return perms


# ============================================================ analysis
def _contingency(a, b, na, nb):
    C = np.zeros((na, nb))
    np.add.at(C, (a, b), 1)
    return C


def nmi_purity(expert, label, n_exp, n_lab):
    """NMI (arithmetic normalisation, as sklearn's default) and purity from a contingency table."""
    C = _contingency(expert, label, n_exp, n_lab)
    N = C.sum()
    pij = C / N
    pi, pj = pij.sum(1), pij.sum(0)
    nz = pij > 0
    mi = (pij[nz] * np.log(pij[nz] / (pi[:, None] * pj[None, :])[nz])).sum()
    hi = -(pi[pi > 0] * np.log(pi[pi > 0])).sum()
    hj = -(pj[pj > 0] * np.log(pj[pj > 0])).sum()
    nmi = 0.0 if hi == 0 or hj == 0 else mi / (0.5 * (hi + hj))
    purity = C.max(1).sum() / N
    return float(nmi), float(purity)


def usage_entropy(expert, n_exp):
    p = np.bincount(expert, minlength=n_exp) / len(expert)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(n_exp)) if n_exp > 1 else 1.0


def n_experts(tier):
    return N_SUB if tier == "top4" else N_SUB // TIER_G[tier]


def token_category(tok_ids):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    cats = ["newline/space", "punct", "number", "Capitalized", "lowercase", "other"]
    uniq = np.unique(tok_ids)
    lut = {}
    for t in uniq:
        s = enc.decode([int(t)])
        w = s.strip()
        if w == "":
            c = 0
        elif w in {"@-@", "@,@", "@.@"} or all(not ch.isalnum() for ch in w):
            c = 1
        elif any(ch.isdigit() for ch in w):
            c = 2
        elif w[0].isupper():
            c = 3
        elif w[0].islower():
            c = 4
        else:
            c = 5
        lut[int(t)] = c
    return np.array([lut[int(t)] for t in tok_ids]), cats


def analyse_run(run_dir, arts, topics, areas, rng):
    meta = json.load(open(os.path.join(run_dir, "metrics.json")))
    R = dict(np.load(os.path.join(run_dir, "routing.npz")))
    art_v, top_v, area_v = D.label_arrays(R["val_art"].astype(np.int64), arts)
    art_u, top_u, area_u = D.label_arrays(R["unseen_art"].astype(np.int64), arts)
    cat_v, _ = token_category(R["val_tok"])
    rows = []
    for tier, fin in meta["final"].items():
        row = dict(run=meta["name"], tier=tier,
                   trained_tiers="|".join(sorted(meta["tier_tokens"])),
                   tier_train_tokens=meta["tier_tokens"].get(tier, 0),
                   train_loss=fin["train_loss"], val_loss=fin["val_loss"], unseen_loss=fin["unseen_loss"],
                   train_flops=meta["flops"], wall_s=meta["train_time_s"], tokens=meta["tokens"],
                   tokens_per_s=meta["tokens_per_s"], s_per_step=meta["s_per_step"],
                   peak_mem_gb=meta["peak_mem_alloc_gb"], peak_reserved_gb=meta["peak_mem_reserved_gb"],
                   active_params_m=meta["active_params"][tier] / 1e6)
        if f"val_{tier}" in R:
            ch_v, ch_u = R[f"val_{tier}"].astype(np.int64), R[f"unseen_{tier}"].astype(np.int64)
            ne = n_experts(tier)
            L = ch_v.shape[0]
            acc = {}
            for name, lab, nl in (("article", art_v, len(arts)), ("topic", top_v, 16), ("area", area_v, 4),
                                  ("tokcat", cat_v, 6)):
                shuf = rng.permutation(lab)
                vals = np.array([nmi_purity(ch_v[l], lab, ne, nl) for l in range(L)])
                svals = np.array([nmi_purity(ch_v[l], shuf, ne, nl) for l in range(L)])
                acc[name] = vals[:, 0]
                row[f"nmi_{name}"] = vals[:, 0].mean()
                row[f"nmi_{name}_max"] = vals[:, 0].max()
                row[f"nmi_{name}_shuf"] = svals[:, 0].mean()
                row[f"purity_{name}"] = vals[:, 1].mean()
                row[f"purity_{name}_shuf"] = svals[:, 1].mean()
            row["nmi_topic_by_layer"] = " ".join(f"{v:.3f}" for v in acc["topic"])
            row["usage_entropy"] = np.mean([usage_entropy(ch_v[l], ne) for l in range(L)])
            # within-area topic separation (e.g. the four sport biographies)
            for a_id, a_name in enumerate(areas):
                m = area_v == a_id
                vals = [nmi_purity(ch_v[l, m], top_v[m], ne, 16)[0] for l in range(L)]
                sv = [nmi_purity(ch_v[l, m], rng.permutation(top_v[m]), ne, 16)[0] for l in range(L)]
                key = a_name.split()[0].lower().strip(",")
                row[f"nmi_topic_within_{key}"] = float(np.mean(vals))
                row[f"nmi_topic_within_{key}_shuf"] = float(np.mean(sv))
            # unseen: token-level NMI with topic / area
            row["unseen_nmi_topic"] = np.mean([nmi_purity(ch_u[l], top_u, ne, 16)[0] for l in range(L)])
            row["unseen_nmi_topic_shuf"] = np.mean([nmi_purity(ch_u[l], rng.permutation(top_u), ne, 16)[0]
                                                    for l in range(L)])
            row["unseen_nmi_area"] = np.mean([nmi_purity(ch_u[l], area_u, ne, 4)[0] for l in range(L)])
            # unseen: nearest topic/area centroid of the article's routing profile
            tacc, aacc = unseen_profile_accuracy(ch_v, top_v, area_v, ch_u, art_u, top_u, area_u, ne, arts)
            row["unseen_topic_acc"], row["unseen_area_acc"] = tacc, aacc
            # hierarchy: do Small experts that are glued together share a topic?
            if tier == "small":
                for g, key in ((2, "pair"), (4, "quad")):
                    w, b = partner_similarity(ch_v, top_v, g)
                    row[f"small_{key}_topic_cos"], row[f"small_{key}_topic_cos_other"] = w, b
            # opera vs soap opera
            row.update(opera_check(R, tier, arts, topics, ne))
        rows.append(row)
    return meta, R, rows


def unseen_profile_accuracy(ch_v, top_v, area_v, ch_u, art_u, top_u, area_u, ne, arts):
    def prof(ch, mask):
        return np.concatenate([np.bincount(ch[l, mask], minlength=ne) / max(1, mask.sum())
                               for l in range(ch.shape[0])])

    tc = np.stack([prof(ch_v, top_v == t) for t in range(16)])
    ac = np.stack([prof(ch_v, area_v == a) for a in range(4)])
    ok_t, ok_a, n = 0, 0, 0
    for a in np.unique(art_u):
        m = art_u == a
        p = prof(ch_u, m)
        ok_t += int(np.argmax(_cos(np.vstack([p, tc]))[0, 1:]) == top_u[m][0])
        ok_a += int(np.argmax(_cos(np.vstack([p, ac]))[0, 1:]) == area_u[m][0])
        n += 1
    return ok_t / n, ok_a / n


def partner_similarity(ch, top, g):
    """Mean cosine between topic profiles of Small experts glued together at group size g,
    vs. between Small experts in different groups. Averaged over layers."""
    win, btw = [], []
    for l in range(ch.shape[0]):
        P = _contingency(ch[l], top, N_SUB, 16)
        P = P / (P.sum(1, keepdims=True) + 1e-9)
        used = P.sum(1) > 0
        S = _cos(P)
        same = (np.arange(N_SUB)[:, None] // g) == (np.arange(N_SUB)[None, :] // g)
        off = ~np.eye(N_SUB, dtype=bool) & used[:, None] & used[None, :]
        win.append(S[same & off].mean())
        btw.append(S[~same & off].mean())
    return float(np.nanmean(win)), float(np.nanmean(btw))


def opera_check(R, tier, arts, topics, ne):
    """Routing overlap of the word 'opera' in Opera vs Soap-opera articles, against the overlap
    of all tokens of the two topics. Overlap = sum_e min(p_e, q_e), averaged over layers."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    opera_ids = {enc.encode_ordinary(s)[0] for s in (" opera", " Opera", "opera", "Opera")
                 if len(enc.encode_ordinary(s)) == 1}
    t_op, t_soap = topics.index("Opera"), topics.index("Soap opera characters")
    topic = np.array([a["topic_id"] for a in arts])
    tok = np.concatenate([R["val_tok"], R["unseen_tok"]])
    tp = topic[np.concatenate([R["val_art"], R["unseen_art"]]).astype(np.int64)]
    ch = np.concatenate([R[f"val_{tier}"], R[f"unseen_{tier}"]], axis=1).astype(np.int64)
    is_w = np.isin(tok, list(opera_ids))

    def overlap(m1, m2):
        if m1.sum() == 0 or m2.sum() == 0:
            return float("nan")
        return float(np.mean([np.minimum(np.bincount(ch[l, m1], minlength=ne) / m1.sum(),
                                         np.bincount(ch[l, m2], minlength=ne) / m2.sum()).sum()
                              for l in range(ch.shape[0])]))

    return {"opera_word_overlap": overlap(is_w & (tp == t_op), is_w & (tp == t_soap)),
            "opera_topic_overlap": overlap(tp == t_op, tp == t_soap),
            "opera_word_n": f"{int((is_w & (tp == t_op)).sum())}/{int((is_w & (tp == t_soap)).sum())}"}


# ============================================================ plots
def _style():
    import seaborn as sns

    sns.set_theme(context="paper", style="whitegrid", palette="colorblind")


def plot_heatmaps(R, run, tiers, arts, topics, areas, layers, path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    _, top_v, _ = D.label_arrays(R["val_art"].astype(np.int64), arts)
    tiers = [t for t in tiers if f"val_{t}" in R]
    fig, axes = plt.subplots(len(tiers), len(layers), figsize=(3.6 * len(layers), 2.9 * len(tiers)),
                             squeeze=False, gridspec_kw=dict(hspace=0.35, wspace=0.08))
    for i, t in enumerate(tiers):
        ne = n_experts(t)
        for j, l in enumerate(layers):
            C = _contingency(top_v, R[f"val_{t}"][l].astype(np.int64), 16, ne)
            P = C / C.sum(1, keepdims=True)
            ax = axes[i, j]
            sns.heatmap(P, ax=ax, cmap="rocket_r", vmin=0, vmax=1, cbar=j == len(layers) - 1,
                        cbar_kws=dict(label="P(expert | topic)"),
                        yticklabels=topics if j == 0 else False, xticklabels=True, linewidths=0)
            for k in range(1, 4):
                ax.axhline(4 * k, color="white", lw=1.2)
            ax.set_title(f"{t}  ·  layer {l}", fontsize=9)
            ax.set_xlabel("expert" if i == len(tiers) - 1 else "")
            ax.tick_params(axis="both", labelsize=6)
    fig.suptitle(f"{run}: routing of validation tokens by topic (rows grouped by area)", fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


RUN_ORDER = ["dense", "progressive", "progressive_mixed", "progressive_repaired", "scratch_small",
             "scratch_medium", "scratch_large", "noglue"]


def run_palette(runs):
    import seaborn as sns

    runs = [r for r in RUN_ORDER if r in runs] + [r for r in runs if r not in RUN_ORDER]
    return dict(zip(runs, sns.color_palette("colorblind", len(runs))))


def plot_loss_curves(evals, trains, metas, path):
    """Validation loss of each tier (columns) vs tokens and vs FLOPs (rows), every run that
    trained that tier; Dense as the dashed reference in every panel."""
    import matplotlib.pyplot as plt
    import pandas as pd

    ev = pd.concat(evals)
    ev["flops"] = ev["flops"].astype(float)
    pal = run_palette(list(metas))
    tiers = ["small", "medium", "large"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    dn = ev[(ev.run == "dense") & (ev.tier == "dense")]
    for i, x in enumerate(("tokens", "flops")):
        for j, t in enumerate(tiers + ["top4"]):
            ax = axes[i, j]
            for r in pal:
                if r == "dense" or t not in metas[r]["tier_tokens"]:
                    continue
                d = ev[(ev.run == r) & (ev.tier == t)]
                ax.plot(d[x], d["val_loss"], "o-", color=pal[r], ms=3.5, lw=1.4, label=r)
            if len(dn):
                ax.plot(dn[x], dn["val_loss"], "o--", color=pal["dense"], ms=3.5, lw=1.2, label="dense")
            ax.set_title(f"{t} tier" if t != "top4" else "no-glue (top-4)", fontsize=9)
            ax.set_xlabel("training tokens" if x == "tokens" else "training FLOPs (model, log)")
            if x == "flops":
                ax.set_xscale("log")
            if j == 0:
                ax.set_ylabel("validation loss")
            ax.legend(fontsize=6.5, loc="upper right")
    fig.suptitle("Validation loss during training, by the tier evaluated (only runs that trained that tier)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_train_loss(trains, metas, path, window=9):
    """Training loss of every run vs tokens and vs FLOPs (raw faint, rolling mean bold), and
    for the progressive runs the training loss split by the tier each step trained."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    tr = pd.concat(trains).copy()
    tr["flops"] = tr["flops"].astype(float)
    tr["smooth"] = tr.groupby("run")["loss"].transform(lambda s: s.rolling(window, min_periods=1, center=True).mean())
    pal = run_palette(list(dict.fromkeys(tr["run"])))
    runs = list(pal)
    prog = [r for r in ("progressive", "progressive_mixed", "progressive_repaired") if r in runs]
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, max(2, len(prog)), height_ratios=[1.15, 1], hspace=0.38, wspace=0.25)
    top = [fig.add_subplot(gs[0, :max(2, len(prog)) // 2]), fig.add_subplot(gs[0, max(2, len(prog)) // 2:])]
    for ax, x in zip(top, ("tokens", "flops")):
        for r in runs:
            d = tr[tr.run == r]
            ax.plot(d[x], d["loss"], color=pal[r], alpha=0.18, lw=0.7)
            ax.plot(d[x], d["smooth"], color=pal[r], lw=1.6, label=r)
        ax.set_xlabel("training tokens" if x == "tokens" else "training FLOPs (model, log scale)")
        ax.set_ylabel(f"training loss ({window}-step mean)")
        ax.set_ylim(top=min(9.5, tr["loss"].max()))
    top[1].set_xscale("log")
    top[1].legend(fontsize=7, loc="upper right")
    tier_pal = dict(zip(("small", "medium", "large"), sns.color_palette("colorblind")))
    for j, r in enumerate(prog):
        ax = fig.add_subplot(gs[1, j])
        d = tr[tr.run == r]
        for t in ("small", "medium", "large"):
            dt = d[d["tiers"] == t]
            if len(dt):
                ax.scatter(dt["tokens"], dt["loss"], s=5, color=tier_pal[t], alpha=0.35)
                ax.plot(dt["tokens"], dt["loss"].rolling(window, min_periods=1, center=True).mean(),
                        color=tier_pal[t], lw=1.6, label=t)
        cfg = metas[r]["cfg"]
        fr = np.array([p["frac"] for p in cfg["phases"]], float)
        for e in (np.cumsum(fr) / fr.sum() * metas[r]["tokens"])[:-1]:
            ax.axvline(e, color="grey", ls="--", lw=0.8)
        ax.set_title(f"{r}: training loss by tier of the step", fontsize=9)
        ax.set_xlabel("training tokens")
        ax.set_ylabel("training loss")
        ax.set_ylim(min(d["loss"].min(), 5.5) - 0.1, 8.5)
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_progressive(evals, metas, runs, path):
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    runs = [r for r in runs if r in evals]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 3.6), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], runs):
        ev = evals[r]
        sns.lineplot(data=ev, x="tokens", y="val_loss", hue="tier", hue_order=list(ROUTED), marker="o", ax=ax)
        cfg = metas[r]["cfg"]
        fr = np.array([p["frac"] for p in cfg["phases"]], float)
        ends = np.cumsum(fr) / fr.sum() * metas[r]["tokens"]
        for e, p in zip(ends[:-1], cfg["phases"][1:]):
            ax.axvline(e, color="grey", ls="--", lw=0.8)
            ax.text(e, ax.get_ylim()[1], " +" + "/".join(p["tiers"]), fontsize=7, va="top", color="grey")
        for t, c in zip(ROUTED, sns.color_palette("colorblind")):
            sc = metas.get(f"scratch_{t}")
            if sc:
                ax.axhline(sc["final"][t]["val_loss"], color=c, ls=":", lw=1)
        ax.set_title(r)
        ax.set_xlabel("training tokens")
        ax.set_ylabel("validation loss (dotted: from-scratch tier)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_nmi(df, path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    d = df[df["nmi_topic"].notna()].copy()
    d["run / tier"] = d["run"] + " / " + d["tier"]
    long = []
    for _, r in d.iterrows():
        for lab in ("article", "topic", "area", "tokcat"):
            long.append(dict(rt=r["run / tier"], label=lab, kind="routing", nmi=r[f"nmi_{lab}"]))
            long.append(dict(rt=r["run / tier"], label=lab, kind="shuffled", nmi=r[f"nmi_{lab}_shuf"]))
    import pandas as pd

    long = pd.DataFrame(long)
    g = sns.catplot(data=long[long.kind == "routing"], x="nmi", y="rt", hue="label", kind="bar",
                    height=max(3.5, 0.28 * d.shape[0]), aspect=1.5, palette="colorblind")
    sh = long[long.kind == "shuffled"].groupby("rt")["nmi"].max()
    g.ax.scatter(sh.values, range(len(sh)), marker="|", color="k", s=60, zorder=5, label="max shuffled")
    g.set_axis_labels("NMI(expert, label), mean over layers (validation tokens)", "")
    g.savefig(path, dpi=160, bbox_inches="tight")


def plot_nmi_layers(df, path):
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    rows = []
    for _, r in df[df["nmi_topic_by_layer"].notna()].iterrows():
        for l, v in enumerate(map(float, r["nmi_topic_by_layer"].split())):
            rows.append(dict(run=r["run"], tier=r["tier"], layer=l, nmi=v))
    d = pd.DataFrame(rows)
    g = sns.relplot(data=d, x="layer", y="nmi", hue="run", col="tier", kind="line", marker="o",
                    height=3, aspect=1.2, col_order=[t for t in ("small", "medium", "large", "top4") if t in set(d.tier)])
    g.set_axis_labels("layer", "NMI(expert, topic)")
    g.savefig(path, dpi=160, bbox_inches="tight")


def expert_top_tokens(R, tier, layer, k=8):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    ch = R[f"val_{tier}"][layer].astype(np.int64)
    tok = R["val_tok"]
    lines = []
    for e in range(n_experts(tier)):
        m = ch == e
        if m.sum() == 0:
            lines.append(f"| {e} | 0 | |")
            continue
        ids, cnt = np.unique(tok[m], return_counts=True)
        top = ids[np.argsort(-cnt)[:k]]
        lines.append(f"| {e} | {m.mean():.1%} | " + " ".join(f"`{enc.decode([int(t)])!r}`" for t in top) + " |")
    return lines


def main():
    import pandas as pd

    _style()
    _, arts, topics, areas = D.build()
    rng = np.random.default_rng(0)
    metas, Rs, rows, evals, trains = {}, {}, [], {}, []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, "runs", "*"))):
        if not os.path.exists(os.path.join(run_dir, "metrics.json")):
            continue
        meta, R, rs = analyse_run(run_dir, arts, topics, areas, rng)
        name = meta["name"]
        metas[name], Rs[name] = meta, R
        rows += rs
        ev = pd.read_csv(os.path.join(run_dir, "eval_log.csv"))
        ev["run"] = name
        evals[name] = ev
        tr = pd.read_csv(os.path.join(run_dir, "train_log.csv"))
        tr["run"] = name
        trains.append(tr)
        print(f"analysed {name}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "summary.csv"), index=False, float_format="%.4f")
    L = metas[next(iter(metas))]["cfg"]["model"]["n_layer"]
    layers = [L // 2, L - 1]
    for name, R in Rs.items():
        tiers = [t for t in ("small", "medium", "large", "top4") if t in metas[name]["tier_tokens"]]
        if tiers:
            plot_heatmaps(R, name, tiers, arts, topics, areas, layers, os.path.join(RESULTS, f"heatmap_{name}.png"))
    plot_loss_curves(list(evals.values()), trains, metas, os.path.join(RESULTS, "loss_curves.png"))
    plot_train_loss(trains, metas, os.path.join(RESULTS, "train_loss.png"))
    plot_progressive(evals, metas, ["progressive", "progressive_mixed", "progressive_repaired"],
                     os.path.join(RESULTS, "progressive_phases.png"))
    plot_nmi(df, os.path.join(RESULTS, "nmi.png"))
    plot_nmi_layers(df, os.path.join(RESULTS, "nmi_by_layer.png"))
    if "progressive_mixed" in Rs:
        with open(os.path.join(RESULTS, "expert_tokens.md"), "w", encoding="utf-8") as f:
            for t in ("small", "large"):
                f.write(f"### progressive_mixed, {t}, layer {layers[0]}: share of val tokens and most frequent tokens\n\n"
                        "| expert | share | top tokens |\n|---|---|---|\n")
                f.write("\n".join(expert_top_tokens(Rs["progressive_mixed"], t, layers[0])) + "\n\n")
    print(df[["run", "tier", "train_loss", "val_loss", "nmi_topic", "nmi_topic_shuf", "nmi_area",
              "nmi_tokcat", "usage_entropy"]].to_string())


if __name__ == "__main__":
    main()
