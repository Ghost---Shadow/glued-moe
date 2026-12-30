"""Extract the hand-picked WikiText-103 articles, tokenize, split 90/10.

Produces token streams with per-token article ids:
  train  - first 90% of each training article
  val    - last 10% of each training article
  unseen - all of each unseen article (routing probe only)
Articles in a stream are separated by the GPT-2 end-of-text token (article id -1).
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTICLES_YAML = os.path.join(ROOT, "data", "articles.yaml")
CACHE = os.path.join(ROOT, "data", "cache")
EOT = 50256


def load_meta(path: str = ARTICLES_YAML):
    """Article list with integer ids for article, topic and area (in yaml order)."""
    with open(path, encoding="utf-8") as f:
        arts = yaml.safe_load(f)["articles"]
    topics, areas = [], []
    for a in arts:
        if a["area"] not in areas:
            areas.append(a["area"])
        if a["topic"] not in topics:
            topics.append(a["topic"])
    for i, a in enumerate(arts):
        a["id"] = i
        a["topic_id"] = topics.index(a["topic"])
        a["area_id"] = areas.index(a["area"])
    return arts, topics, areas


def is_top_title(line: str) -> str | None:
    s = line.rstrip("\n")
    if s.startswith(" = ") and s.endswith(" = ") and not s.startswith(" = = ") and len(s) > 6:
        return s[3:-3]
    return None


def extract_articles(titles):
    """Return {title: text} for the wanted titles; assert each title occurs exactly once."""
    from datasets import load_dataset

    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
    starts = [(i, t) for i, l in enumerate(lines) if (t := is_top_title(l)) is not None]
    counts = Counter(t for _, t in starts)
    wanted = set(titles)
    for t in titles:
        assert counts[t] == 1, f"title {t!r} matches {counts[t]} articles, expected exactly 1"
    out = {}
    for k, (i, t) in enumerate(starts):
        if t in wanted:
            j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
            out[t] = "".join(lines[i:j])
    return out


def build(force: bool = False):
    """Build (or load cached) token streams. Returns dict of numpy arrays + meta."""
    arts, topics, areas = load_meta()
    os.makedirs(CACHE, exist_ok=True)
    npz = os.path.join(CACHE, "tokens.npz")
    if os.path.exists(npz) and not force:
        d = dict(np.load(npz))
    else:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        txt_path = os.path.join(CACHE, "articles.json")
        if os.path.exists(txt_path) and not force:
            with open(txt_path, encoding="utf-8") as f:
                texts = json.load(f)
        else:
            texts = extract_articles([a["title"] for a in arts])
            with open(txt_path, "w", encoding="utf-8") as f:
                json.dump(texts, f)
        streams = {"train": ([], []), "val": ([], []), "unseen": ([], [])}

        def add(name, toks, aid):
            streams[name][0].extend(toks + [EOT])
            streams[name][1].extend([aid] * len(toks) + [-1])

        for a in arts:
            toks = enc.encode_ordinary(texts[a["title"]])
            a_words = len(texts[a["title"]].split())
            if a["role"] == "train":
                cut = int(0.9 * len(toks))
                add("train", toks[:cut], a["id"])
                add("val", toks[cut:], a["id"])
            else:
                add("unseen", toks, a["id"])
            a["n_tokens"] = len(toks)
            a["n_words_found"] = a_words
        d = {}
        for name, (t, aid) in streams.items():
            d[f"{name}_tok"] = np.array(t, dtype=np.int64)
            d[f"{name}_art"] = np.array(aid, dtype=np.int64)
        d["n_tokens"] = np.array([a["n_tokens"] for a in arts])
        np.savez(npz, **d)
    for a, n in zip(arts, d["n_tokens"]):
        a["n_tokens"] = int(n)
    return d, arts, topics, areas


def label_arrays(art_ids: np.ndarray, arts):
    """Map article ids to (article, topic, area) label arrays; -1 stays -1."""
    topic = np.array([a["topic_id"] for a in arts])
    area = np.array([a["area_id"] for a in arts])
    ok = art_ids >= 0
    t = np.full_like(art_ids, -1)
    r = np.full_like(art_ids, -1)
    t[ok] = topic[art_ids[ok]]
    r[ok] = area[art_ids[ok]]
    return art_ids, t, r


class TrainSampler:
    """Each pass: random offset, cut the train stream into ctx+1 chunks, shuffle."""

    def __init__(self, tokens: np.ndarray, ctx: int, seed: int):
        self.tok, self.ctx = tokens, ctx
        self.rng = np.random.default_rng(seed)
        self.queue: list[int] = []
        self.passes = 0

    def _refill(self):
        off = int(self.rng.integers(0, self.ctx))
        n = (len(self.tok) - off - 1) // self.ctx
        starts = off + self.ctx * np.arange(n)
        self.rng.shuffle(starts)
        self.queue.extend(starts.tolist())
        self.passes += 1

    def batch(self, bsz: int):
        while len(self.queue) < bsz:
            self._refill()
        s, self.queue = self.queue[:bsz], self.queue[bsz:]
        x = np.stack([self.tok[i:i + self.ctx] for i in s])
        y = np.stack([self.tok[i + 1:i + 1 + self.ctx] for i in s])
        return x, y


def eval_windows(tokens: np.ndarray, art: np.ndarray, ctx: int):
    """Non-overlapping ctx windows over a stream (the last window is padded).

    Returns x, y (n, ctx), the article id of each input token and of each target
    token (n, ctx). EOT separators have id -1 and padding -2; both are ignored.
    """
    n = (len(tokens) - 1 + ctx - 1) // ctx
    pad = n * ctx + 1 - len(tokens)
    t = np.concatenate([tokens, np.full(pad, EOT)])
    a = np.concatenate([art, np.full(pad, -2)])
    x = t[:-1].reshape(n, ctx)
    y = t[1:].reshape(n, ctx)
    xa = a[:-1].reshape(n, ctx)
    ya = a[1:].reshape(n, ctx)
    return x, y, xa, ya


if __name__ == "__main__":
    d, arts, topics, areas = build(force=True)
    tr = sum(a["n_tokens"] for a in arts if a["role"] == "train")
    un = sum(a["n_tokens"] for a in arts if a["role"] == "unseen")
    words = sum(a["words"] for a in arts if a["role"] == "train")
    print(f"train articles: {sum(a['role'] == 'train' for a in arts)}  words(yaml)={words}  GPT-2 tokens={tr}")
    print(f"stream sizes: train={len(d['train_tok'])} val={len(d['val_tok'])} unseen={len(d['unseen_tok'])} (unseen article tokens={un})")
    for a in arts:
        print(f"  {a['role']:6s} {a['topic']:22s} {a['title']:34s} tokens={a['n_tokens']}")
