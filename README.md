# glued-moe

**One MoE, three tiers: progressively glued experts sharing a single set of weights.**

## Motivation

Model families usually come in tiers: a small, fast, cheap model; a medium one; and a large, slow, capable one. In the usual setup each tier is a separate model, which means:
- **trained separately:** the large model doesn't reuse what the small one learned, unless it is distilled from it after the fact
- **served separately:** each tier needs its own weights loaded on its own hardware, so capacity sits idle on one tier while another is overloaded
- **sized up front:** the trade-off between cost and quality is fixed when each model is trained

This project asks whether one set of weights could do all three jobs. A Mixture-of-Experts model already chooses which part of itself to run for each token. What if a request could also choose **how large an expert to run**, from one shared pool:
- **Small:** one small expert out of 16
- **Medium:** a pair of experts glued together
- **Large:** four glued together

If that works, the tiers become a dial at serving time rather than separate models, and every tier draws on the same stored knowledge.

The twist is **gluing**. A glued expert isn't just its members side by side. Dense cross-connections between their hidden layers let the members compute things together that none of them could alone, so a bigger tier is more than a sum of smaller ones. And because the cross-connections start at zero, a glued expert begins exactly where its members left off. That suggests a cheap way to train: learn the fine-grained experts first, then glue and train briefly, rather than training each tier from scratch.

Related ideas exist:
- **Nested networks** such as slimmable networks, Once-for-All and MatFormer train smaller sub-models inside a larger one.
- **Sparse upcycling** turns a trained dense model into an MoE.

This project goes the other way within an MoE, from fine experts to coarser glued ones. It also asks a question these ideas leave open: **if experts specialize, do the glued tiers inherit that structure?** For example, do four experts that each learned a sport merge into one expert for sport? *Is the idea new?* below compares it with the closest prior work.

This is a small concept test on one laptop GPU, so its results are indicative, not conclusive. It's built to answer four questions:
1. Do the experts specialize by topic, or by something else, such as token type?
2. Does gluing follow that structure?
3. Does progressive gluing reach a tier's quality with less training than starting from scratch?
4. Can one set of weights serve all tiers without the smaller ones getting worse?

## Overview

This is a quick concept test, not a benchmark. It trains **one 1B-parameter Mixture-of-Experts transformer whose experts can be "glued" into larger experts, so the same weights serve three tiers**: Small, Medium and Large. It also trains the **fully dense** model, where all experts are glued into one.

The training data is **32 hand-picked WikiText-103 articles** from clearly separate topics. The question is whether the experts specialize by article and topic, and whether the glued tiers follow that structure. **The full suite should finish in about 30 minutes** on a single laptop GPU.

> **Status:** built and run. The full suite (8 runs) took **22.6 min** on an RTX 4070 Laptop GPU. The sections from *The idea* to *Repo layout* are the original build brief. *What actually ran* lists where the implementation departs from it, and *Results* has the numbers.

## Verdict

**As a way to train and serve tiers, gluing works. As a story about experts specializing by topic, it doesn't.**

| Question | Answer | Evidence |
|---|---|---|
| 1. Do the experts specialize by topic? | **Barely: they specialize by token type.** | Topic NMI 0.004–0.026, against 0.10–0.19 for token type. The experts handle function words, punctuation, determiners and sentence ends. |
| 2. Does gluing follow that structure? | **No.** | Large experts don't line up with areas (area NMI ≤ 0.006). Glue partners are no more alike in topic than other pairs, and re-pairing them by topic didn't help. |
| 3. Does progressive gluing reach a tier's quality with less compute? | **Not quite.** | At equal FLOPs: Large 6.90 vs 6.88 from scratch (close), Medium 6.95 vs 6.81, Small 7.01 vs 6.84. |
| 4. Can one set of weights serve all tiers without the smaller ones getting worse? | **Yes: the clearest positive result.** | The mixed-tier run serves Small / Medium / Large at 6.95 / 6.96 / 7.01, 0.1–0.2 nats behind separately trained models. Small kept improving after training moved on to Medium and Large. A model trained at one tier breaks when read at another (up to 13.7). |

The tiers-as-a-dial idea from *Motivation* holds up: zero-initialized glue lets a bigger tier start exactly where its members left off, so earlier tiers are never overwritten. What doesn't appear is the hoped-for hierarchy, such as four sport experts merging into one sport expert. The routers split on token type even though the topic information is in the hidden states: an *untrained* random router reading the Dense model's hidden states tracks topic better than any trained router.

Caveats: one seed per run, 117 optimizer steps, and validation losses still around 6.8–7.0, so the model is far from memorizing the text. These results are indicative, not conclusive. Details are in *Results* and *Plain answers* below.

## The idea

![Glued-expert MoE: one pool of 16 sub-experts serves the Small, Medium, Large and Dense tiers](glued_moe_diagram.svg)

*(a) The same 16 sub-experts serve every tier. Orange outlines mark sub-experts glued into one expert: fixed pairs for Medium, fours for Large, all 16 for Dense. (b) The blocks of the hidden-to-hidden matrix W2 that each tier uses. Blue blocks are each sub-expert's own weights, orange blocks are the glue (cross-connections), and white blocks are masked to zero. Progressive training unlocks the next tier's glue, starting from zero.*

- Every MoE feed-forward layer holds **16 small sub-experts**. The Small tier uses them one at a time.
- **Medium** glues pairs into 8 experts. **Large** glues fours into 4 experts. **Dense** glues all 16 into one expert, with no router.
- **Gluing adds dense cross-connections** between the hidden layers of the sub-experts in a group. A glued expert is therefore more than the sum of its parts.
- **Routing is top-1:** each token goes to one expert at its tier.
- **Progressive training:** train at Small granularity first. Then switch on the Medium cross-connections, starting at zero, and train briefly. Then switch on the Large ones, starting at zero, and train briefly. Optionally, glue all 16 into Dense the same way.

### Why each expert has two hidden layers

With a single hidden layer, y = W2·σ(W1·x), a wide expert is exactly the sum of narrower experts, because hidden neurons don't connect to each other. Gluing would then add nothing. Each expert therefore has two hidden layers:

```
y = W3 · σ( W2 · σ( W1 · x ) )
```

- W1: d_model → h for each sub-expert. Glued: the members' W1 matrices stacked, d_model → g·h.
- **W2: the glue.** For a group of g sub-experts it is a (g·h × g·h) matrix. Its diagonal h×h blocks belong to the individual sub-experts. Its off-diagonal blocks are the cross-connections, which only the glued tier uses.
- W3: h → d_model for each sub-expert. Glued: the members' W3 matrices concatenated, g·h → d_model.

The full FFN width is H = 16h. Dense is this FFN with the whole H×H W2 in use.

When the cross-blocks are zero, a glued expert's output must **exactly equal the sum of its members' outputs**. This is a unit test.

### Implementation

For each MoE layer, store:
- `W1`: shape (16, h, d_model)
- `W3`: shape (16, d_model, h)
- `W2_full`: shape (H, H), one matrix holding all diagonal and cross blocks
- `router`: Linear(d_model → 16)

Tier masks on `W2_full`:
- Small: block-diagonal, 16 blocks of h×h
- Medium: block-diagonal, 8 blocks of 2h×2h (pairs 0-1, 2-3, …)
- Large: block-diagonal, 4 blocks of 4h×4h
- Dense: no mask

Routing at tier g (group size 1, 2 or 4; Dense has no routing):
- Group logit = mean of the members' router logits. A single router then serves all tiers.
- Pick the top-1 group and scale the expert output by its softmax gate probability, so gradients reach the router.
- Add a Switch-style load-balancing loss (coefficient about 0.01) at the active tier.

Training mechanics:
- Before a phase unlocks a tier, keep that tier's cross-blocks at zero and frozen. Zero their gradients, or apply the mask in the forward pass.
- Prefer grouped matmuls over the selected group's slice to a masked H×H multiply. Masking is fine for a first version.
- Report FLOPs analytically.
- **Log the chosen expert of every validation token**, for each layer and tier. The specialization analysis depends on it.

## Model

Decoder-only transformer, pre-LayerNorm, GPT-2 BPE tokens (`tiktoken`, vocabulary 50,257), context 512. These sizes were computed in advance:

| d_model | Layers | H = 4·d_model | h = H/16 | Total = Dense active | Small active | Medium active | Large active |
|---|---|---|---|---|---|---|---|
| 1536 | 14 | 6144 | 384 | 1002M | 228M | 251M | 309M |

Active counts include the token embedding. The code prints them; check them against the table.

## Data: 32 hand-picked WikiText-103 articles

- **Source:** Hugging Face `Salesforce/wikitext`, config `wikitext-103-raw-v1`, train split.
- **Extracting an article:** an article starts at a top-level ` = Title = ` line, with a single `=` on each side. It runs until the next top-level title. Titles are matched exactly as written below. WikiText adds spaces around brackets and punctuation and writes hyphens as `@-@`, as in `Triton ( moon )`.
- **Each title must match exactly one article.** Some WikiText titles occur twice, so the code asserts this.
- **Hierarchy:** 4 areas × 4 topics × 2 training articles = 32, plus 1 **unseen** article per topic that is never trained on and is only used to probe routing. If the experts specialize cleanly, one would expect roughly: 16 Small experts ↔ 16 topics, 8 Medium ↔ topic pairs, 4 Large ↔ 4 areas. That alignment is what we're looking for, not something to force.
- **Size:** the 32 training articles hold 124,200 words, roughly 160k GPT-2 tokens; the code prints the real count. Each article has 2,691–4,850 words, and each area 29–32k words.
- **Split:** the first 90% of each training article's tokens for training, the last 10% for validation.
- The same list is in `data/articles.yaml`.

| Area | Topic | Train article 1 | Train article 2 | Unseen article |
|---|---|---|---|---|
| Science | Astronomy | Triton ( moon ) | Proxima Centauri | Haumea |
| Science | Chemistry | Antimony | Tungsten | Osmium |
| Science | Birds | Alpine chough | Mistle thrush | Brolga |
| Science | Tropical cyclones | Hurricane Carla | Typhoon Karen | Hurricane Iniki |
| Sport | Association football | Shay Given | Marouane Chamakh | Jimmy Speirs |
| Sport | American football | Lou Groza | Marion Motley | Ryan Leaf |
| Sport | Cricket | Joe Darling | Archie Jackson | Colin McCool |
| Sport | Baseball | Hoyt Wilhelm | Herb Pennock | Joe Nathan |
| Music | Opera | Agrippina ( opera ) | Robert le diable | Orfeo ed Euridice |
| Music | Composers | Jane Joseph | Joseph Parry | Leo Ornstein |
| Music | Pop singles | Cater 2 U | California King Bed | Loverboy ( Mariah Carey song ) |
| Music | Rock albums | Modern Life Is Rubbish | Ocean Rain | South of Heaven |
| Film, TV and games | Video games | Guitar Hero ( video game ) | Yoshi 's Island | Blue Dragon |
| Film, TV and games | TV episodes | Trials and Tribble @-@ ations | I Am Unicorn | Fishsticks ( South Park ) |
| Film, TV and games | Films | When Harry Met Sally ... | Tucker : The Man and His Dream | 2012 ( film ) |
| Film, TV and games | Soap opera characters | Gilly Roach | Toyah Battersby | Sunny Lee |

The topics in each area are deliberately close:
- four sports, all told through player biographies
- four kinds of music writing
- four kinds of screen and game writing

So area-level routing (Large) should be easier to see than topic-level routing (Small). Two extra checks are worth reporting:
- whether Small separates topics that share a format, such as the sport biographies, or only the areas
- whether opera and soap-opera tokens get mixed up, since both contain the word "opera" but sit in different areas

**Expect memorization.** 1B parameters on about 160k tokens will memorize the training text. Validation loss on held-out text measures little general skill. Use it to compare tiers and runs against each other, and put the weight of the conclusions on routing specialization and on how fast each run's training loss falls.

## Hardware, memory and precision

Target machine: a Windows laptop with an RTX 4070 Laptop GPU (8 GB).

Mixed precision alone doesn't make 1B fit. Standard mixed precision keeps fp32 master weights plus Adam state, about **16 GB** at 1B. Instead:

- **bf16 autocast** for compute, and **bf16 weights and gradients**.
- **First choice:** `torchao.optim.AdamW8bit` with `bf16_stochastic_round=True`, with everything on the GPU. That's about 6 GB, plus activations.
- **If that runs out of memory:** keep bf16 weights and gradients on the GPU (about 4 GB) and the optimizer in CPU RAM via `torchao.optim.CPUOffloadOptimizer`. Fall back to `bitsandbytes` 8-bit AdamW if torchao won't install cleanly.
- Gradient checkpointing, micro-batch 1–2 at context 512, and gradient accumulation to about 16k tokens per optimizer step.
- Record peak GPU memory for every run. If nothing fits, report it and stop. Don't shrink the model silently.
- `torch.compile` and Triton may not work on native Windows. Compile is off by default.

## Setup

**Use PyTorch on the GPU from the conda `base` environment:**

- Run everything in `base` (`conda activate base`).
- Don't create a new environment, and don't install, upgrade or reinstall `torch`.
- First check the GPU: print `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, the GPU name and its memory.
- **If `torch.cuda.is_available()` is False, stop and report.** Don't fall back to the CPU.
- Install only the other packages needed into `base`: `datasets`, `pyarrow`, `numpy`, `matplotlib`, `pyyaml`, `pytest`, `tiktoken`, `scikit-learn` (for NMI), and `torchao` or `bitsandbytes`.
- Afterwards, check that `torch.__version__` hasn't changed. If a package tries to replace torch, install it with `--no-deps` or stop and report.
- All code uses `device = "cuda"`.
- Start with a smoke test of a few minutes: a few steps of every run type at full size, measuring tokens/s, seconds per optimizer step and peak memory. Then fix the token budget.

## Time budget: about 30 minutes for the whole suite

Estimates at 12–20 TFLOP/s effective, before the optimizer step's own overhead. They were worked out for 151k tokens; the chosen set is about 160k, so add roughly 6%.

| Run type | Tokens/s | One pass over the 32 articles |
|---|---|---|
| Dense | 1.7–2.9k | 52–87 s |
| Large | 5.6–9.4k | 16–27 s |
| Medium | 6.9–11.5k | 13–22 s |
| Small | 7.6–12.7k | 12–20 s |

The 30 minutes split into 7 runs gives about 4.3 min each. That's roughly 3–5 passes for Dense, and more for the tiers.

The optimizer touches all 1B parameters every step, whichever tier is active. That overhead can be large, especially with CPU offload, so:
- Measure tokens/s and seconds per optimizer step in the smoke test.
- **Give every run the same token budget** (start at about 3 passes, roughly 480k tokens), sized so the suite fits in about 30 min.
- If it can't fit, report the measured times and propose a smaller budget before running.

## Experiments (equal token budgets)

1. **Dense baseline:** the fully glued model, trained from scratch.
2. **Progressive:** Small, then Medium with pair cross-blocks starting at zero, then Large with quad cross-blocks starting at zero. Split the budget 4 : 2 : 1, for example. Optionally add a short Dense phase.
3. **Progressive with mixed tiers:** same schedule, but each batch samples one tier from those unlocked so far, so the shared weights keep serving all tiers.
4. **From-scratch tiers:** Small, Medium and Large, each trained alone.
5. **No-glue baseline:** top-4 of 16 sub-experts chosen freely, with only the block-diagonal W2.
6. (Optional) **Re-paired gluing:** after the Small phase, compare each sub-expert's routing profile across topics, and reorder the sub-experts so that similar ones become glue partners. Then continue as in experiment 2. Fixed pairs (0-1, 2-3, …) needn't match what Small learned, and this tests whether that matters.

## What to measure

- **Specialization:** for each tier and layer, the normalized mutual information and purity between the chosen expert and three labels: article, topic and area. Compare each with a shuffled-label baseline.
- **Hierarchy:** whether each Medium and Large expert's tokens concentrate in one topic or area, and whether Small experts that are glued together share a topic.
- **Unseen articles:** whether routing on them follows the topic of the training articles.
- **Heatmaps** of expert against topic, one per tier, for a middle layer and the last layer.
- **Loss:** training and validation loss against tokens and against training FLOPs, for every run and tier, with Dense as the reference.
- **Forgetting:** whether Small gets worse after the Medium and Large phases, in the shared weights of experiments 2 and 3.
- **Cost:** throughput and peak memory for each run.

Published MoE language models often route by token type or syntax more than by topic, so a null result on topic specialization is plausible. Report it plainly, along with what the experts do seem to track (for example punctuation, numbers or names).

## Repo layout

```
glued_moe/
  model.py        # transformer + GluedMoE layer, tier masks, router, dense mode
  data.py         # extract the listed articles, tokenize, train/val split
  train.py        # phases, tier sampling, 8-bit/offloaded optimizer, logging
  eval.py         # per-tier loss, routing logs, NMI/purity, heatmaps
  flops.py        # analytic per-tier params and FLOPs
configs/          # base.yaml + one YAML per experiment
data/articles.yaml
tests/
  test_glue.py    # zero cross-blocks => glued output == sum of members (+ routed forward vs reference)
  test_masks.py   # each tier's mask has the right block structure
results/
  summary.csv     # one row per run x tier
  *.png           # heatmaps, loss curves, NMI plots
  expert_tokens.md
  suite_log.txt   # full training log of the suite
  runs/<run>/     # metrics.json, train_log.csv, eval_log.csv (routing.npz is git-ignored)
README.md
```

## How to run

From the conda `base` environment (the torch there is 2.6.0+cu124, left untouched):

```powershell
pip install scikit-learn narwhals bitsandbytes==0.45.5 --no-deps
```

```powershell
python -m pytest -q tests
```

```powershell
python -m glued_moe.train --smoke
```

```powershell
python -m glued_moe.train --all
```

`--smoke` times a few full-size optimizer steps of every run type. `--all` trains the 8 runs and then runs the analysis (`python -m glued_moe.eval`), which writes `results/summary.csv` and the plots. A single experiment runs with `python -m glued_moe.train configs/progressive.yaml`.

## What actually ran (deviations from the brief)

- **Environment.** conda `base`: Python 3.11, torch 2.6.0+cu124, CUDA available, RTX 4070 Laptop GPU with 8.0 GB. torch was not changed. Installed: scikit-learn (and its `narwhals` dependency), torchao 0.9.0 and bitsandbytes 0.45.5, all with `--no-deps`. The other packages were already there.
- **Optimizer: bitsandbytes `AdamW8bit`, not torchao.** torchao's 8-bit AdamW compiles its step with `torch.compile`, which needs Triton, and Triton is not available on native Windows. bitsandbytes has no bf16 stochastic rounding, so updates smaller than half a bf16 ulp are lost. That mostly freezes the LayerNorm gains (value ≈ 1) late in the schedule. The minimum LR is 20% of peak to limit this. Everything (bf16 weights and grads, 8-bit Adam state) fits on the GPU: peak **5.9–6.2 GB allocated, 7.0 GB reserved**. No CPU offload was needed.
- **4,096 tokens per optimizer step** (micro-batch 8 × 512, no accumulation) instead of ~16k. At 16k, 480k tokens would be only ~29 optimizer steps, and an optimizer step costs only 0.13–0.2 s. The first full-size attempt (8k tokens/step, lr 1e-3) was unstable: the loss spiked to 18, and the routers collapsed, with one expert taking 50–100% of the tokens in most layers. **lr 5e-4** (10% warmup, cosine down to 20%) at 4k tokens/step trained smoothly with balanced experts. That gives 117 steps per run.
- **Token budget: 480k tokens per run** (479,232 = 117 × 4,096), the same for every run. The 32 training articles are **144.3k GPT-2 tokens** (the brief estimated ~160k), so the 90% train split is 129.9k tokens and each run makes **3.7 passes**. The validation split is 14.5k tokens and the unseen articles are 63.0k. All 48 titles matched exactly one WikiText article.
- **Smoke test** (full size, before fixing the budget): Dense 2.7k tok/s, Small 4.3k, Medium 5.8k, Large 5.4k, top-4 5.7k, at 6–16 model TFLOP/s. Small is slowest because its 16 small expert matmuls run one after another. Measured throughput in the real runs is in the table below.
- **Model.** As specified: d_model 1536, 14 layers, 12 heads, H = 6144, h = 384, tied embeddings. Learned position embeddings add 0.79M parameters (**1003.3M total**). Active parameters match the brief's table: Small 228.3M, Medium 251.0M, Large 308.8M, Dense 1002.1M (top-4 no-glue: 284.1M).
- **Grouped matmuls, not a masked H×H multiply.** Each token's group gets one gather of its W1/W2/W3 slices, then a loop over groups. A tier's not-yet-unlocked cross-blocks get exactly zero gradient, and the masks are also re-applied after every optimizer step, so locked blocks stay exactly zero. W2 blocks that start random use std 1/√(fan-in): 1/√h for Small-first runs, 1/√(g·h) for a tier trained from scratch, 1/√H for Dense. Blocks unlocked later start at zero.
- **Re-paired gluing** (experiment 6) changes only a per-layer sub-expert permutation. The weights and the 8-bit optimizer state stay where they are. Pairing is greedy on the cosine similarity of the sub-experts' topic profiles, using 32k training tokens routed at Small after the Small phase. Pairs are then merged into fours the same way.
- **Mixed tiers** (experiment 3) samples a tier per micro-batch, which here is per optimizer step. The progressive runs have no optional Dense phase.
- **FLOPs** are model FLOPs, 6·N_active + 6·L·T·d per token. Gradient-checkpoint recompute is not counted.
- **Every run is evaluated at every tier**, so one can see whether a single-tier model can be read out at another tier. The Dense run's router never receives a gradient, so its "routed" numbers come from a random router reading a dense-trained residual stream.
- **One seed per run.** Differences below about 0.05 nats in loss, or 0.005 in NMI, should be treated as noise.

## Results

All losses are cross-entropy in nats per token. "val" is the held-out last 10% of each training article, and "unseen" is the 16 never-trained articles. Bold marks the tier(s) a run trained.

### Loss, compute and cost

Validation loss at the end of each run:

| run | trained tiers | Small | Medium | Large | Dense | top-4 | train FLOPs | train time | tok/s | peak GPU mem (alloc / reserved) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | dense | 8.43 | 8.90 | 10.61 | **6.76** | – | 2.91e15 | 236 s | 2027 | 5.92 / 6.57 GB |
| progressive | small → medium → large | **7.01** | **6.95** | **6.90** | 7.44 | – | 7.40e14 | 108 s | 4433 | 5.85 / 7.00 GB |
| progressive_mixed | small → +medium → +large | **6.95** | **6.96** | **7.01** | 7.35 | – | 7.10e14 | 111 s | 4299 | 5.85 / 7.00 GB |
| progressive_repaired | small → medium → large | **7.00** | **7.01** | **6.96** | 7.69 | – | 7.40e14 | 120 s | 3981 | 6.21 / 7.00 GB |
| scratch_small | small | **6.84** | 7.10 | 7.65 | 7.77 | – | 6.88e14 | 113 s | 4226 | 5.85 / 7.00 GB |
| scratch_medium | medium | 6.99 | **6.81** | 13.68 | 9.70 | – | 7.53e14 | 114 s | 4198 | 5.85 / 7.00 GB |
| scratch_large | large | 7.77 | 7.44 | **6.83** | 7.77 | – | 9.20e14 | 118 s | 4076 | 5.85 / 7.01 GB |
| noglue | top-4 of 16 | 6.95 | 7.70 | 7.61 | 7.83 | **6.89** | 8.48e14 | 146 s | 3287 | 5.95 / 7.02 GB |

Train time excludes evaluation. The whole suite, including the periodic and final evals, took 22.6 min. `results/summary.csv` also has the end-of-run training loss and the unseen loss of every tier.

![Training loss](results/train_loss.png)

*Training loss of every run against tokens (top left) and model FLOPs (top right). Bottom: the progressive runs, coloured by the tier each step trained; dashed lines are phase boundaries.* The memorization phase hasn't been reached. Loss plateaus at about 7.6, roughly the unigram level, for the first ~80k tokens, then falls to 6.0–6.4 by the end. Per token Dense learns fastest, ending at 6.0 train / 6.76 val. Per FLOP it is far behind: it spends ~4× the compute of a tier run, and at 9.7e14 FLOPs, about what the tier runs use in total, its validation loss was still 7.19. The two bumps (noglue at ~120k tokens, progressive_repaired at ~160k) are transient loss spikes that recover.

![Validation loss](results/loss_curves.png)

*Validation loss during training for each tier, for the runs that trained it, against tokens (top) and FLOPs (bottom). Dashed: Dense.*

### Specialization

NMI between the chosen expert and each label, averaged over the 14 layers, on validation tokens. In brackets: the same with the labels shuffled. "Token type" is a 6-way label: whitespace/newline, punctuation, number, Capitalized word, lowercase word, other. Usage entropy is the normalized entropy of expert loads (1 = perfectly balanced).

| run / tier | NMI article | NMI topic | NMI area | NMI token type | purity topic | purity area | usage entropy |
|---|---|---|---|---|---|---|---|
| progressive / small | 0.021 (0.004) | 0.017 (0.002) | 0.010 (0.001) | **0.193** (0.001) | 0.099 (0.084) | 0.294 (0.272) | 0.55 |
| progressive / medium | 0.013 (0.003) | 0.010 (0.002) | 0.005 (0.000) | **0.163** (0.001) | 0.094 (0.085) | 0.285 (0.269) | 0.69 |
| progressive / large | 0.012 (0.001) | 0.010 (0.001) | 0.006 (0.000) | **0.130** (0.000) | 0.093 (0.082) | 0.285 (0.267) | 0.77 |
| progressive_mixed / small | 0.023 (0.005) | 0.015 (0.003) | 0.005 (0.001) | **0.158** (0.001) | 0.102 (0.085) | 0.289 (0.271) | 0.74 |
| progressive_mixed / medium | 0.014 (0.003) | 0.010 (0.001) | 0.004 (0.000) | **0.160** (0.001) | 0.095 (0.083) | 0.282 (0.270) | 0.76 |
| progressive_mixed / large | 0.006 (0.002) | 0.004 (0.001) | 0.002 (0.000) | **0.104** (0.000) | 0.088 (0.083) | 0.275 (0.268) | 0.80 |
| progressive_repaired / small | 0.016 (0.004) | 0.011 (0.003) | 0.005 (0.001) | **0.172** (0.001) | 0.096 (0.084) | 0.287 (0.269) | 0.56 |
| progressive_repaired / medium | 0.013 (0.003) | 0.009 (0.002) | 0.004 (0.001) | **0.157** (0.001) | 0.096 (0.083) | 0.284 (0.269) | 0.73 |
| progressive_repaired / large | 0.007 (0.002) | 0.005 (0.001) | 0.003 (0.000) | **0.119** (0.000) | 0.091 (0.083) | 0.280 (0.267) | 0.82 |
| scratch_small / small | 0.029 (0.005) | 0.022 (0.003) | 0.010 (0.001) | **0.168** (0.001) | 0.110 (0.086) | 0.307 (0.273) | 0.84 |
| scratch_medium / medium | 0.032 (0.003) | 0.026 (0.002) | 0.016 (0.000) | **0.120** (0.001) | 0.107 (0.083) | 0.318 (0.270) | 0.84 |
| scratch_large / large | 0.007 (0.001) | 0.006 (0.001) | 0.002 (0.000) | **0.096** (0.000) | 0.091 (0.082) | 0.276 (0.268) | 0.90 |
| noglue / top-4 (top-1 choice) | 0.014 (0.004) | 0.009 (0.003) | 0.005 (0.001) | **0.159** (0.001) | 0.095 (0.085) | 0.286 (0.270) | 0.65 |
| dense / large, *untrained random router* | 0.097 (0.001) | 0.063 (0.001) | 0.028 (0.000) | 0.043 (0.000) | 0.119 (0.082) | 0.317 (0.267) | 0.75 |

![Expert against topic, progressive_mixed](results/heatmap_progressive_mixed.png)

*P(expert | topic) for the progressive_mixed weights at every tier, layers 7 and 13. Rows are grouped by area. Every topic spreads over the experts in almost the same way, so the rows look alike. The other runs look the same: `results/heatmap_<run>.png`.*

![NMI per layer](results/nmi_by_layer.png)

What the experts track instead (`results/expert_tokens.md`, progressive_mixed, layer 7). At Large, expert 2 takes determiners and closing brackets (*the, a, The, ), his, an*) and expert 3 takes commas, *and* and quotes. Expert 0 takes prepositions (*of, in, for, as, on, by*) and expert 1 takes sentence ends and newlines. The Small experts split the same way at finer grain: one for prepositions and commas, one for articles, one for full stops and newlines, one for *and / was / is*.

Further checks, on the trained tiers, with shuffled baselines in brackets:

| run / tier | topic NMI within Science | within Sport | within Music | within Film/TV/games | unseen NMI topic | unseen topic acc. (chance 6%) | unseen area acc. (chance 25%) |
|---|---|---|---|---|---|---|---|
| progressive / small | 0.011 (0.002) | 0.017 (0.003) | 0.019 (0.002) | 0.012 (0.002) | 0.009 (0.001) | 12% | 50% |
| progressive / large | 0.009 (0.001) | 0.013 (0.001) | 0.010 (0.001) | 0.005 (0.001) | 0.006 (0.000) | 31% | 56% |
| progressive_mixed / small | 0.018 (0.003) | 0.013 (0.003) | 0.018 (0.003) | 0.017 (0.003) | 0.007 (0.001) | 6% | 50% |
| progressive_mixed / large | 0.005 (0.001) | 0.005 (0.001) | 0.005 (0.001) | 0.004 (0.001) | 0.002 (0.000) | 12% | 50% |
| scratch_small / small | 0.022 (0.003) | 0.023 (0.003) | 0.020 (0.003) | 0.015 (0.003) | 0.011 (0.001) | 12% | 50% |
| scratch_medium / medium | 0.021 (0.002) | 0.036 (0.002) | 0.019 (0.002) | 0.012 (0.002) | 0.017 (0.000) | 19% | 50% |
| scratch_large / large | 0.008 (0.001) | 0.006 (0.001) | 0.007 (0.001) | 0.005 (0.001) | 0.004 (0.000) | 12% | 44% |

Unseen accuracy classifies each of the 16 unseen articles by the nearest topic (or area) centroid of its routing histogram, concatenated over layers. With only 16 articles, these percentages are noisy.

Do glued Small experts share a topic? This compares the cosine similarity between the topic profiles of Small experts that are glue partners, at the end of the run, with Small experts in different groups:

| run | pair partners | non-partners | quad partners | non-partners |
|---|---|---|---|---|
| progressive | 0.775 | 0.731 | 0.751 | 0.728 |
| progressive_mixed | 0.715 | 0.744 | 0.725 | 0.747 |
| progressive_repaired | 0.659 | 0.681 | 0.674 | 0.680 |
| scratch_small (pairs never glued) | 0.797 | 0.792 | 0.789 | 0.794 |

### Progressive phases and forgetting

![Progressive phases](results/progressive_phases.png)

*Validation loss of each tier in the shared weights across the phases (dashed lines are phase boundaries). Dotted lines are each tier's from-scratch result.*

Small's validation loss in `progressive` was 7.13 / 7.09 / 7.05 / 7.01 at steps 57 / 77 / 97 / 116. The Small phase ends at step 67, so **Small kept improving while only Medium and then Large were trained.** Medium moved from 6.93 to 6.95 during the Large phase, which is within noise. In `progressive_mixed` the curves for Small and Medium are almost on top of each other.

### Plain answers

1. **Do the experts pick up the topics? Barely. They pick up token type.** Topic NMI is 0.004–0.026, which is 4–13× the shuffled baseline but tiny in absolute terms. Topic purity is only 1–3 points above chance (for example 0.110 vs 0.086 for scratch_small). Token-type NMI is 0.10–0.19, roughly 5–25× the topic NMI in every trained run. The experts are function-word, punctuation and determiner experts, which is the null result the brief anticipated.
   - Small separates the four same-format sport biographies about as weakly as it separates the topics in any other area (within-Sport topic NMI 0.013–0.023 at Small vs 0.003 shuffled).
   - Routing on unseen articles carries a faint topic signal (NMI 0.002–0.017 vs ≤0.001 shuffled; nearest-centroid area accuracy around 50% vs 25% chance), but no tier classifies unseen articles reliably.
   - The opera / soap-opera check is **inconclusive**. The word "opera" occurs 36 times in the Opera validation and unseen text but only once in the soap-opera text. At the topic level, Opera and Soap-opera tokens share 88–97% of their routing distribution, as expected when routing ignores topic.
   - **Telling side result:** the Dense run's untrained random router, reading Dense's residual stream, has *higher* article and topic NMI (0.097 / 0.063) than any trained router. The topic information is present in the hidden states, but the trained routers, under load balancing, choose to split on token type instead.
2. **Does gluing follow that structure? No.** Large experts don't line up with areas: area NMI is 0.002–0.006 and area purity 0.275–0.285 against a 0.267 baseline. Glue partners are not more topic-similar than non-partners (0.715–0.775 vs 0.681–0.747). Re-pairing sub-experts by their topic profiles (experiment 6) didn't make the groups more coherent, and it didn't improve loss either (7.00 / 7.01 / 6.96 vs 7.01 / 6.95 / 6.90). The fixed pairs are as good as learned ones, because there is little topic structure to align with.
3. **Does progressive training reach a tier's from-scratch loss with less compute? Not quite.** The comparisons below are at equal training FLOPs (7.40e14, interpolated on the from-scratch curves):
   - **Large** is closest. Progressive reaches 6.90, against scratch_large's 6.88 at the same compute. Its final 6.83 used 24% more FLOPs. So progressive gets within ~0.03 nats, having trained the Large glue for only 70k tokens.
   - **Medium:** 6.95 vs 6.81.
   - **Small:** 7.01 vs 6.84 (scratch_small used *fewer* FLOPs, 6.88e14).

   The schedule spends most tokens at Small, so the final tier catches up quickly while the earlier ones fall behind their specialists. With one seed and 117 steps this is indicative only. Separately, the glued 4h×4h expert (scratch_large, 6.83 val) is ~0.02–0.05 nats better than the no-glue top-4 of 16 at equal FLOPs (6.85 interpolated vs 6.89). The glue earns a little, but the gap is within noise.
4. **Can one set of weights serve all tiers? Yes, and this is the clearest positive result.** progressive_mixed serves Small / Medium / Large at 6.95 / 6.96 / 7.01, within 0.06 nats of each other and 0.11–0.18 behind each tier's own from-scratch model. Plain progressive (7.01 / 6.95 / 6.90) also serves all three, because unlocked glue starts at zero and earlier tiers are never overwritten. **There was no forgetting:** Small improved during the later phases. Models trained at one tier do not transfer to another:
   - scratch_small read at Large: 7.65
   - scratch_large read at Small: 7.77
   - scratch_medium read at Large: 13.7, because two independently trained pairs are summed with no glue

   A Dense-trained model sliced into tiers is worse still (8.4–10.6).

## Is the idea new? Related work

**Short answer: as far as a literature search in December 2026 could tell, the combination is new, but each ingredient has close precedents.** No paper turned up that does all three of these together:
1. builds an MoE whose fine experts are **glued in fixed groups into coarser experts through learned dense cross-connections between their hidden layers**. This is why each expert here has two hidden layers: with one, gluing would add nothing.
2. lets the **same checkpoint run at a chosen expert granularity** (Small, Medium, Large or Dense), with one router serving every tier through group-mean logits.
3. trains **fine-to-coarse**, unlocking each tier's glue from exactly zero so that each new tier starts as the sum of its members.

The nearest neighbours, and how they differ:

| Work | What it shares with glued-moe | How it differs |
|---|---|---|
| **Recursive Block-Diagonal Coupling (RBDC)** [16] | Almost the same growth mechanism. Narrow models are trained first, then coupled pairwise into a block-diagonal wide model whose off-diagonal blocks start at zero and are trained, recursively (quarter → half → full width). | Dense vision models, not an MoE. There is no router, and the narrow models are scaffolding for one final wide model rather than tiers served from one checkpoint. |
| **MoSE: Mixture of Slimmable Experts** [14] | An MoE whose compute can be chosen at inference from one checkpoint, by running each routed expert at a chosen width. | Widths are nested *prefixes* of a single expert's hidden units (slimming inside an expert), not separate experts glued together. No cross-connections between experts, and no fine-to-coarse schedule. |
| **Matryoshka MoE (M-MoE)** [13] | Elastic MoE inference with a coarse-to-fine structure learned in training. | Elastic in the *number* of top-k experts. This is closer to the no-glue top-4 baseline here (experiment 5) than to gluing, and experts don't fuse into bigger ones. |
| **Mixture of Nested Experts (MoNE)** [12] | A router chooses among experts of different sizes that share weights. | The experts are nested MatFormer-style slices of one network, picked per token for vision. No glue. |
| **MatFormer** [5], **Flextron** [6], **Slimmable networks** [3], **Once-for-All** [4] | Many model sizes in one set of weights, selected at deployment. | Dense nested sub-networks: smaller models are slices of bigger ones. Glued-moe builds bigger experts *from* smaller ones and keeps the MoE sparsity. |
| **Net2Net** [7] and function-preserving growth | Growing a network while initially preserving its function (here: zero-initialized glue). | Generic widening or deepening of dense networks. Not MoE tiers. |
| **Sparse upcycling** [8] | Reuses trained weights to start a model of a different shape. | Goes dense → MoE by copying an FFN into experts. Glued-moe goes fine experts → coarse experts within an MoE. |
| **Fine-grained MoE** (DeepSeekMoE [9], granularity scaling laws [10]) | Treats expert size (granularity) as the key design variable. | Granularity is fixed when training starts. Here it is a dial at inference. |
| **Expert merging** (e.g. SLEM [17]) | Combines experts into fewer, larger ones. | Post-hoc compression of a trained MoE. No learned cross-connections, and no tier that keeps working at the original granularity. |
| **Grouped MoE (GMoE)** [18] | "Groups" in an MoE. | Splits the *hidden state* into low-dimensional groups, each with its own router and expert pool. Unrelated to gluing experts. |

**The routing result is expected, not new.** The OpenMoE authors found that routing depends mostly on token identity and not on context, which they call "context-independent specialization" [11]. The Mixtral paper found no clear topic specialization across Pile domains and more structure by syntax [15]. The finding here, token-type experts and almost no topic experts, matches both. It extends them to glued tiers: coarser experts inherit the same token-type split rather than forming topic or area experts.

**Caveat.** This was a set of targeted web searches (results mostly from arXiv, the ACL Anthology and conference pages) in December 2026, with the three closest papers checked against their abstracts and method sections. It can show that close neighbours exist, but it cannot prove that nobody has done exactly this, especially in work that is unpublished, non-English or not on arXiv. If you know of a closer match, please open an issue.

### Bibliography

1. N. Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
2. W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR 2022. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
3. J. Yu et al. *Slimmable Neural Networks.* ICLR 2019. [arXiv:1812.08928](https://arxiv.org/abs/1812.08928)
4. H. Cai et al. *Once-for-All: Train One Network and Specialize it for Efficient Deployment.* ICLR 2020. [arXiv:1908.09791](https://arxiv.org/abs/1908.09791)
5. Devvrit, S. Kudugunta, A. Kusupati et al. *MatFormer: Nested Transformer for Elastic Inference.* NeurIPS 2024. [arXiv:2310.07707](https://arxiv.org/abs/2310.07707)
6. R. Cai, S. Muralidharan et al. *Flextron: Many-in-One Flexible Large Language Model.* ICML 2024. [arXiv:2406.10260](https://arxiv.org/abs/2406.10260)
7. T. Chen, I. Goodfellow, J. Shlens. *Net2Net: Accelerating Learning via Knowledge Transfer.* ICLR 2016. [arXiv:1511.05641](https://arxiv.org/abs/1511.05641)
8. A. Komatsuzaki et al. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints.* ICLR 2023. [arXiv:2212.05055](https://arxiv.org/abs/2212.05055)
9. D. Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* ACL 2024. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
10. J. Krajewski et al. *Scaling Laws for Fine-Grained Mixture of Experts.* 2024. [arXiv:2402.07871](https://arxiv.org/abs/2402.07871)
11. F. Xue et al. *OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models.* ICML 2024. [arXiv:2402.01739](https://arxiv.org/abs/2402.01739)
12. G. Jain et al. *Mixture of Nested Experts: Adaptive Processing of Visual Tokens.* NeurIPS 2024. [arXiv:2407.19985](https://arxiv.org/abs/2407.19985)
13. Y. Wang et al. *Training Matryoshka Mixture-of-Experts for Elastic Inference-Time Expert Utilization.* EMNLP 2026. [arXiv:2509.26520](https://arxiv.org/abs/2509.26520)
14. N. Tastan et al. *MoSE: Mixture of Slimmable Experts for Efficient and Adaptive Language Models.* ICML 2026. [arXiv:2602.06154](https://arxiv.org/abs/2602.06154)
15. A. Q. Jiang et al. *Mixtral of Experts.* 2024. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
16. M. Henry et al. *Recursive Block-Diagonal Coupling for Resource-Efficient Training of Vision Models.* 2026. [arXiv:2605.23656](https://arxiv.org/abs/2605.23656)
17. *SLEM: Spectrum-Aware Latent Expert Merging.* 2026. [arXiv:2610.16484](https://arxiv.org/abs/2610.16484)
18. C. Wang et al. (Meituan LongCat Team). *Grouped Mixture-of-Experts.* 2026. [arXiv:2611.36205](https://arxiv.org/abs/2611.36205)

## Authors

Souradeep Nanda and Claude.

## Citation

If you use this work, please cite it. GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff), or use this BibTeX:

```bibtex
@software{nanda_glued_moe_2026,
  author  = {Nanda, Souradeep and {Claude}},
  title   = {glued-moe: One MoE, three tiers --- progressively glued experts sharing a single set of weights},
  year    = {2026},
  month   = {12},
  version = {0.1.0},
  url     = {https://github.com/Ghost---Shadow/glued-moe}
}
```

## License

[MIT](LICENSE)
