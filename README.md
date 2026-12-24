<div align="center">

# Zero

**Studying sample & compute efficiency in rules-only self-play reinforcement learning.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/version-v0.4%20(pre--1.0%20lab)-0E7C66?style=flat-square)](#research-status--open-hypotheses-v04)
[![Paper](https://img.shields.io/badge/Paper-Living%20PDF%20(23p)-111111?style=flat-square)](paper/main.pdf)

No human games &nbsp;·&nbsp; No opening book &nbsp;·&nbsp; No training-time tablebases &nbsp;·&nbsp; No hand-crafted material scores

*Read the full living research paper:* **[`paper/main.pdf`](paper/main.pdf)**

</div>

---

## Why This Repo Exists

Most hobby AlphaZero clones try to imitate DeepMind's loop and stop when the loss drops. That misses the interesting part.

AlphaZero learned chess from scratch with ~5,000 TPUs and ~44 million self-play games. Under **limited compute**, the same recipe exposes every failure mode that cluster-scale volume hides: value-head collapse on equal draws, broken credit assignment, catastrophic forgetting, silent representation mismatches, and evaluation loops that reward nothing real.

**Zero** is a research lab for understanding those failures firsthand and testing principled reinforcement learning improvements per unit of compute.

> **Central research question:** *How can principled RL choices — in representation, search, credit assignment, and curriculum design — improve the efficiency of rules-only self-play chess under limited compute, without human data or external game-specific oracles?*

`v1.0` is intentionally **reserved**. It will only be tagged when a clean, rules-only standard-start agent demonstrates sustained playing-strength gains without degenerate opening collapse.

---

## What We Have Actually Learned So Far

Every finding below is documented with exact logs, raw evaluation JSONs, and plots in **[`paper/main.pdf`](paper/main.pdf)**.

<p align="center">
  <img src="paper/figures/04_practice_vs_normal_threefold.png" width="88%" alt="Run #1 vs Run #2: repetition penalty eliminated endgame loops while leaving 32-piece openings at 99.5% threefold." />
</p>

| Finding | Evidence | Paper |
| --- | --- | --- |
| **STM perspective fixes color skew** | Switching to 180°-flipped `13×8×8` side-to-move planes balanced outcomes (`35.5%` W / `38.7%` B / `25.8%` D) vs. `42.0%` vs. `23.8%` skew under absolute planes. | Sec. 2.1 |
| **Throughput without draw/terminal honesty accelerates collapse** | Playout-cap randomization hit `1,000` games in `2h08m`, but `987/1,000` ended in equal threefold draws labeled `0` — collapsing value-sign accuracy from `21/50 → 3/50` (mean `V = -0.064`). | Sec. 3.3 |
| **Uniform practice penalties poison credit assignment** | Grading every ply of a failed K+Q/K+R endgame as `-0.35` taught *"queen up = losing"* (`0/20` mate exam; mean `V` fell to `-0.31`; `39/360` hung extra pieces). | Sec. 3.4 |
| **Endgame mastery holds without an oracle** | Stripping Syzygy from training, emptying replay, and applying a `-0.20` penalty on the repetition **initiator** raised mate exam `10/20 → 19/20` peak (`18/20` @1450; **K+R `2/9 → 8/9`**) and cut practice threefold `31.3% → 4.5%` — while 32-piece openings stayed `99.5%` threefold. | Sec. 4 |
| **Silent `13 → 20` zero-padding caused a fake "forgetting" cliff** | Loading unmodified `13`-plane Run #2 weights into a `20`-plane net dropped the mate exam **`18/20 → 6/20` with zero training**. Restoring `13` planes recovered `1/20 → 10/20` in the canary, isolating residual training-package drift. | Sec. 5 |

---

## Core Constraints (Hard Rules)

Every experiment obeys the same rules-only boundary (see [`paper/main.pdf`](paper/main.pdf), Table 1):

1. **Zero human data & zero external oracles in training** — no PGNs, no opening books, no tablebases writing labels (Syzygy is quarantined to `evaluate/oracle.py` for offline DTZ checks only).
2. **Honest representation** — strict exact-channel matching on checkpoint load (`13` planes in `v0.4`; no silent `13 → 20` zero-padding).
3. **Zero human chess values** — no material scores (`P=1, R=5, Q=9`) or `tanh(material)` adjudications anywhere in training or evaluation.
4. **Honest flat credit assignment** — checkmate `±1`, natural draws & 200-ply cap `0`, configurable initiator repetition penalty (`-0.20` default).
5. **Verify labels locally before long runs** — tiny synthetic games assert every terminal and reward invariant before compute is spent.

---

## Research Status & Open Hypotheses (`v0.4`)

To avoid confounded results, training is split into two non-overlapping profiles:

| Profile | Role | Start Distribution | Checkpointing |
| --- | --- | --- | --- |
| **`B0` Baseline** | **Research control** (run first) | `100%` standard initial board, fresh init, gate OFF | Exact **`64` optimizer updates**/window |
| **Curriculum (`Run #4` lineage)** | **Experiment** (compared vs. `B0`) | Gated 4-tier piece staircase (`3–4 → 6–10 → 14–20 → 32`) | Epoch-based iteration |

**Current status:** `B0` baseline invariants passed **`9/9`** automated local checks (`3×64 = 192` updates, frozen champion SHA-256 verified, `94` unit tests green). The full `B0` run is **ready, not yet launched**.

**Open hypotheses tracked in [`paper/main.pdf`](paper/main.pdf) (Table 12):**
- **H1** — Measure the unconfounded standard-start `B0` learning curve (score rate vs. cumulative optimizer updates).
- **H2** — Isolate the residual drift (`18/20 → 10/20`) seen in the restored `13`-plane `v0.4` canary.
- **H3** — Compare pure `0.0` draws vs. `-0.20` initiator repetition penalty on opening play from identical fresh init.
- **H4** *(core RQ)* — Test whether an adaptive/gated curriculum beats `B0` in strength **per optimizer update**.
- **H5** — Train a `20`-plane rule-state encoder **from scratch** (never zero-padded) against `13`-plane `B0`.

---

## Architecture (`v0.4`)

- **Encoder:** `13×8×8` STM tensor (6 own pieces, 6 opponent pieces, 1 color plane; `180°` flip via `sq ^ 63` when Black to move).
- **Action space:** `73×64 = 4,672` AlphaZero-style move encoding with illegal-move masking.
- **Network (`ZeroNet`):** `8` ResBlocks, `256` hidden channels, **`10,096,199` parameters**; `LeakyReLU(0.01)` + `tanh` value head to prevent dead units on draw-heavy runs.
- **Search (`MCTS`):** PUCT (`c_puct=1.25`), `128` full sims/move, single-application Dirichlet root noise, subtree reuse, and in-tree twofold pruning.
- **Loss & optimizer:** Entropy-regularized policy CE (`β=0.01`) + weighted value MSE (`late × surprise`), Adam (`lr=1e-3`, `wd=1e-4`), `CosineAnnealingWarmRestarts`, 10-file sliding replay window.

---

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# Run the unit test suite (94 tests)
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q

# Dry-run the B0 baseline control (prints exact command, does not launch)
ZERO_BASELINE_CONFIRM=0 bash scripts/baseline_cook.sh          # local
ZERO_BASELINE_CONFIRM=0 bash scripts/kaggle_baseline.sh        # remote GPU

# Fixed offline evaluations (never touch training labels)
PYTHONPATH=src .venv/bin/python -m zero.evaluate.mate_exam --model path/to/weights.pt
PYTHONPATH=src .venv/bin/python -m zero.evaluate.benchmark --model path/to/weights.pt
PYTHONPATH=src .venv/bin/python -m zero.evaluate.mate_exam --model path/to/weights.pt --syzygy path/to/syzygy

# Play Zero in the terminal (random weights unless a checkpoint is loaded)
PYTHONPATH=src .venv/bin/python -m zero.play
```

---

## Repository Layout

```text
paper/             living LaTeX research paper (main.tex, sections/, figures/, main.pdf)
src/zero/
  game/            rules wrapper, 13-plane STM encoder, 4,672 action encoder
  model/           ZeroNet dual-head ResNet (10.1M params)
  mcts/            PUCT search, subtree reuse, twofold pruning
  selfplay/        self-play worker, flat rule-based labels, staircase & gate
  train/           replay buffer, entropy-regularized policy + value loss
  evaluate/        color-paired arena, mate exam, 50-pos tactics, offline Syzygy DTZ
  hardware/        thermal guard
scripts/           baseline & curriculum launchers, validation harness
kaggle/            CLI smoke-test bundle (see kaggle/README.md)
tests/             unit & baseline invariant tests (94 passing)
docs/              source-backed research reference notes
```

---

## Reading & References

- Silver et al. (2017/2018) — *Mastering Chess and Shogi by Self-Play*, [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)
- Wu (2019) — *Accelerating Self-Play Learning in Go* (KataGo), [arXiv:1902.10565](https://arxiv.org/abs/1902.10565)
- Björnsson, Jónsson & Jónsson (2023) — *Expediting Self-Play Learning in AlphaZero-Style Game-Playing Agents* (ECAI 2023), [doi:10.3233/FAIA230279](https://doi.org/10.3233/FAIA230279)
- West, Maire, Browne & Denman (2020) — *Improved Reinforcement Learning with Curriculum*, [arXiv:1903.12328](https://arxiv.org/abs/1903.12328)
- Joshi (2025) — *Search-Contempt*, [arXiv:2504.07757](https://arxiv.org/abs/2504.07757)
- Kirkpatrick et al. (2017) — *Overcoming Catastrophic Forgetting in Neural Networks* (PNAS)
- Bengio et al. (2009) — *Curriculum Learning* (ICML) · Florensa et al. (2017) — *Reverse Curriculum Generation*, [arXiv:1707.05300](https://arxiv.org/abs/1707.05300)
- Sutton & Barto (2018) — *Reinforcement Learning: An Introduction* (2nd ed.)

---

<div align="center">
<sub>Personal RL research lab · Built by Bemnet Mussa · Weights and raw run data are kept out of git.</sub>
</div>
