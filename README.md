<div align="center">

# Zero

**Learn reinforcement learning by building an AlphaZero-style loop — chess from the rules alone.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/status-v4.1%20learning%20lab-0E7C66?style=flat-square)](#where-it-stands)
[![Author](https://img.shields.io/badge/Bemnet%20Mussa-research%20engineer-111111?style=flat-square)](https://github.com/BemnetMussa)

No human games · No opening book · No tablebase writing the homework  
The engine plays itself → you measure → you change one thing → you try again

```text
  rules  →  self-play  →  train  →  exam  →  repeat
```

Best case: a sharper practice rule.  
Worst case: you still understand self-play RL with your own hands.  
**Both count.**

<sub>Side project · Python package <code>zero</code></sub>

</div>

---

## Who this is for

| You want… | Zero helps you… |
| --- | --- |
| Feel how policy + value + MCTS fit together | Run the full cook, not only a notebook cell |
| See failure modes papers gloss over | Watch labels, curricula, and warm-starts break in real runs |
| Study without a dataset mountain | Train from rules only; exam with fixed boards |

Honest limits: no human games in training · Syzygy only offline after the fact · one clear experiment at a time when we can.

---

## What’s inside

| Piece | Job |
| --- | --- |
| **Board encoder** | How the net sees the position *(v4.1: 13 planes, side to move)* |
| **ResNet** | Shared body → policy logits + value |
| **MCTS** | Search as thinking time |
| **Self-play + gate** | Endings first; harder boards when the exam holds |
| **Mate exam** | Same 20 K+Q / K+R boards every time |
| **Pipeline** | Play → train → exam → checkpoint |

Laptop GPU day to day. Kaggle T4 for longer nights.

---

## Where it stands

> **Mate exam peak:** 18 / 20 on fixed K+Q · K+R boards *(rules-only labels)*  
> **Open problem:** full openings still shrug into threefold too often  
> **Current page:** **v4.1** — eyes that match the weights that can mate · no padded warm-start · curriculum gated so mixing every board size does not wipe checkmate

Not a chess.com rating. Not Stockfish. A lab notebook in code.

---

## Try it

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# Play (random net unless you load weights)
PYTHONPATH=src .venv/bin/python -m zero.play

# One cook
PYTHONPATH=src .venv/bin/python -m zero.pipeline \
  --no-tui \
  --output-dir ./checkpoints \
  --time-limit-hours 7.5

# Can it mate?
PYTHONPATH=src .venv/bin/python -m zero.evaluate.mate_exam \
  --model path/to/weights.pt
```

You are White. Type `e2e4` or `e4`. Quit with `q`.  
Weights are not in git (~40 MB).

<details>
<summary><strong>Kaggle — longer cook</strong></summary>

<br>

**Baseline (research control)** — standard starts, fresh init, no curriculum:

```bash
ZERO_BASELINE_CONFIRM=0 bash scripts/kaggle_baseline.sh   # dry-run
ZERO_BASELINE_CONFIRM=1 bash scripts/kaggle_baseline.sh   # launch
```

**Run #4 (curriculum experiment)** — gated staircase; do not mix with baseline:

```bash
bash scripts/kaggle_overnight.sh
```

Run #4: short canary first; overnight only if the mate exam holds.  
Seed Run #4 from a known-good Run #2 checkpoint (`weights_iter_1465.pt` or `ZERO_RESUME_FROM`), not a wiped canary. Baseline refuses that seed path.

</details>

---

## Measure

```bash
# Tactics (50 fixed boards)
PYTHONPATH=src .venv/bin/python -m zero.evaluate.benchmark \
  --model path/to/weights.pt

# Mate exam (20 fixed boards)
PYTHONPATH=src .venv/bin/python -m zero.evaluate.mate_exam \
  --model path/to/weights.pt

# Offline DTZ only — never used in training
PYTHONPATH=src .venv/bin/python -m zero.evaluate.mate_exam \
  --model path/to/weights.pt --syzygy path/to/syzygy
```

Same exam every time. That is how you stay honest with yourself.

---

## Layout

```text
src/zero/
  game/        rules, encoding, scoring
  model/       ResNet — policy + value
  mcts/        search
  selfplay/    self-play, curriculum, gate
  train/       joint policy + value loss
  evaluate/    arena, benchmark, mate exam
  hardware/    thermal guard
scripts/       Kaggle launcher
tests/         unit tests
```

---

## Reading while you build

- Silver et al., 2017 — [Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815)
- Wu, 2019 — [Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)
- Björnsson et al., 2023 — [Expediting Self-Play Learning in AlphaZero-Style Agents](https://doi.org/10.3233/FAIA230279)

---

<div align="center">

**Personal learning project.** Ask before you reuse it.

If you are learning the same way — start the loop, break something, read the exam.  
Glad you are here.

</div>
