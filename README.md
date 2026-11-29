# Zero

**Chess from the rules alone.**

No human games. No opening book. No tablebase inside training. Zero plays itself, keeps what wins, and discards what does not. Each generation has to earn the next.

```
rules  →  self-play  →  train  →  exam  →  next generation
```

Chess is the test bed. The project is a learning system that starts without external gameplay data and still improves — because if that works here, the same idea can apply to other deterministic board games the rules can describe.

Built by [Bemnet Mussa](https://github.com/BemnetMussa). One laptop GPU, Kaggle when a longer cook is needed. The advantage we are building is the learning rule, not a larger cluster.

> Formerly **Tabula**. Python imports remain `tabula`. The project and repository are **Zero**.

---

## What we are trying to accomplish

Strong game AIs usually lean on human data, massive compute, or both. Zero asks a different question: how far can self-play go when those crutches are removed on purpose?

| Common shortcut | Zero’s constraint | What that forces |
| --- | --- | --- |
| Human games and books | None in training | Play must emerge from outcomes |
| Large dedicated clusters | Not assumed | Every game has to teach |
| Tablebases / oracles in the loop | Offline exams only | Labels stay rules-honest |

**Accuracy over speed.** We do not trade an honest label for a faster night.

Concrete goals:

1. **Boot from rules alone** — train on reset, legal moves, step, terminal, outcome; nothing that only exists for chess  
2. **Practice with intent** — master endings first, then bridge into fuller boards, without wiping skills already earned  
3. **Prove progress** — fixed exams (mate conversion, tactics); if the numbers do not move, the cook did not earn a keep  

If that holds, Zero is not only a chess experiment. It is evidence that deliberate self-play can substitute for the dataset people assume you need.

---

## How it learns

Same structure as [AlphaZero](https://arxiv.org/abs/1712.01815): a residual network estimates **policy** (moves) and **value** (who is winning); [MCTS](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search) searches with those estimates; the network trains on the games it produced.

Ideas we use carefully, one change at a time when we can:

- [KataGo](https://arxiv.org/abs/1902.10565) — better use of search budget  
- [LATE](https://doi.org/10.3233/FAIA230279) — weight late positions more  
- Curriculum with a gate — unlock harder boards only when the mate exam holds  

Mate is ±1. Stalemate, insufficient material, the 50-move rule, and a 200-ply cap are draws at 0. Threefold repetition is not a free draw: the side that started the loop pays `TABULA_REPETITION_PENALTY` (default −0.20). Search applies the same idea to twofold returns so it stops farming loops. No human piece values. No hand-written “never hang a queen” rules.

---

## Current status

The training loop is solid. On a fixed 20-board K+Q / K+R vs K exam, a rules-only cook reached **18 / 20** with no oracle writing labels. Opening into a full fight without collapsing into early threefold is the active problem.

**v4.1** (current code): 13-plane board encoding matched to the weights that can mate, plus a bidirectional curriculum gate (stay on easy boards until the exam holds; drop a tier if it collapses). Exact channel match on warm-start — no zero-padding blank planes onto a trained network. Short canary before overnight.

This is research software, not a published rating and not a Stockfish challenger. Progress is measured by exams and by cleaner self-play, not by slogans.

---

## Play

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
PYTHONPATH=src .venv/bin/python -m tabula.play
```

You are White. Type `e2e4` or `e4`. Quit with `q`.  
Trained weights are not stored in git (~40 MB). Without a checkpoint, play uses a randomly initialized network.

---

## Train

**Local**

```bash
PYTHONPATH=src .venv/bin/python -m tabula.pipeline \
  --no-tui \
  --output-dir ./checkpoints \
  --time-limit-hours 7.5
```

**Kaggle (v4.1 gated curriculum)**

```bash
bash scripts/kaggle_overnight.sh
```

Defaults: ~4.5 h canary, 128 simulations, repetition penalty −0.20, curriculum gate on. Prefers Run #2 seed `weights_iter_1465.pt` under `/kaggle/input`, or set `ZERO_RESUME_FROM`. Do not seed from a wiped canary. Overnight only if the mate exam holds after the canary.

| Flag | Meaning |
| --- | --- |
| `--games 8` | Self-play games per loop |
| `--simulations 128` | MCTS visits per move |
| `--mate-exam-every 50` | Fixed K+Q / K+R exam |
| `--curriculum-gate` | Unlock harder boards only when ready |
| `--time-limit-hours 4.5` | Clean stop before the time budget |
| `--resume-from PATH` | Warm-start when the output directory is empty |

Environment: `ZERO_TIME_LIMIT_HOURS`, `ZERO_OUTPUT_DIR`, `ZERO_SIMULATIONS`, `TABULA_REPETITION_PENALTY`, `ZERO_RESUME_FROM`, `ZERO_PREFERRED_SEED`, and the curriculum unlock / drop thresholds.

No tablebase is read during training. A thermal guard pauses the laptop if the GPU overheats.

---

## Measure

```bash
# 50-position tactics benchmark
PYTHONPATH=src .venv/bin/python -m tabula.evaluate.benchmark \
  --model path/to/weights.pt

# Fixed 20-board mate exam
PYTHONPATH=src .venv/bin/python -m tabula.evaluate.mate_exam \
  --model path/to/weights.pt

# Offline only: perfect-play DTZ beside the model’s plies
PYTHONPATH=src .venv/bin/python -m tabula.evaluate.mate_exam \
  --model path/to/weights.pt --syzygy path/to/syzygy
```

Syzygy is for scoring reports after the fact. It never chooses moves or writes training labels.

---

## Repository layout

```
src/tabula/
  game/        rules, board encoding, scoring
  model/       ResNet — policy and value heads
  mcts/        search
  selfplay/    self-play, curriculum, gate
  train/       joint policy and value loss
  evaluate/    arena, benchmark, mate exam
  hardware/    thermal guard
scripts/       Kaggle launcher
tests/         unit tests
```

---

## References

- Silver et al., 2017 — [Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815)  
- Wu, 2019 — [Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)  
- Björnsson et al., 2023 — [Expediting Self-Play Learning in AlphaZero-Style Agents](https://doi.org/10.3233/FAIA230279)  

---

## License

Personal research by [Bemnet Mussa](https://github.com/BemnetMussa). Ask before reusing it in your own work.
