<p align="center">
  <a href="https://wundernn.io/connectome"><img src="docs/assets/wunder_banner.webp" alt="Wunder Fund — Global machine learning competition" width="720"></a>
</p>

<h1 align="center">
  <img src="docs/assets/wunder_logo.svg" alt="" width="34" align="top">
  Alpha Connectome — predicting price movements with recurrent networks under a strict inference budget
</h1>

<p align="center">
  <b>English</b> · <a href="README.es.md">Español</a>
</p>

My solution for **[Alpha Connectome](https://wundernn.io/connectome)**, the machine learning competition that
**[Wunder Fund](https://wundernn.io)** ran between September 11 and November 15, 2026. I competed solo.

| | |
|---|---|
| **Final score (private leaderboard)** | **0.670513** (the best of my three selected submissions) |
| **Final rank (private leaderboard)** | **#188 of 1,448** (top 13%) |
| **Public leaderboard rank at close** | **#200 of 5,842** (top 3.4%) |
| Best public leaderboard score | 0.662340 |
| Submissions made | 86 (79 scored, 6 timed out, 1 error) |
| Experiments measured | more than 120 |

This repository is not just the code. It is also **the diary of a competition, told in a teaching style**: it explains what
each technique means, why I tried it, what I expected, what happened and what I learned. The full catalog of experiments is in
[`docs/experiments.md`](docs/experiments.md).

---

## Contents
1. [The competition](#1-the-competition)
2. [The problem, explained](#2-the-problem-explained)
3. [Results](#3-results)
4. [The final solution, step by step](#4-the-final-solution-step-by-step)
5. [How I made decisions: the validation method](#5-how-i-made-decisions-the-validation-method)
6. [What worked](#6-what-worked)
7. [What didn't work](#7-what-didnt-work)
8. [What I discovered about the data](#8-what-i-discovered-about-the-data)
9. [Inference engineering: every microsecond counts](#9-inference-engineering-every-microsecond-counts)
10. [Lessons learned](#10-lessons-learned)
11. [Repository structure and how to reproduce](#11-repository-structure-and-how-to-reproduce)
12. [Glossary](#12-glossary)
13. [License](#13-license)

---

## 1. The competition

[Wunder Fund](https://wundernn.io) is a quantitative trading firm that runs open machine learning competitions on market
data. **Alpha Connectome** (internal code `wnn33`) was the third edition. The public leaderboard reached
**5,842 participants** from around the world, and there was USDT 13,600 in prizes for the top 8 on the private leaderboard.

These were the rules that shaped the work the most:
- **Code competition.** You don't upload predictions: you upload a `.zip` with the inference code and the weights (20 MB maximum),
  and the platform runs it on a hidden test set, in a Linux container with no internet access.
- **Step-by-step, stateful inference.** The evaluator feeds the rows one at a time, in order, and the model has to respond before
  seeing the next one. You cannot look at the future.
- **Tight compute budget.** The test set is processed with 1 CPU core and 16 GB of RAM: 1,970 sequences of 20,000 steps, that is,
  **39.4 million calls**. The limit started at 4,200 s and in November dropped, without announcement, to 3,720 s. That leaves ≈ 94 µs
  per call for everything: the evaluator, Python and the model.
- **No external data** and **5 submissions per day**.
- **Two leaderboards.** The public one is computed on a sample of the test set and is visible during the competition. The private
  one, computed on another part, decides the outcome. At the end each participant chooses **3 submissions** for the private evaluation.

## 2. The problem, explained

### The data
Each **sequence** is 20,000 consecutive steps of a market. At each step there are **112 numbers**:
- the **order book** of two instruments, `i0` and `i1`: the best prices and volumes at which people are willing to buy
  (*bid*) and to sell (*ask*), at several depth levels;
- **trade** information for both instruments;
- **8 anonymous variables** (`a0`–`a7`) that the organizer does not explain.

The data comes uncleaned: very different scales across columns (standard deviations from 0.03 to 2.9) and spikes of up to 60
standard deviations.

### The goal
At each step you have to predict two numbers, `t0` and `t1`: **two indicators of the future price movement of `i0`**. The organizer
does not say how they are computed. The first 99 steps of each sequence are warm-up and are not predicted.

There are two sets with known answers: *train* (10,607 sequences) and *valid* (1,873). In *valid*, a **hidden mask** marks
which rows are scored: only ≈ 9%, denser where the movement is large.

### The metric
The metric is the **global weighted Pearson correlation**, computed separately for `t0` and `t1` and averaged:

$$
\text{WP} = \frac{\sum_i w_i (y_i - \bar y_w)(\hat y_i - \bar{\hat y}_w)}{\sqrt{\sum_i w_i (y_i - \bar y_w)^2}\,\sqrt{\sum_i w_i (\hat y_i - \bar{\hat y}_w)^2}},
\qquad w_i = |y_i|
$$

- **Pearson** measures whether the prediction goes up and down *together* with reality. Scale does not matter: predicting double
  everything gives the same score.
- **Weighted by |y|**: moments of large movement weigh more. Getting it right when nothing is happening is worth little.
- **Global**: it is *a single* correlation over all scored rows of all sequences, not an average per sequence. That is why it
  matters that the prediction is well *calibrated across sequences*: if the model overshoots in one sequence and falls short in
  another, the global correlation suffers even if each one, taken separately, is well ordered.
- Predictions and actual values are clipped to [−2, 2].

For reference, the official baseline scored 0.5935 on the public leaderboard.

## 3. Results

<p align="center"><img src="docs/assets/progreso_en.svg" alt="Progress of the best public score" width="820"></p>

| Stage | Public |
|---|---|
| Official baseline | 0.5935 |
| First GRU (128×2) with weighted loss | 0.6492 |
| + mask-based weights, per-sequence normalization, width 256 | 0.6563 |
| 2-seed ensemble | 0.6588 |
| Distillation + annealing + training on valid | 0.6602 |
| Ensembles of final models with standardized input | 0.6609 |
| + tree corrector on the residual | 0.6611 → 0.6619 |
| **Single model with valid emphasis ×2 + corrector compiled in C** | **0.6623** |

**Final (private) score of the three selected submissions:**

| Submission | What it is | Public | **Final** |
|---|---|---|---|
| 81 | valid emphasis ×2, seed 50 | 0.661932 | **0.670513** |
| 69 | valid emphasis ×2, seed 45 | 0.662218 | 0.670154 |
| 74 | valid emphasis ×2, seed 42 | 0.662340 | 0.669849 |

There is an instructive detail here: **the submission with the worst public score of the three was the best on the private
leaderboard.** The ±0.0005 differences between seeds are sampling noise from the test set (see [§ 10](#10-lessons-learned)).

**Standing.**
- **Public leaderboard:** at the close of the competition I was **#200 of 5,842** (top 3.4%).
- **Final ranking:** it is computed on the private part of the test, and the published table lists 1,448 participants. There I
  finished **#188** (top 13%), competing solo: 32 of the 187 places above me were teams.
- **In score terms the gap is small:** my 0.6705 is **97.1% of the winner's score** (0.6904), 0.0037 below #100 and 0.0015 below the
  top-10% threshold. The median of the final table was 0.6603.

<p align="center"><img src="docs/assets/tabla_final_en.svg" alt="Final leaderboard: score by rank" width="820"></p>

## 4. The final solution, step by step

```mermaid
flowchart LR
    X["Row t<br/>112 features"] --> N["Standardization<br/>(global mean and std)"]
    N --> G["GRU 256×2 int8<br/>(state h<sub>t</sub>)"]
    G --> S["Prediction S<sub>t</sub>"]
    S --> C["Corrector: 800 trees<br/>on 459 causal features"]
    X --> C
    C --> Y["ŷ<sub>t</sub> = clip(a + b·S<sub>t</sub> + γ·r̂<sub>t</sub>, ±2)"]
```

The solution has two pieces that run together at every step: a **recurrent network** that "reads" the sequence and a **tree
corrector** that adjusts the network's output.

### 4.1 The main model: a distilled GRU
**What a GRU is.** A *Gated Recurrent Unit* is a neural network that processes a sequence step by step and keeps an **internal
memory** (the *hidden state*, a vector of 256 numbers). At each step it combines the memory with the new row and decides what to
forget and what to remember through a set of "gates". It is ideal for this format: the evaluator delivers one row at a time and the
GRU only needs its previous state to carry on. I use 2 stacked layers of 256 units.

**How it is trained.**
1. **Standardized input.** From each of the 112 columns I subtract its mean and divide by its standard deviation, both computed once
   over all of *train* (`configs/input_stats_wnn33.json`). That way they all end up on comparable scales.
2. **Truncated backpropagation (TBPTT).** A 20,000-step sequence does not fit whole in GPU memory when computing gradients. So I
   go through it in chunks of 2,000 steps, carrying the state from one chunk to the next but cutting the gradient at the
   boundary. That way the model learns long-range dependencies without blowing up memory.
3. **A loss tailored to the metric.** I use a weighted squared error (wMSE) with these ingredients:
   - **a |y| weight per row**, just like the metric;
   - **a q weight**: an auxiliary model learns, from x, the probability that a row is in the scoring mask. Rows "likely to
     be scored" weigh more (see [§ 6](#6-what-worked));
   - **per-sequence normalization**: each sequence contributes the same to the loss, no matter how many large rows it has.
4. **Knowledge distillation.** First I train a more expensive **teacher**: an ensemble of a GRU and a temporal convolutional network
   (TCN), which would not fit in the inference budget. I train it on 4 folds, so that each *train* sequence gets the prediction
   of a teacher that **did not see it** (*out-of-fold* predictions). Then the **student** (the final GRU) learns to imitate the
   teacher 80% and the real label 20% (α = 0.8). The teacher provides a smoother, less noisy signal than the label alone.
5. **Two-stage learning schedule.**
   - *Base:* *OneCycle* learning rate (rises and then falls) up to 1e-3, designed for 6 epochs but cut at epoch 4.
   - *Annealing:* 4 more epochs with a rate that decreases from 2e-4 to 0. "Finishing at a low rate" settles the weights into a
     more stable minimum.
6. **Training data:** all of *train* plus all of *valid*, with *valid* **repeated twice** and interleaved uniformly across the
   batches. The reason is in [§ 6](#6-what-worked): the test set looks more like *valid* than like *train*.

The exact configuration of the annealing stage is in
[`configs/final/alumno_recocido_s50.yaml`](configs/final/alumno_recocido_s50.yaml).

**Export.** The model trained in PyTorch is exported to **ONNX** with the GRU cell written as explicit operations, and its weights
are **quantized to int8**: 8-bit integers instead of 32-bit floats. That cuts the bytes by 4× and speeds up CPU inference with no
measurable score loss (−0.0001). On the platform it runs with **ONNX Runtime** on a single thread, reusing the input and output
buffers between calls.

### 4.2 The tree corrector
The GRU leaves systematic errors. For example, certain combinations of the current book values with the recent prediction that the
network does not quite capture. The corrector is a **gradient boosting** model (LightGBM) that learns to predict that **residual**:
the difference between the truth and what the GRU said.

- **Features (459, all causal):** the GRU prediction S; its differences from 1, 8 and 64 steps back; its exponential moving
  average; the current values of x; x lagged by 8, 64 and 256 steps; and the position within the sequence.
- **Model:** 800 trees of depth 3 per target, fitted on the GRU's *out-of-fold* predictions on *train* plus the scored rows
  of *valid*.
- **Output:** `ŷ = clip(a + b·S + γ·r̂, ±2)`, with γ = 0.5. Only half of the correction is applied, because the residual is noisy and
  overcorrecting makes things worse.
- **Gain:** +0.0010 on public.

The fitting code is in [`corrector/`](corrector/).

### 4.3 Why a single model and not an ensemble
Averaging two or three GRUs trained with different seeds added between +0.0003 and +0.002. But a pair with the corrector took
3,681 s, and when the limit dropped to 3,720 s, four submissions like that **timed out** (`RUN_TIMEOUT`). The final solution uses a
single model, with more headroom (≈ 2,200–2,800 s), and gains more from how it uses *valid* than it lost by not ensembling.

## 5. How I made decisions: the validation method

With 5 submissions per day and differences in the thousandths, the central question was **how to know whether an idea really helps**.

1. **Out-of-sample local validation.** I split *valid* into three parts:
   - **A_dev**, 636 sequences that never train anything: I measure every experiment on them;
   - **A_cal**, 300 sequences for auxiliary calibrations;
   - **B**, 937 **sealed** sequences, which I opened only once to confirm the finalists.

   Sealing data avoids the classic mistake of "tuning against the validation set until you overfit it".
2. **Paired comparisons with confidence intervals.** Each idea is compared against its control *with the same seed*. The
   95% interval comes from a paired bootstrap by sequence: resampling sequences with replacement and recomputing the difference
   thousands of times. If the interval crosses zero, the improvement is not proven.
3. **Decision threshold set in advance.** Before running an experiment I wrote down how much it had to gain for me to adopt it.
   I learned that **local improvements of ≤ 0.0005 did not carry over to the public leaderboard**: the practical threshold ended up at ≈ +0.0007.
4. **Multiple seeds.** A single run can be misleading: promising ideas were repeated with 3 seeds.
5. **Independent refutation and reproduction.** Every important finding went through a review that tried to **refute it**: looking
   for information leaks from the future, badly built controls, unit errors. Then it was reproduced independently before spending
   GPU time or submissions. That ruled out several "improvements" that were artifacts. One example: a normalization proposal that
   used statistics from the full sequence, and therefore looked into the future.
6. **Everything logged.** Every experiment, every submission and every decision was recorded with its number, so as not to repeat
   mistakes or revisit ideas that were already closed.

## 6. What worked

| Technique | What it is | Why I tried it | What I expected | Result (public) |
|---|---|---|---|---|
| **Mask q weights** | Weighting each row by the probability, learned from x, that it is scored | Only ≈ 9% of the rows count, and not at random. Training equally on all of them wastes capacity | A clear improvement | **+0.0035**, the biggest lever |
| **Per-sequence normalization** | Each sequence weighs the same in the loss | A few sequences with huge movements dominated the gradient | Stability | **+0.0018** |
| **Width 256** (vs 128) | More units in the GRU | More memory capacity | Some improvement | **+0.0017** (beyond 256, nothing) |
| **OOF distillation** | The student imitates a teacher that did not see that sequence | The teacher (GRU + TCN) was better, but too slow | That the student would inherit part of the advantage | **+0.003** over the previous single model: a single distilled student beat the 2-model ensemble |
| **Annealing** | Finishing training at a low learning rate | The cut-short end of the schedule left the weights "halfway there" | A small adjustment | **+0.001**, confirmed in 7 out of 7 seeds |
| **Training on valid** | Adding *valid* to the training data | More data, and from the mask's domain | Something | **+0.0011** |
| **2-seed ensemble** | Averaging two identical models with different initializations | Uncorrelated errors cancel out | +0.002 | **+0.0026** (saturates at 3 models) |
| **Tree corrector** | Gradient boosting on the GRU's residual | The GRU left a residual with structure | Little, but real | **+0.0010** |
| **Valid emphasis ×2** | Repeating *valid* twice in each epoch | An experiment showed that **the test set looks like valid** (see below) | +0.001 | **+0.0006**. The dose matters: ×1 0.6617 · **×2 0.6622** · ×4 0.6584 · ×8 0.6553 |

<p align="center"><img src="docs/assets/dosis_valid_en.svg" alt="Valid emphasis dose" width="560"></p>

**The domain experiment.** A classifier separated *train* from *valid* with an AUC of 0.995. In other words: they are **two
different domains**, probably different time periods or markets. To find out which one the test set resembled, I trained three
identical models with the same number of sequences: one on *valid* and two on *train*. All three went to the public leaderboard:

| Trained on | Public |
|---|---|
| 1,873 *valid* sequences | **0.6525** |
| 1,873 *train* sequences (sample A) | 0.6474 |
| 1,873 *train* sequences (sample B) | 0.6487 |

With the same data and the same size, *valid* won by +0.0045: **the test set looks like valid.** Spending three submissions on this
probe was one of the best decisions of the competition, because the last improvement came out of it.

## 7. What didn't work

More than 100 ideas did not clear the threshold. The details of each one (what it is, why, what I expected, what happened) are in
[`docs/experiments.md`](docs/experiments.md). In summary:

| Family | Ideas tested | Why not |
|---|---|---|
| **Architecture** | LSTM, minGRU, TCN, LRU, S4D, causal attention with cache, chained hybrids, GRU at widths 320/384/512, 4×128, a second GRU at stride 4 | All of them matched or underperformed the GRU 256×2. **The plateau was not about capacity** |
| **Loss** | Pearson as the loss, global per-batch loss, other exponents of \|y\|, loss on t0 ± t1, PCGrad | The wMSE with \|y\| and per-sequence normalization was already the right one for this metric |
| **Heads and auxiliary tasks** | Tail head, sign × magnitude, predicting the future of x or past targets, EMA head | No gain: the network was already extracting that information |
| **Inputs** | tanh transforms, piecewise embeddings, moving-average banks, position, lags, book max/min, cross-instrument interactions, event-based memory | The model already learned them on its own |
| **Training** | Dropout, weight decay, more epochs, TBPTT 5,000, other batch sizes, SWA, Git Re-Basin, decreasing α | Noise or worse |
| **Teachers** | 3-member teacher, bidirectional teachers (which see the future), self-supervised learning | **A better teacher did not yield a better student** |
| **Post-processing** | Per-sequence scale recalibration, smoothing the prediction, a specialist for the hardest scale, a second-level GRU | Calibration was already good. Even with an oracle, the ceiling was < +0.002 |
| **Domain** | Final fine-tune on valid only, sampling train by similarity to valid, doses ×4 and ×8 | Overfitting to the valid domain |

## 8. What I discovered about the data

Analyzing the targets (only with data from the pack, as the rules allow) revealed structures that were not documented:

- **Event time.** The target only changes when the top price of the `i0` book changes (99.997% of the time). Between events it
  stays constant.
- **A discrete grid.** Each target is exactly *scale × integer*, with 4 possible scales per sequence (≈ 0.125, 0.241, 0.469 and
  0.657). The scale can be guessed in ≈ 80–86% of cases from the first 99 steps.
- **The coarse scale is the weak spot.** Sequences with scale 0.657 account for **47% of the metric**, and there the correlation is
  only 0.46, versus 0.73–0.82 for the others. A specialist model for that group did not help: the difficulty seems intrinsic.
- **Event age matters.** The correlation drops from 0.82 right after an event to 0.40 when more than 256 steps have passed without
  changes.
- **The ceiling of a causal model.** In a diagnostic (not deployable), giving the model k rows of the future raises the score like
  this: 0.6977 (k = 0) → 0.6998 (1) → 0.7065 (4) → 0.7229 (16) → 0.7577 (64). The information lies 16–64+ steps in the future, and
  no model that only looks at the past can recover it.

## 9. Inference engineering: every microsecond counts

With ≈ 94 µs per call for everything, speed was part of the model:

| Component | Cost per call (platform) |
|---|---|
| GRU 256×2 int8 in ONNX Runtime | ≈ 49 µs (includes the fixed cost of the evaluator and of Python) |
| Tree corrector in numpy | +22 to 27 µs |
| **Corrector compiled in C** | **≈ +5 µs** |

- **Corrector in C.** The numpy version made ≈ 20 small calls per row, and the fixed cost of each call dominated. I rewrote it
  as a single C function, which is compiled with `gcc` at startup (the official container ships with it) and called through `ctypes`,
  with self-verification against the original version. If compilation fails, it falls back to a **numba** version and, if that fails,
  to numpy, with identical outputs in all three cases. It saved ≈ 17–22 µs per call, on the order of 700 s over the full test set (estimated).
- **What didn't pay off:**
  - writing the GRU in numpy, numba or torch CPU (ONNX Runtime with int8 was between 2.5 and 13 times faster);
  - quantizing to 4 bits;
  - fusing ensembles into block-diagonal graphs;
  - ONNX Runtime's native LSTM.
- **The November lesson.** The limit dropped from 4,200 to 3,720 s without announcement. Four submissions that used to fit with
  room to spare timed out. **You have to measure on the platform and leave headroom**, because the host's speed varied by up to 1.9×
  between runs.

## 10. Lessons learned

<p align="center"><img src="docs/assets/semillas_en.svg" alt="Spread across seeds" width="820"></p>

1. **Picking by seed is picking noise.** The same recipe with 13 different seeds gave public scores between 0.6611 and 0.6623, a
   range of 0.0012: larger than almost any improvement I measured. And the public ordering did not hold on the private leaderboard.
2. **Domain matters more than architecture.** None of the ≈ 15 architectures I tried beat a simple GRU. In contrast, understanding
   *what the test set resembles* and how much weight to give *valid* did move the score.
3. **Local validation has to resemble the objective, and even then it misleads at the margins.** My local validation (≈ 0.699)
   was far from the public score (≈ 0.662). Differences within the same family carried over well, but gains of ≤ 0.0005 did not.
4. **Inference constraints are design constraints.** A model that does not fit in time is worth zero. Measuring, leaving headroom
   and having fallback paths was as important as accuracy.
5. **Refute before believing.** The most striking findings were often future leaks or measurement errors. Trying to break each
   result before using it saved submissions and weeks.
6. **What I didn't find.** The gap to the top (≈ 0.015 on the public leaderboard and 0.020 in the final ranking) was not explained by any of the ideas I
   measured. Most likely it lies in a data representation or a use of the domain that I did not discover.

## 11. Repository structure and how to reproduce

```
├── src/alfa_connectome/     package: data (reading by row group, folds), metric, models (GRU, TCN, LRU, attention…),
│                            training (train_wnn33.py), distillation, ONNX/int8 export, packaging
├── configs/                 input statistics, folds, valid splits and the final recipe
├── corrector/               row preparation, fitting and assembly of the tree corrector (reference scripts)
├── scripts/                 per-split prediction, OOF teacher, q weights, paired comparisons, timing, smoke test
├── submission/              the final submission exactly as it was evaluated: solution.py + int8 weights + corrector
├── tests/                   equivalence tests (training vs step-by-step vs ONNX), metric and packaging
└── docs/                    experiment catalog and images
```

**Requirements.** Python 3.11 and the environment in `environment.yml` (PyTorch with CUDA for training; numpy and onnxruntime for inference).
**The competition data is not included**, because it belongs to the organizer. You need to download the starter pack from
[wundernn.io](https://wundernn.io/connectome) and place it in `data/raw/wnn33/wnn_connectome_starterpack/`.

How the solution is built, broadly speaking:
1. Folds and input statistics: `python -m alfa_connectome.data folds33 …` and `scripts/estadisticas_entrada.py`.
2. Mask q weights: `scripts/ajustar_q.py`.
3. GRU + TCN teacher per fold and its *out-of-fold* predictions: `alfa_connectome.train_wnn33` and `scripts/predecir_maestro_oof.py`.
4. Student: base stage and annealing with `alfa_connectome.train_wnn33` (see `configs/final/`), ONNX int8 export included.
5. Corrector: `corrector/preparar_filas.py` → `corrector/ajuste_final48.py` → `corrector/armar_paquete.py`.
6. Local check of the package: `scripts/smoke_test_submission.py submission.zip --data …/valid.parquet`.

The submission in [`submission/`](submission/) can be run directly with the official evaluator from the starter pack.

**A note on the code.** It is research code written during the competition, with comments in Spanish. References such as
"constructor N", "EN" (for example E112) or "R15.x" are identifiers of tasks, experiments and decisions from my work log, which I
left in to preserve traceability. The package includes many experimental variants that are not part of the final
solution; the final recipe is in `configs/final/`.

## 12. Glossary

| Term | Meaning |
|---|---|
| **AUC** | Area under the ROC curve: 0.5 is chance, 1.0 is perfect separation |
| **Paired bootstrap** | Resampling the same sequences for two models and measuring how much the difference between them varies |
| **Causal** | Using only information from the past and the present, never from the future |
| **Distillation** | Training a small model (student) to imitate a large one (teacher) |
| **Domain** | The "population" the data comes from. If train and test come from different domains, what was learned may not carry over |
| **Ensemble** | Average of several models |
| **Epoch** | One full pass over the training data |
| **GRU** | *Gated Recurrent Unit*: a recurrent network with gates that decide what to remember |
| **Gradient boosting** | Sum of many small decision trees, each one correcting the errors of the previous ones |
| **int8 / quantization** | Storing the weights as 8-bit integers instead of 32-bit floats: smaller and faster |
| **Public / private leaderboard** | Ranking visible during the competition (sample of the test set) / final ranking (another part of the test set) |
| **OneCycle** | Learning-rate schedule that rises and then falls |
| **ONNX / ONNX Runtime** | Standard model format and optimized engine for running models |
| **OOF (*out-of-fold*)** | Prediction made by a model that did not see that data point during training |
| **Annealing** | Finishing training with a low learning rate to stabilize the weights |
| **Residual** | Difference between the actual value and the prediction |
| **Seed** | Number that fixes the randomness of training: different seeds give slightly different models |
| **TBPTT** | Truncated backpropagation through time: training on a long sequence in chunks |
| **TCN** | Temporal convolutional network: looks at a fixed window of the past using convolutions |
| **wMSE** | Weighted mean squared error |

## 13. License

The code and documentation in this repository are released under the [MIT License](LICENSE). The Wunder Fund name, logo and banner
belong to Wunder Fund and are used only to identify the competition; they are not covered by this license. The competition data is
not included.
