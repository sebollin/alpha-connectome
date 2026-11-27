# Experiment catalog

**English** · [Español](experimentos.md) · [← back to the README](../README.md)

This is the record of everything I tried during the competition, grouped by family. For each idea I explain what it is, why I
tried it, what I expected, what happened and what I decided.

**How to read the numbers:**
- **Δ A_dev** is the difference against the control on my local validation: 636 *valid* sequences that never trained anything. In
  brackets, the 95% confidence interval from a paired bootstrap. If the interval crosses zero, the improvement is not proven.
- **Public** is the score on the competition's public leaderboard.
- The practical threshold for adopting something was **≈ +0.0007 on A_dev**: local gains of ≤ 0.0005 did not carry over to the public leaderboard.
- "3 seeds" means the experiment was repeated with 3 different initializations, comparing each one against its control with the
  same seed.

---

## 1. Starting point and loss

| Experiment | What it is and why | Expected | Result | Verdict |
|---|---|---|---|---|
| **Official baseline** | The organizer's example model | Reference | Public 0.5935 | Starting point |
| **GRU 128×2 with wMSE** | 2-layer recurrent network with squared error weighted by \|y\|, just like the metric | Clearly beat the baseline | Public **0.6492** (+0.056) | Foundation for everything else |
| **q weights (mask density)** | Only ≈ 9% of the rows are scored, and the mask depends on x (a classifier predicts it with AUC 0.85–0.88). I weighted each row by its estimated probability of being scored | Focus learning where it is measured | A_dev +0.0029 [+0.0012; +0.0047]; public **+0.0035** | ✅ Adopted |
| **Per-sequence normalization** | Each sequence contributes the same to the loss, instead of weighting by the number and size of its rows | Prevent a few extreme sequences from dominating | A_dev +0.0018; public **+0.0018** | ✅ Adopted |
| Removing the normalization (global mass per batch) | The opposite: weighting like the global metric | Align with the metric | −0.0018 / −0.0015 | ❌ Normalization was better |
| Pearson as the loss | Directly optimizing the correlation within each batch | Align loss and metric | Collapse (0.0003) | ❌ Unstable |
| Exact global Pearson, head only | Computing the correlation over the whole set in two passes | Avoid per-batch noise | No gain (E83: −0.0004) | ❌ |
| Exponent of \|y\| in the weights (0.75 / 1.25) | Is it better to weight more or less than the metric does? | Maybe softening helps | −0.0002 / +0.0000 | ❌ \|y\|¹ is the right one |
| Loss on S = t0 + t1 and D = t0 − t1 | The targets have a mirror structure: model the sum and the difference | Separate common and differential signal | −0.0002 to −0.0008 | ❌ |
| PCGrad (projecting conflicting gradients) | In case t0 and t1 "pull" in opposite directions in the shared trunk | Less interference | Mean cosine +0.42 (no conflict); −0.0009 | ❌ |
| Tail reweighting | More weight on rows with large \|y\| | Better on what weighs most | +0.0010 [0; +0.0022] | ❌ Weak, not sustained |
| q floor of 0.05 (vs 0.25) | Letting unlikely rows weigh almost zero | More focus | Negative | ❌ |

## 2. Architecture and capacity

The question was whether a bigger model, or one from another family, would perform better. The answer was no: **the plateau was not about capacity.**

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **GRU 256×2** (vs 128×2) | Doubling the width | Public **+0.0017** | ✅ Adopted |
| GRU 384×2 | Wider | −0.0001 [−0.0015; +0.0015] | ❌ |
| Distilled GRU 512×2 | Capacity diagnostic | +0.0003 [−0.0003; +0.0009] | ❌ |
| GRU 320×2 (the largest that fit in time) | Using the time headroom gained | −0.0011; overfits during annealing | ❌ |
| GRU 4×128 | More depth with the same bytes | −0.0004 | ❌ |
| 1-layer GRU (256×1) | Faster (0.55× the cost) | −0.0013 | Safety fallback |
| 256 → 192 | Narrower second layer | ≈ same, −19% bytes | Fast variant |
| LSTM 224×2 | The other classic recurrent network | = GRU on A_dev; mixed pair worse on public | ❌ |
| minGRU | Simplified, parallelizable GRU | −0.0094 | ❌ |
| TCN (temporal convolutional network) | Causal convolutions with a receptive field of 256 | −0.004 as a student; it did work as a **teacher** | ❌ as a student |
| LRU and S4D | Diagonal linear recurrences ("state space models") | 0.6959 vs 0.6986 for the GRU | ❌ |
| Causal attention with cache (windows of 64 and 128) | A small transformer over the recent history | 0.6939–0.6974; every pair with a GRU gets worse | ❌ |
| Chained families (LRU→GRU, LSTM→GRU…) | Combining families in depth | ≈ GRU; LSTM→GRU worse on public | ❌ |
| Families in parallel | Ensembles of different families | +0.00003 to +0.00005 | ❌ The family does not add useful diversity |
| Second GRU at stride 4 | A GRU that looks at the sequence decimated by 4, to capture long scales cheaply | Alone −0.043; blended −0.003 | ❌ |

## 3. Inputs and features

General idea: give the network information that it might not be extracting on its own.

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **Global standardization** | Subtracting the mean and dividing by the standard deviation, per column | +0.0002 (3/3 seeds positive), better on public | ✅ Adopted |
| tanh transform | Softly clipping the 60-standard-deviation spikes | −0.0001 | ❌ The spikes do not "blind" the model (verified) |
| Piecewise numeric embedding | Representing each number with an interval-based encoding | +0.0001 | ❌ |
| Moving-average bank | EMAs at several scales as inputs | ±0.001 | ❌ |
| Position in the sequence (t/20,000) | In case the behavior changes along the sequence | +0.0001 | ❌ |
| Exact lags (8/64/256) | Explicit past values | −0.0002 to −0.0004 | ❌ |
| Max(bid) / min(ask) per instrument | Book summaries | −0.0001 | ❌ |
| Cross interactions i1 → i0 | Lagged products between instruments | −0.0001 | ❌ |
| Event-clock memory | History of the last 8 price changes and their duration | −0.0006 | ❌ |
| Reconstructing a latent price | Estimating a "hidden" price from the book | The causal features did not beat the controls | ❌ |
| Bid ↔ ask mirror symmetry | Does flipping the book amount to swapping t0 and t1? | Correlation −0.11 / −0.37 (it does not exist) | ❌ Knowledge, not a lever |

## 4. Output heads and auxiliary tasks

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| Tail head | An extra output specialized in large movements | Promised +0.0018 on the GRU 128; on the distilled student −0.0007 / −0.0008 | ❌ |
| Sign × magnitude | Predicting direction and size separately | +0.0000 | ❌ |
| Future of x as an auxiliary task | Having the network also predict future summaries of x | −0.0002 | ❌ |
| Past / future targets as an auxiliary task | y at t−128, t−256, t+64 | −0.0002 | ❌ |
| Learnable EMA head | Smoothing the output with a trainable coefficient | −0.0002 | ❌ |
| Slow + fast head | Two components with different memories | −0.0002 to −0.0004 | ❌ |

## 5. Distillation and teachers

Distillation was one of the levers that paid off the most. Improving the teacher, on the other hand, did not carry over to the student.

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **OOF distillation, GRU + TCN teacher** | The student imitates the *out-of-fold* predictions of an ensemble that does not fit in time | +0.0021 [+0.0008; +0.0035] and +0.0028 [+0.0014; +0.0042] (two seeds) | ✅ Adopted |
| **α = 0.8** (80% teacher, 20% label) | How much to trust the teacher | With α 0.8 the gain over the base rises to +0.0031; α = 1 (pure imitation) gives −0.0016 versus α 0.8 | ✅ The label contributes |
| Single-GRU teacher | A simpler teacher | +0.0013 n.s.; the permuted control −0.0022 | ❌ The teacher must be an ensemble |
| 3-member teacher | A stronger teacher (+0.0020 in OOF) | Student −0.0004 [−0.0008; +0.0001] over 3 seeds | ❌ A better teacher does not give a better student |
| Decreasing α 0.8 → 0.2 | Letting go of the teacher at the end | −0.0032 | ❌ |
| Reduced α in the tails | Trusting the label more where \|y\| is large | −0.0026 | ❌ |
| Uniform weight in the distillation term | Without weighting by \|y\|·q | −0.0004 over 3 seeds | ❌ |
| Representation distillation (bidirectional teachers) | A teacher that sees the future (WP 0.95–0.99) teaches its internal states | Ambiguous on the GRU 128; +0.0001 in the final recipe | ❌ |
| *Born-again* (student of its own students) | Re-distilling from the average of the students | ±0.0001 | ❌ |
| Self-supervised initialization | Pre-training without labels | +0.0006 [−0.0007; +0.0019] | ❌ |
| Smoothed teacher | Smoothing the teacher's predictions | −0.024: the smoothed label looked into the future | ❌ |

## 6. Training schedule and regularization

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **Truncated OneCycle (epoch 4 of 6)** | A 6-epoch schedule, keeping epoch 4 | Together with width 256: +0.0020 on A_dev | ✅ Adopted |
| **Annealed continuation** | 4 more epochs with the rate going 2e-4 → 0 | +0.0008 [+0.0002; +0.0013] over 3 seeds; confirmed in 7/7 seeds on the sealed split | ✅ Adopted |
| SWA (averaging weights from several epochs) | Averaging checkpoints | +0.0007; the non-averaged control gave the same: what helped was **finishing at a low rate** | Led to annealing |
| More epochs after annealing | Training longer | −0.0000 | ❌ |
| One stable epoch before annealing | Schedule variant | −0.0000 | ❌ The schedule line of work was exhausted |
| Dropout 0.1 / 0.2 · weight decay 1e-3 | Classic regularization | Noise (±0.001) | ❌ |
| Batch 16 / 64 (vs 32) | Batch size | −0.0002 / −0.0005 | ❌ |
| TBPTT 5,000 (vs 2,000) | Longer backpropagation chunks | +0.0000 | ❌ Chunk length is not the bottleneck |
| Git Re-Basin + weight averaging | Aligning neurons across models and averaging them | −0.012 to −0.064 | ❌ Loss barrier |

## 7. Ensembles

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **2-seed ensemble in one graph** | Two averaged GRUs, run in a single ONNX graph | Public **+0.0026** | ✅ Used until October |
| Trio | Three seeds | +0.00001 over the pair on public | At the edge of the time limit |
| Curve from 1 to 7 seeds | How much do more members add? | 1→3: +0.00045; 3→7: +0.00013 | Saturates at 3 |
| Two students with the same seed | Diversity control | No gain | Use different seeds |
| Second-member gate (every 2 or 4 steps) | Saving time by running one member at half rate | −0.0033 / −0.0086 | ❌ |
| Blend of different recipes | Combining models trained in a different way | +0.0002 (another seed, +0.0001) | ❌ Below the threshold and at twice the cost |
| Tuned blending weights | Optimizing the averaging weights | They do not carry over | Equal weights |

## 8. Use of valid and domain

The family that changed the end of the competition.

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **Training on all of valid** | Adding the 1,873 *valid* sequences | Public +0.0011 | ✅ Adopted |
| **Domain classifier** | Can *train* be told apart from *valid*? | AUC 0.995: they are different domains | Key diagnostic |
| **Public domain probe** | Three identical models trained on 1,873 sequences of *valid* or of *train* | valid 0.6525 vs train 0.6474 / 0.6487 | **The test set looks like valid** |
| **Valid emphasis** | Repeating *valid* in each epoch, interleaved | ×1 0.6617 · **×2 0.6622 / 0.6623** · ×4 0.6584 · ×8 0.6553 | ✅ ×2 adopted |
| Real mask vs q̂ on all valid rows | Supervising only the scored rows, or all of them with q weights | 0.652337 vs 0.652531 (tie) | No difference |
| Final fine-tune on valid only | 3 epochs at a low rate using only *valid* | −0.0006 / −0.0015 | ❌ With valid already in training, it adds nothing |
| Sampling train by similarity to valid | Choosing *train* sequences by their probability of "looking like valid" | Public 0.6594 (−0.003) | ❌ |
| Sampling by sequence mass | Drawing more often the sequences that weigh most in the metric | −0.0026 | ❌ |
| Adaptation with the real mask (A_cal) | Fine-tuning on the scored rows | +0.0006 [−0.0015; +0.0027] | ❌ |

## 9. Corrector and post-processing

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **Tree corrector on the residual** | Gradient boosting that predicts the GRU's error from causal features | Initial probe +0.0007 (permuted ≤ −0.0001); public +0.0002 fitted on A_cal and **+0.0009 fitted on train OOF + valid** | ✅ Adopted |
| Number of trees (200 / 400 / 600 / 800) | Capacity curve | 0.661638 / 0.661809 / 0.661889 / **0.661914** | 800 |
| R2000 resampling (vs R1000) | More rows per sequence in the fit | 0.661894 (= R1000) | Corrector ceiling |
| Larger corrector, selected on A_dev | The best of ~70 local configurations | Public −0.0002 | ❌ Did not carry over |
| γ = 1.0 (vs 0.5) | Applying the full correction | Public 0.661536 vs 0.661737 (−0.0002) | ❌ Half a step is better |
| Valid rows ×3 in the fit | More weight on the test domain | Public 0.661562 vs 0.661644 (−0.0001) | ❌ |
| Long-context features | Levels and trends over hundreds of steps | Negative: the trees memorize each sequence's "fingerprint" | ❌ |
| Corrector with event age | Adding the time since the last price change | −0.00006 | ❌ |
| Corrector refitted on the final student | Fitting on a replica of the deployed model | −0.0007 | ❌ |
| Second-level GRU | A small GRU on top of the outputs | Public 0.661783 vs 0.661809 | ❌ |
| Linear correctors (ridge with memory) | Linear correction of the residual | −0.009 to −0.013 | ❌ |
| Per-sequence intercept / scale | Recalibrating each sequence with causal statistics | −0.05 to −0.07 | ❌ Calibration was already good |
| Recalibration with lagged y | Using the realized (delayed) target to recalibrate | Oracle ceiling: +0.0013 / +0.0018 | ❌ Not worth it |
| Smoothing within an event's span | Averaging the prediction between price changes | −0.0015 to −0.042 | ❌ The intra-event information does help |
| Specialist for the 0.657 scale | A model fine-tuned only for the hardest group, selected with a causal classifier (86% accuracy) | −0.0001 (oracle −0.0002) | ❌ The difficulty is intrinsic |

## 10. Diagnostics of the problem's structure

These are not improvements, but they explain the ceiling:

| Diagnostic | Result |
|---|---|
| Seeing k future rows (not deployable) | k = 0 / 1 / 4 / 16 / 64 → 0.6977 / 0.6998 / 0.7065 / 0.7229 / 0.7577. The signal lies 16–64+ steps in the future |
| Bidirectional model (sees the whole sequence) | WP 0.95–0.99: the target is a function of ≈ 100–300 future steps |
| Event time | The target changes only when the top price of i0 changes (99.997%) |
| Discrete grid | y = scale × integer, with 4 scales per sequence |
| Weight by scale | The 0.657 scale accounts for 47% of the metric, with WP 0.46 (the others 0.73–0.82) |
| WP by event age | 0.82 (just changed) → 0.40 (> 256 steps without changes) |
| Joint sign | t0 and t1 are never both ≥ 0 in the same row; enforcing it does not help |

## 11. Inference engineering

| Experiment | What it is | Result | Verdict |
|---|---|---|---|
| **Dynamic int8 with an explicit cell** | Quantizing the GRU to 8-bit integers | −0.0001 in score, much faster | ✅ Adopted |
| **Ensemble in a "split" graph** | Several members in a single ONNX graph | Cheaper than separate sessions | ✅ (while pairs were used) |
| **Branchless corrector** | Trees evaluated as tables, without `if` | 3,513 → 3,227 s with identical results | ✅ |
| **Corrector compiled in C (ctypes), with a numba → numpy fallback** | A single compiled call per row | 27 → ≈ 5 µs per call; exact equivalence | ✅ Adopted |
| GRU in numpy / numba / torch CPU | Avoiding ONNX Runtime | 76–393 µs vs 24–30 µs for ORT int8 | ❌ |
| int4, block-diagonal graph, ORT's native LSTM | Runtime alternatives | All slower | ❌ |
| Calling the ORT C API directly | Skipping the Python wrapper | Noise (23.2 vs 24.3 µs) | ❌ There is no overhead to recover |
| Pair + corrector with the 3,720 s limit | The best model from September | `RUN_TIMEOUT` (4 times) | ❌ Switched to a single model |
