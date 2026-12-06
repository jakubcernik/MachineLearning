# MachineLearning
460-4162/01 | Winter 2026/27

## Banana ripeness classifier

This repository trains a pure-PyTorch residual CNN on the dataset's real folder
labels. It uses stochastic image augmentation, Mixup, dropout, AdamW weight
decay, gradient clipping, label smoothing, and linear-warmup/cosine learning
rate scheduling. The data splits are read from the supplied train/valid/test
folders; labels are never split or pseudo-labeled.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the Roboflow API key.

```bash
export ROBOFLOW_API_KEY="35UXIlutAa1tF0GxX1ee"
python download_dataset.py
```

Run the upgraded training recipe (MPS, CUDA, or CPU are detected automatically).
For this six-class ordered label set, checkpoints are selected by validation rank
MAE by default; exact accuracy is reported as a secondary metric.

```bash
python train.py --data roboflow --epochs 15 --batch-size 64 --image-size 96 \
  --output-dir outputs/residual_run
```

To compare square-root inverse-frequency class weighting, use a separate run
directory:

```bash
python train.py --data roboflow --epochs 12 --batch-size 64 --image-size 96 \
  --class-weighting sqrt-inverse --output-dir outputs/weighted_ce
```

The default `--class-weighting none` uses ordinary cross-entropy. Both modes
select checkpoints and report validation loss using the same unweighted,
label-smoothed cross-entropy; the selected mode only changes the training loss.

For an ordinal-loss experiment, the six folders are ranked from least to most
mature as `freshunripe`, `unripe`, `freshripe`, `ripe`, `overripe`, `rotten`:

```bash
python train.py --data roboflow --epochs 12 --batch-size 64 --image-size 96 \
  --loss-type ordinal --output-dir outputs/ordinal_run
```

This mode uses cumulative-threshold binary cross-entropy and reports exact
accuracy plus rank MAE and within-one-stage accuracy. The order is an explicit
dataset assumption, not inferred from folder names; revisit it if the label
definitions differ.

To explicitly request cross-entropy with rank-aware inference and checkpoint
selection (this is automatic for the known ripeness classes), use:

```bash
python train.py --data roboflow --epochs 12 --batch-size 64 --image-size 96 \
  --selection-metric rank-mae --output-dir outputs/ce_rank_mae
```

When the known six-class order is present, cross-entropy logits are decoded by
the posterior median rank rather than argmax. `--selection-metric rank-mae`
selects the checkpoint with the lowest validation rank MAE; the default
`auto` chooses rank MAE for this known class order and validation loss for
unrecognized class sets. `validation-loss` remains available for comparison.

Training is deterministic from the configured seed as far as the selected
hardware backend allows. `run_config.json` records the seed, hyperparameters,
class counts, device, and runtime package versions. The epoch-level CSV includes
train/validation loss and accuracy, learning rate, and elapsed seconds.

The run directory contains:

- `best_model.pt`, selected by the configured validation metric, and
  `run_summary.json`;
- `metrics.csv` and `learning_curves.png`;
- validation/test confusion matrices and per-class validation metrics in the
  summary;
- `top_failure_cases.csv` (20 highest per-image validation losses) and
  `top_failure_cases.png` (the five hardest examples);
- `batch_preview.png` and `prediction_preview.png`.

Generate the editable PowerPoint presentation from a completed run:

```bash
python make_presentation.py --run-dir outputs/ce_rank_mae
```

This builds the nine-slide, 7-10 minute defense deck with the problem setup,
tensor shapes, loss-function rationale, train/eval behavior, ablation results,
rank-MAE evaluation, and top-loss failure cases. It reads the saved runs in
`outputs/residual_run`, `outputs/weighted_ce`, `outputs/ordinal_run`, and
`outputs/ce_rank_mae`. Override the corresponding `--*-run-dir` options if
those runs are stored elsewhere.


How does it work?

1. Discover class folders and create integer labels.
2. Build train, validation, and test loaders and inspect an augmented batch.
3. Check that the network can overfit a deterministic 16-image slice.
4. Train the residual CNN with Mixup and regularization.
5. Evaluate each epoch, schedule the learning rate, and save the best checkpoint.
6. Reload the best checkpoint and evaluate validation and test splits.
7. Save curves, confusion matrices, and ranked high-loss validation examples.


Failure review should consider both the confusion matrix and the saved images.
Rare classes have fewer examples, and ripeness stages can be visually adjacent;
check high-loss samples for ambiguous appearance, occlusion, lighting, and
possible folder-label noise before drawing conclusions about individual cases.

## Recorded run

The checked local run in `outputs/residual_run` used seed 42 on MPS and reached
94.7% validation accuracy (best epoch 12) and 92.9% test accuracy. The saved
baseline's best validation accuracy was 85.5%. On validation, `unripe` was the
weakest class (77.4% F1 from 31 examples). The five highest-loss images
repeatedly confused `rotten` with `overripe`; visual inspection suggests
continuous color/spotting differences, image noise, and tight crops obscure the
boundary. `top_failure_cases.csv` and the confusion matrix provide the evidence
behind this interpretation. These are one seeded run, not a statistical
benchmark; backend operations may not be bitwise deterministic.

The matched `outputs/weighted_ce` run used the same seed and settings with
square-root inverse-frequency weights. It reached 94.0% validation and 92.5%
test accuracy; validation macro-F1 was 91.5%, versus 92.2% unweighted. `unripe`
F1 remained 77.4%. This single run did not show a benefit, so unweighted CE
remains the default. The weighted option is retained for further controlled
experiments rather than assumed to be superior.

The matched ordinal run reached 77.4% validation and 76.5% test exact accuracy.
Validation rank MAE was 0.267 and 97.2% of predictions were within one stage;
the CE run had rank MAE 0.102 and within-one accuracy 97.6%. In this experiment
the ordinal objective did not improve either exact accuracy or rank error, so
CE remains the stronger observed choice despite the meaningful class order.

The `outputs/ce_rank_mae` run uses the posterior median decoder and selected
epoch 12 by validation rank MAE (0.105). Test rank MAE was 0.149 versus 0.167
for CE argmax, with exact test accuracy unchanged at 92.9%. Validation rank MAE
was slightly higher than CE argmax (0.105 versus 0.102), so this is not a
consistent win; compare across more seeds before adopting it.

