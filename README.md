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

Run the upgraded training recipe (MPS, CUDA, or CPU are detected automatically):

```bash
python train.py --data roboflow --epochs 15 --batch-size 64 --image-size 96 \
  --output-dir outputs/residual_run
```

Training is deterministic from the configured seed as far as the selected
hardware backend allows. `run_config.json` records the seed, hyperparameters,
class counts, device, and runtime package versions. The epoch-level CSV includes
train/validation loss and accuracy, learning rate, and elapsed seconds.

The run directory contains:

- `best_model.pt`, selected by lowest validation loss, and `run_summary.json`;
- `metrics.csv` and `learning_curves.png`;
- validation/test confusion matrices and per-class validation metrics in the
  summary;
- `top_failure_cases.csv` (20 highest per-image validation losses) and
  `top_failure_cases.png` (the five hardest examples);
- `batch_preview.png` and `prediction_preview.png`.

Generate the editable PowerPoint presentation from a completed run:

```bash
python make_presentation.py --run-dir outputs/residual_run --baseline-metrics outputs/metrics.csv
```

The presentation compares the saved baseline validation metrics with the new
run, explains the architecture and training recipe, and includes the actual
learning curves and failure-case inspection. To rerun faster for a smoke test,
set `--epochs 1 --sanity-steps 2` and use a separate output directory.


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

