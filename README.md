# MachineLearning
460-4162/01 | Winter 2026/27

## Banana ripeness baseline

This repository contains a pure-PyTorch Milestone 1 baseline. It uses the
dataset's real folder labels and deliberately implements a custom `Dataset`,
`DataLoader`, `nn.Module`, explicit forward/loss/backward/optimizer steps, and
a tiny-slice overfit sanity check. No class is split or pseudo-labeled.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the Roboflow API key.

```bash
export ROBOFLOW_API_KEY="35UXIlutAa1tF0GxX1ee"
python download_dataset.py
```

Run training:

```bash
python train.py --data roboflow
```

The script writes two visualizations:

- `outputs/batch_preview.png` shows a transformed input batch with dataset
  labels. It is the required data-pipeline inspection, not a prediction.
- `outputs/prediction_preview.png` shows the trained model's true label versus
  predicted label on validation images.

Training also writes:

- `outputs/best_model.pt`, selected by lowest validation loss;
- `outputs/metrics.csv`, containing loss and accuracy for every epoch;
- `outputs/validation_confusion_matrix.png`;
- `outputs/test_confusion_matrix.png` when a test split is provided.


How does it work?

1. Discover class folders and create integer labels
2. Create train, validation, and test datasets
3. Create DataLoaders
4. Inspect one transformed training batch
5. Run the tiny overfit sanity check
6. Initialize a fresh CNN
7. Train on training batches
8. Evaluate on validation batches
9. Save the best validation checkpoint
10. Stop early if validation stops improving
11. Reload the best checkpoint
12. Evaluate on validation and test data
13. Save metrics, confusion matrices, and previews


During training:
1. The model uses its current weights to make predictions.
2. The loss compares predictions with the correct labels.
3. `loss.backward()` calculates how each weight contributed to the error.
4. `optimizer.step()` adjusts the weights to reduce that error.

output = input × weight + bias

