# Training metrics JSON

Every training runner writes the following files into `args.experiment_path`
(the run directory under `experiments/`). No extra CLI flag is required.

| File | Purpose |
|---|---|
| `run_metadata.json` | Resolved config, model/backbone, class order, seed, parameter counts, PyTorch version, split identity and metric units |
| `metrics_history.json` | One entry per completed epoch, written atomically after each epoch |
| `final_metrics.json` | Actual evaluated checkpoint and epoch, selected validation scores, last epoch, final test scores, and a flat `table_row` |
| `test_predictions.json` | Final test segment IDs, true labels, predicted labels and class order |

Classification summaries for train, validation and test contain:

- Sample count, loss and ordinary cross-entropy.
- Accuracy and balanced accuracy.
- Precision, recall and F1 with macro, micro and support-weighted averaging.
- Cohen's kappa, Matthews correlation coefficient.
- Per-class precision, recall, F1 and support, plus a confusion matrix in the
  fixed `class_names` order (rows=true, columns=predicted).

Training `loss` is the actual objective, including auxiliary terms used by the
runner; evaluation `loss` is ordinary cross-entropy. `loss_type` identifies this.
Training metrics describe observed augmented batches, not a second evaluation
pass over the training dataset. Losses are weighted by batch sample count.
Macro averages include all configured classes; balanced accuracy averages recall
only over classes represented in the true labels. Undefined kappa is JSON `null`.

All accuracy/precision/recall/F1 scores in these JSON files are **fractions in
[0, 1]**. Kappa and MCC retain their [-1, 1] coefficient scale. Multiply scores
by 100 when displaying percentages in a plot or LaTeX table. Console and legacy
CSV/NPZ outputs may use different units; prefer this consistent JSON schema.

Each epoch records `epoch`, `train`, `validation`, `learning_rates` (rates used
for that epoch), `duration_seconds`, and `selected_best`. Validation is `null`
when that epoch was not evaluated. Existing runner epoch numbering is retained.
The final held-out test set is evaluated after training, not every epoch.
The plain baseline runner now also performs that final evaluation when a test
configuration is present. Test predictions are stored only for final evaluation.

Files are valid strict JSON: tensors/NumPy values are converted, and nonfinite
numbers become `null`. Distributed workers aggregate metric data; only rank zero
writes. HeliALS evaluation IDs remove duplicate samples introduced by distributed
sampler padding. Training counts reflect all sampled observations, including
padding/repeats. This logging does not change the runner's checkpoint-selection
criterion; final results identify the checkpoint actually loaded.

History is saved each epoch, so completed epochs survive interruption.
`final_metrics.json` has `status: running` until final evaluation completes.
The final-paper entry point rejects resume because exact RNG/scheduler replay is not implemented.
The lower-level recorder retains support for old workflows: on resume, history is retained only up to the resumed checkpoint epoch to avoid
stale future rows. Model/backbone, class and split metadata must match. Starting
a fresh run in an existing directory archives prior JSON files under
`metrics_archive/<timestamp>/` rather than silently discarding them.

Use the fixed and multisensor `--finetune_test` routes for final experiments.
Legacy entry points are rejected. Current secondary outputs use percentages for
accuracy/precision/recall/F1 and raw coefficients for kappa/MCC, on the same
globally deduplicated samples as JSON. The latest tied validation maximum is
reported consistently. Run metadata includes implementation content hashes.

## Plot inputs

```python
import json
from pathlib import Path

run = Path('experiments/.../your_run')
rows = json.loads((run / 'metrics_history.json').read_text())['epochs']
epochs = [r['epoch'] for r in rows]
train_loss = [r['train']['loss'] for r in rows]
validated = [r for r in rows if r['validation'] is not None]
val_epochs = [r['epoch'] for r in validated]
val_accuracy_percent = [100 * r['validation']['accuracy'] for r in validated]
```

## LaTeX table inputs

```python
result = json.loads((run / 'final_metrics.json').read_text())
row = result['table_row']
name = row.get('backbone') or row['model']
accuracy_percent = 100 * row['accuracy']
f1_macro_percent = 100 * row['f1_macro']
# Escape model names before inserting them into LaTeX.
```

Checks use known predictions and small CPU fixtures running the actual baseline
and fusion training functions. They do not constitute full dataset training or
multi-process distributed training validation.
