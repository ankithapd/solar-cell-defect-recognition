## Experiment Log 002 — Dataset Distribution Analysis

Date: 2026-12-15

### Objective

Investigate technology distribution, class imbalance
and annotation uncertainty within the ELPV dataset.

### Observed Results

Total images: 2,624

Technology distribution:

- Monocrystalline: 1,074 (40.93%)
- Polycrystalline: 1,550 (59.07%)

Binary class distribution:

- Functional: 1,803 (68.71%)
- Defective: 821 (31.29%)

Annotation distribution:

- Probability 0: 1,508
- Probability 1/3: 295
- Probability 2/3: 106
- Probability 1: 715

Uncertain annotations: 401 (15.28%)
Certain annotations: 2,223 (84.72%)

### Research Implications

The dataset exhibits both class imbalance and
unequal technology representation.

These observations motivate the use of:

- Stratified dataset splitting.
- Class-weighted loss.
- Recall, F1-score and AUROC evaluation.
- Equal-training-size experiments.
- Sensitivity analysis excluding uncertain annotations.

These measures will help investigate potential
confounding factors in cross-technology performance.

---

## Experiment Log 003 — Pilot CNN Training

Date: 2026-12-15

### Objective

Verify the functionality of the baseline CNN
training and validation pipeline.

### Configuration

- Source technology: Monocrystalline
- Training samples: 687
- Validation samples: 172
- Model parameters: 224,097
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Epochs: 2
- Random seed: 42
- Training device: CPU
- Loss: Weighted BCEWithLogitsLoss

### Results

| Epoch | Training Loss | Validation Loss |
| ----- | ------------- | --------------- |
| 1     | 0.8326        | 0.7266          |
| 2     | 0.7084        | 0.7054          |

Best epoch: 2
Best validation loss: 0.705447

### Conclusion

The training and validation pipeline executed
successfully. Both training and validation losses
decreased during the pilot experiment.

The model checkpoint and training history were
saved successfully.

This pilot experiment verifies implementation
functionality and is not included in the final
cross-technology research results.
