# Research Protocol

## Experimental Design

Four experimental configurations:

- E1: Mono to Poly
- E2: Poly to Mono
- E3: Mono to Mono
- E4: Poly to Poly

## Experimental Variants

### Main

All available training annotations.

### Matched

Both technologies use 687 training images.
The Poly training subset is selected using stratified
sampling with the fixed split seed of 42.

Source validation and test sets remain unchanged.

### Certain

Exclude annotations with defect probabilities of
1/3 and 2/3 while preserving original split assignments.

## Training Configuration

- Architecture: Baseline CNN
- Trainable parameters: 224,097
- Input resolution: 128 x 128
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Maximum epochs: 50
- Early stopping patience: 7
- Loss: Weighted BCEWithLogitsLoss
- Checkpoint selection: Minimum source validation loss
- Random seeds: 42, 123, 456, 789, 1024

## Threshold Selection

Maximize F1-score on source validation data.

Search range: 0.05 to 0.95
Increment: 0.01

For tied scores, select the threshold closest to 0.5.
If still tied, select the lower threshold.

## Evaluation

Primary metrics:

- Recall
- F1-score
- AUROC

Secondary metrics:

- Accuracy
- Precision

All final test evaluations are performed after
completion of the formal model training stage.

## Statistical Analysis

Report mean and sample standard deviation across
five training seeds.

Calculate paired transfer gaps on identical
target test images.

Use 2,000 bootstrap iterations and 95% confidence
intervals.

## Research Integrity

No target test results will be used to select
hyperparameters, checkpoints or decision thresholds.

All results will be reported regardless of whether
they support the proposed hypotheses.
