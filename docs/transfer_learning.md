# Supplementary pretrained ResNet-18 comparison

## Purpose

This is a supplementary single-seed transfer learning benchmark that satisfies the Phase II requirement to compare the original CNN with a pretrained model. It is separate from the original five-seed, three-variant cross-technology research protocol. No formal CNN result, checkpoint, split, or configuration is overwritten.

## Run

From the repository root with the established Python 3.11 virtual environment:

```powershell
python -m scripts.run_transfer_learning --seed 42 --check-only
python -m scripts.run_transfer_learning --seed 42
```

The first command validates all image paths and the existing four BaselineCNN test rows, including their class support. The second downloads the official ImageNet-1K V1 weights on first use (internet required), extracts fixed features, trains the heads, and saves the real results. Existing PyTorch, Torchvision, NumPy, pandas, matplotlib, scikit-learn, Pillow and PyYAML dependencies are used. The default CPU worker setting is capped at four PyTorch threads and the data loader uses zero worker processes for Windows compatibility. Use `--threads 2` if you need to reduce CPU load.

## Method

- Existing ELPV binary labels, train/validation/test manifest and main variant; no new split.
- Seed 42 for both source models. Monocrystalline and polycrystalline heads are fitted separately.
- Resize to the original 128 × 128 resolution. Replicate grayscale intensity into RGB channels and normalize by the ImageNet means and standard deviations; the baseline CNN uses its own source normalization.
- Load Torchvision ResNet-18 `IMAGENET1K_V1` weights; freeze the entire encoder, including BatchNorm statistics via evaluation mode. Replace the original classification layer with identity for 512-dimensional feature extraction.
- Cache one original and one randomly horizontally/vertically flipped training view per image in memory. Validation and test images are not augmented. This is cheaper than dynamically augmenting each image every epoch, but does not reproduce the baseline model's augmentation schedule.
- Fit a dropout plus single-output linear layer with Adam, class-weighted BCE-with-logits, and the original configuration's maximum epochs, learning rate, batch size and early-stopping patience.
- Select the head checkpoint using source validation loss; select the threshold by maximizing source validation F1 on a grid from 0.05 to 0.95 in increments of 0.01 (ties nearest 0.5). No test label is used for model selection.
- Evaluate the same two held-out target subsets in all four existing directions: E1 Mono → Poly, E2 Poly → Mono, E3 Mono → Mono, E4 Poly → Poly.
- Compare only against the existing main variant BaselineCNN seed 42, not its five-seed average. The script checks seed, source/target, total test size and class counts.
- This is a fixed-feature transfer learning comparison, not fine-tuning the ResNet backbone. Differences include pretrained architecture, input normalization and augmentation protocol. The supplementary single-seed results are descriptive and should not replace the original formal hypothesis tests.

## Saved outputs

- `results/checkpoints/transfer_learning/`: two compact trained head checkpoints. Each records the pretrained encoder identifier, preprocessing, threshold, protocol hash and training metadata. The frozen weights can be reloaded from Torchvision.
- `results/metrics/transfer_learning/`: histories, classification report text/CSV for each test direction, four ResNet metrics, paired comparison CSV and run protocol JSON.
- `results/predictions/transfer_learning/`: image-level test scores and predictions.
- `results/figures/transfer_learning/`: two training accuracy/loss plots (accuracy at threshold 0.5), four confusion matrix / ROC plots, and a model comparison chart.

## References

- Torchvision ResNet-18 weights: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- PyTorch: fixed feature extractor transfer learning: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html

The program has been syntax checked and fixture-tested for data validation, evaluation metrics, threshold selection and figure/table output. Actual ResNet training must be run on the local laptop, which contains the ELPV dataset and PyTorch installation.
