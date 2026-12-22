"""Supplementary ImageNet-pretrained ResNet-18 comparison for the ELPV study.

Run from the existing repository:
    python -m scripts.run_transfer_learning --seed 42

This uses fixed, cached features from a frozen ResNet-18 and trains two
binary linear classification heads (one per source cell technology). The
original CNN checkpoints, configuration, splits and formal results are read
only. All new outputs go to separate transfer_learning subdirectories.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.yaml"
EXPERIMENTS = {"E1": ("mono", "poly"), "E2": ("poly", "mono"),
               "E3": ("mono", "mono"), "E4": ("poly", "poly")}
METRICS = ("accuracy", "precision", "recall", "f1", "auroc")
CLASSES = ["Functional", "Defective"]
# The ImageNet channel statistics expected by the pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_protocol(root=ROOT):
    """Reuse the existing split manifest instead of generating new splits."""
    config_path = root / "configs" / "experiment.yaml"
    with config_path.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    dataset = config["dataset"]
    manifest = root / dataset["splits_dir"] / "dataset_splits.csv"
    df = pd.read_csv(manifest)
    needed = {"image_path", "cell_type", "label", "split"}
    if not needed <= set(df.columns):
        raise ValueError(f"Missing split columns: {needed - set(df.columns)}")
    if df[list(needed)].isna().any().any() or df.image_path.duplicated().any():
        raise ValueError("The split manifest has missing values or duplicate image paths.")
    if not set(df.label) <= {0, 1}:
        raise ValueError("Expected binary labels (0=functional, 1=defective).")
    if set(df.cell_type) != {"mono", "poly"} or set(df.split) != {"train", "validation", "test"}:
        raise ValueError("Expected mono/poly and train/validation/test in the existing manifest.")
    for source in ("mono", "poly"):
        for split in ("train", "validation", "test"):
            subset = df[(df.cell_type == source) & (df.split == split)]
            if set(subset.label) != {0, 1}:
                raise ValueError(f"{source}/{split} must contain both classes.")
    raw = root / dataset["raw_dir"]
    if not raw.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {raw}")
    labels = sorted(raw.rglob("labels.csv"))
    if (raw / "images").is_dir():
        image_root = raw.resolve()
    elif len(labels) == 1:
        image_root = labels[0].parent.resolve()
    else:
        raise FileNotFoundError("Cannot locate the ELPV images folder using labels.csv.")
    missing = []
    for value in df.image_path:
        path = (image_root / str(value)).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            missing.append(value)
    if missing:
        raise FileNotFoundError(f"{len(missing)} split images are unavailable; first: {missing[0]}")
    protocol_hash = hashlib.sha256(config_path.read_bytes() + manifest.read_bytes()).hexdigest()
    outputs = {key: root / config["results"][key] / "transfer_learning"
               for key in ("checkpoints_dir", "metrics_dir", "predictions_dir", "figures_dir")}
    return config, df, image_root, outputs, protocol_hash


def partition(df, source, split):
    return df[(df.cell_type == source) & (df.split == split)].reset_index(drop=True)


def validate_baseline(root, config, df, seed):
    """Verify that the formal CNN rows match direction, seed and target support."""
    path = root / config["results"]["metrics_dir"] / "formal" / "all_experiment_results.csv"
    data = pd.read_csv(path)
    required = {"variant", "experiment", "source", "target", "seed", "total_samples",
                "tn", "fp", "fn", "tp", *METRICS}
    if not required <= set(data.columns):
        raise ValueError(f"Baseline CSV missing columns: {required - set(data.columns)}")
    data = data[(data.variant == "main") & (pd.to_numeric(data.seed) == seed)]
    rows = {}
    for experiment, (source, target) in EXPERIMENTS.items():
        subset = data[(data.experiment == experiment) & (data.source == source) & (data.target == target)]
        if len(subset) != 1:
            raise ValueError(f"Expected one main BaselineCNN row for {experiment}, seed {seed}.")
        row = subset.iloc[0]
        test = partition(df, target, "test")
        if (int(row.total_samples) != len(test)
                or int(row.tn + row.fp) != int((test.label == 0).sum())
                or int(row.fn + row.tp) != int((test.label == 1).sum())):
            raise ValueError(f"Baseline {experiment} test support does not match the manifest.")
        rows[experiment] = row
    return rows


def set_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ELImages:
    """Map-style dataset for frozen feature extraction.

    The grayscale intensity is replicated into three channels to use the
    ImageNet-pretrained ResNet without changing its first convolution.
    """
    def __init__(self, frame, root, transform):
        self.paths = frame.image_path.tolist()
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            rgb = image.convert("L").convert("RGB")
            return self.transform(rgb)


def image_transforms(size, augment, transforms):
    # Keep the original study's 128×128 input resolution. Unlike the
    # grayscale baseline, pretrained ResNet uses ImageNet normalization.
    operations = [transforms.Resize((size, size))]
    if augment:
        # Flips preserve the functional/defective class without adding
        # artificial defects or cropping away parts of the solar cell.
        operations += [transforms.RandomHorizontalFlip(p=0.5),
                       transforms.RandomVerticalFlip(p=0.5)]
    operations += [transforms.ToTensor(),
                   transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(operations)


def extract_features(frame, image_root, transform, encoder, device, batch_size, torch, description):
    """Extract once and store ordinary CPU tensors in memory (no gradient graph)."""
    dataset = ELImages(frame, image_root, transform)
    batches = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=False, num_workers=0)
    chunks = []
    encoder.eval()  # Keeps pretrained BatchNorm running statistics frozen.
    start = time.perf_counter()
    with torch.no_grad():
        for number, images in enumerate(batches, start=1):
            chunks.append(encoder(images.to(device)).cpu())
            if number == 1 or number % 10 == 0 or number == len(batches):
                print(f"  {description}: {min(number * batch_size, len(dataset))}/{len(dataset)} "
                      f"images ({time.perf_counter()-start:.1f}s)", flush=True)
    return torch.cat(chunks, dim=0)


def optimize_threshold(labels, scores):
    """Maximize F1 on source validation data only; ties closest to 0.5."""
    candidates = np.linspace(0.05, 0.95, 91)
    return float(max(candidates, key=lambda threshold: (
        f1_score(labels, scores >= threshold, zero_division=0), -abs(threshold - 0.5), -threshold,
    )))


def evaluate_scores(labels, scores, threshold):
    """One binary decision threshold and threshold-independent AUROC."""
    predicted = (np.asarray(scores) >= threshold).astype(int)
    actual = np.asarray(labels, dtype=int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "auroc": float(roc_auc_score(actual, scores)),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_samples": int(len(actual)),
    }, predicted


def head_probabilities(head, features, device, batch_size, torch):
    head.eval()
    with torch.no_grad():
        return torch.cat([
            torch.sigmoid(head(chunk.to(device)).reshape(-1)).cpu()
            for chunk in features.split(batch_size)
        ]).numpy()


def train_head(source, train_features, train_labels, val_features, val_labels,
               config, seed, device, epochs, batch_size, torch):
    """Train a dropout + linear head on original and one augmented feature view."""
    set_seed(seed, torch)
    nn = torch.nn
    head = nn.Sequential(nn.Dropout(float(config["model"]["dropout"])),
                         nn.Linear(train_features.shape[1], 1)).to(device)
    negatives = int((train_labels == 0).sum())
    positives = int((train_labels == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives, device=device))
    optimizer = torch.optim.Adam(head.parameters(), lr=float(config["training"]["learning_rate"]))
    targets = torch.tensor(train_labels, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(train_features, targets)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                         generator=generator, num_workers=0)
    val_targets = torch.tensor(val_labels, dtype=torch.float32, device=device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = int(config["training"]["early_stopping_patience"])
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        head.train()
        train_loss = 0.0
        correct = 0
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(features).reshape(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
            correct += int(((logits.detach() >= 0) == (labels == 1)).sum().item())

        head.eval()
        with torch.no_grad():
            # Only validation data selects the checkpoint and threshold.
            val_logits = head(val_features.to(device)).reshape(-1)
            val_loss = criterion(val_logits, val_targets).item()
            val_accuracy = ((val_logits >= 0) == (val_targets == 1)).float().mean().item()
        entry = {"epoch": epoch, "train_loss": train_loss / len(dataset),
                 "val_loss": val_loss, "train_accuracy": correct / len(dataset),
                 "val_accuracy": val_accuracy}
        history.append(entry)
        print(f"  {source} | Epoch {epoch:02}/{epochs} | "
              f"Train loss {entry['train_loss']:.4f} | Val loss {val_loss:.4f} | "
              f"Val accuracy {val_accuracy:.4f}", flush=True)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(head.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping: no validation loss improvement for {patience} epochs.")
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    head.load_state_dict(best_state)
    head.eval()
    val_scores = head_probabilities(head, val_features, device, batch_size, torch)
    threshold = optimize_threshold(val_labels, val_scores)
    return head, threshold, best_epoch, best_loss, pd.DataFrame(history), float(negatives / positives)


def save_curves(history, file, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color in [("train", "#176658"), ("val", "#527b98")]:
        axes[0].plot(history.epoch, history[f"{label}_loss"], label=label, color=color)
        axes[1].plot(history.epoch, history[f"{label}_accuracy"], label=label, color=color)
    axes[0].set(title="Weighted BCE loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Accuracy (threshold = 0.5)", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.03))
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(file, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_test_outputs(experiment, source, target, seed, frame, scores, predictions, metrics, out):
    name = f"resnet18_{experiment}_seed{seed}"
    labels = frame.label.to_numpy(dtype=int)
    report = classification_report(labels, predictions, labels=[0, 1],
                                   target_names=CLASSES, zero_division=0)
    report_dict = classification_report(labels, predictions, labels=[0, 1],
                                        target_names=CLASSES, output_dict=True, zero_division=0)
    (out["metrics_dir"] / f"{name}_classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(report_dict).transpose().to_csv(out["metrics_dir"] / f"{name}_classification_report.csv")
    saved = frame[["image_path", "cell_type", "label"]].copy()
    saved["defect_score"] = scores
    saved["predicted_label"] = predictions
    saved["threshold"] = metrics["threshold"]
    saved.to_csv(out["predictions_dir"] / f"{name}_predictions.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ConfusionMatrixDisplay.from_predictions(labels, predictions, labels=[0, 1],
                                           display_labels=CLASSES, cmap="Blues", ax=axes[0],
                                           colorbar=False)
    axes[0].set_title(f"Confusion matrix (threshold {metrics['threshold']:.2f})")
    RocCurveDisplay.from_predictions(labels, scores, name="ResNet-18", ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "--", color="#a0a0a0", label="Chance")
    axes[1].legend(loc="lower right")
    axes[1].set_title("ROC curve")
    fig.suptitle(f"{experiment}: {source.upper()} → {target.upper()} | seed {seed}")
    fig.tight_layout()
    fig.savefig(out["figures_dir"] / f"{name}_evaluation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def comparison_table(results, baseline_rows):
    """Use one matched baseline seed, not the five-seed aggregate."""
    comparisons = []
    for item in results:
        baseline = baseline_rows[item["experiment"]]
        row = {key: item[key] for key in ("experiment", "source", "target", "seed", "total_samples")}
        for metric in METRICS:
            row[f"baseline_{metric}"] = float(baseline[metric])
            row[f"resnet18_{metric}"] = item[metric]
            row[f"delta_{metric}"] = row[f"resnet18_{metric}"] - row[f"baseline_{metric}"]
        comparisons.append(row)
    return pd.DataFrame(comparisons)


def save_comparison_plot(table, file):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    x = np.arange(len(table))
    for axis, metric, title in zip(axes, ("recall", "f1", "auroc"), ("Recall", "F1-score", "AUROC")):
        axis.bar(x - 0.18, table[f"baseline_{metric}"], width=0.36, label="BaselineCNN", color="#527b98")
        axis.bar(x + 0.18, table[f"resnet18_{metric}"], width=0.36, label="ResNet-18", color="#176658")
        axis.set(xticks=x, xticklabels=table.experiment.tolist(), ylim=(0, 1.05), title=title)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(file, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None, help="Override the original maximum epoch count.")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--check-only", action="store_true", help="Validate the existing dataset and baseline results; do not download or train.")
    args = parser.parse_args()
    config, df, image_root, out, protocol_hash = load_protocol()
    if args.seed not in config["experiments"]["seeds"]:
        parser.error("Choose a seed from configs/experiment.yaml.")
    epochs = args.epochs if args.epochs is not None else int(config["training"]["epochs"])
    if epochs <= 0 or args.threads <= 0:
        parser.error("Epochs and threads must be positive.")
    baseline = validate_baseline(ROOT, config, df, args.seed)
    print("=== SUPPLEMENTARY TRANSFER LEARNING: RESNET-18 ===", flush=True)
    print("Existing split counts:")
    print(pd.crosstab(df.cell_type, df.split).to_string())
    print(f"Baseline matched for all four directions (main, seed {args.seed}).")
    if args.check_only:
        print("Dataset, manifest and baseline compatibility checks passed.")
        return

    # Import later so input validation can run without loading PyTorch.
    import torch
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose --device cpu or auto.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    batch_size = int(config["training"]["batch_size"])
    size = int(config["dataset"]["image_size"])
    for directory in out.values():
        directory.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed, torch)
    started = time.perf_counter()
    print(f"Device: {device}; seed: {args.seed}; image size: {size}; max epochs: {epochs}")
    print("Loading ImageNet-pretrained ResNet-18 (first run may download weights)...", flush=True)
    encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in encoder.parameters():
        param.requires_grad = False
    feature_dim = encoder.fc.in_features
    encoder.fc = torch.nn.Identity()
    encoder.to(device).eval()
    original = image_transforms(size, False, transforms)
    augmented = image_transforms(size, True, transforms)
    heads = {}

    # Test images are deliberately not accessed by the fitting/selection loops.
    for source in ("mono", "poly"):
        print(f"\n=== TRAINING SOURCE: {source.upper()} ===", flush=True)
        train = partition(df, source, "train")
        validation = partition(df, source, "validation")
        labels = train.label.to_numpy(dtype=int)
        val_labels = validation.label.to_numpy(dtype=int)
        set_seed(args.seed, torch)
        print("Extracting frozen features (original + one random flipped view per training image).", flush=True)
        original_features = extract_features(train, image_root, original, encoder, device, batch_size, torch, "Train original")
        aug_features = extract_features(train, image_root, augmented, encoder, device, batch_size, torch, "Train augmented")
        val_features = extract_features(validation, image_root, original, encoder, device, batch_size, torch, "Validation")
        train_features = torch.cat([original_features, aug_features], dim=0)
        head, threshold, best_epoch, best_loss, history, pos_weight = train_head(
            source, train_features, np.concatenate([labels, labels]), val_features, val_labels,
            config, args.seed, device, epochs, batch_size, torch)
        name = f"resnet18_{source}_seed{args.seed}"
        torch.save({
            "architecture": "resnet18", "pretrained_weights": "IMAGENET1K_V1",
            "feature_dim": feature_dim, "head_state_dict": {k: v.cpu() for k,v in head.state_dict().items()},
            "dropout": float(config["model"]["dropout"]), "source": source, "seed": args.seed,
            "threshold": threshold, "best_epoch": best_epoch, "best_validation_loss": best_loss,
            "train_samples": len(train), "augmented_views_per_train_image": 1,
            "image_size": size, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
            "positive_weight": pos_weight, "protocol_hash": protocol_hash,
        }, out["checkpoints_dir"] / f"{name}.pt")
        history.to_csv(out["metrics_dir"] / f"{name}_history.csv", index=False)
        save_curves(history, out["figures_dir"] / f"{name}_training_curves.png", f"ResNet-18 {source.upper()} source | seed {args.seed}")
        heads[source] = (head, threshold, best_epoch, len(train), name)
        print(f"Best epoch: {best_epoch}; selected source-validation threshold: {threshold:.2f}", flush=True)
        del original_features, aug_features, val_features, train_features

    print("\n=== HELD-OUT TEST EVALUATION ===", flush=True)
    test_sets = {}
    for target in ("mono", "poly"):
        frame = partition(df, target, "test")
        features = extract_features(frame, image_root, original, encoder, device, batch_size, torch, f"Test {target}")
        test_sets[target] = (frame, features)

    results = []
    for experiment, (source, target) in EXPERIMENTS.items():
        head, threshold, best_epoch, n_train, name = heads[source]
        frame, features = test_sets[target]
        scores = head_probabilities(head, features, device, batch_size, torch)
        metrics, predictions = evaluate_scores(frame.label.to_numpy(dtype=int), scores, threshold)
        row = {"variant": "main", "architecture": "resnet18_frozen", "experiment": experiment,
               "source": source, "target": target, "seed": args.seed, "model_run": name,
               "train_samples": n_train, "best_epoch": best_epoch, **metrics}
        results.append(row)
        save_test_outputs(experiment, source, target, args.seed, frame, scores, predictions, metrics, out)
        print(f"{experiment} | {source} → {target} | "
              f"Recall {metrics['recall']:.4f} | F1 {metrics['f1']:.4f} | AUROC {metrics['auroc']:.4f}")
    df_results = pd.DataFrame(results)
    df_results.to_csv(out["metrics_dir"] / f"resnet18_seed{args.seed}_results.csv", index=False)
    compared = comparison_table(results, baseline)
    compared.to_csv(out["metrics_dir"] / f"baseline_vs_resnet18_seed{args.seed}.csv", index=False)
    save_comparison_plot(compared, out["figures_dir"] / f"baseline_vs_resnet18_seed{args.seed}.png")
    metadata = {
        "variant": "main", "seed": args.seed, "encoder": "ResNet-18 / ImageNet-1K V1",
        "frozen_encoder": True, "head": "dropout + linear", "epochs_max": epochs,
        "batch_size": batch_size, "image_size": size, "augmentation": "one cached random horizontal/vertical flip view per training image",
        "threshold_selection": "source validation F1, 0.05–0.95 step 0.01; ties closest to 0.5",
        "protocol_hash": protocol_hash, "seconds": time.perf_counter() - started,
        "device": str(device), "torch_version": torch.__version__,
    }
    (out["metrics_dir"] / f"resnet18_seed{args.seed}_protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== BASELINE CNN VS PRETRAINED RESNET-18 (MATCHED SEED) ===")
    print(compared[["experiment", "baseline_recall", "resnet18_recall",
                   "baseline_f1", "resnet18_f1", "baseline_auroc", "resnet18_auroc"]].round(4).to_string(index=False))
    print(f"\nCompleted in {metadata['seconds']:.1f} seconds. Results: {out['metrics_dir']}")
    print("Original formal CNN results have not been modified.")


if __name__ == "__main__":
    main()
