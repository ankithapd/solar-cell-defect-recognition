"""SolarInspect: inference and read-only research endpoints.

Run from the existing project's root:
    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
Variant = Literal["main", "matched", "certain"]
Source = Literal["mono", "poly", "both"]
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096

app = FastAPI(title="SolarInspect research API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def config():
    path = ROOT / "configs" / "experiment.yaml"
    if not path.is_file():
        raise HTTPException(503, "Research configuration not found. Extract api/ into the existing project root.")
    with path.open(encoding="utf-8-sig") as file:
        return yaml.safe_load(file)


def manifest_path():
    return ROOT / config()["dataset"]["splits_dir"] / "dataset_splits.csv"


def read_csv(path):
    if not path.is_file():
        raise HTTPException(503, f"Required research file is missing: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_samples():
    return {
        index: row for index, row in enumerate(read_csv(manifest_path()))
        if row["split"] == "test"
    }


def image_root():
    dataset = ROOT / config()["dataset"]["raw_dir"]
    labels = list(dataset.rglob("labels.csv"))
    if len(labels) != 1:
        raise HTTPException(503, "Expected exactly one ELPV labels.csv file.")
    return labels[0].parent.resolve()


def sample_record(sample_id):
    sample = test_samples().get(sample_id)
    if sample is None:
        raise HTTPException(404, "Held-out sample not found.")
    return sample


def sample_path(sample):
    root = image_root()
    path = (root / sample["image_path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "Dataset image not found.")
    return path


def sample_info(sample_id, row):
    return {
        "id": sample_id,
        "filename": Path(row["image_path"]).name,
        "cell_type": row["cell_type"],
        "label": int(row["label"]),
        "annotation_probability": float(row["defect_probability"]),
        "is_uncertain": row["is_uncertain"].lower() == "true",
        "image_url": f"/api/samples/{sample_id}/image",
    }


def checkpoint_path(variant, source, seed):
    if variant == "matched" and source == "mono":
        variant = "main"
    return ROOT / config()["results"]["checkpoints_dir"] / "formal" / f"{variant}_{source}_seed{seed}.pt"


@app.get("/api/health")
def health():
    settings = config()
    seeds = settings["experiments"]["seeds"]
    available = sum(
        checkpoint_path(variant, source, seed).is_file()
        for variant in ["main", "certain"]
        for source in ["mono", "poly"]
        for seed in seeds
    ) + sum(checkpoint_path("matched", "poly", seed).is_file() for seed in seeds)
    return {
        "status": "ready" if available == 5 * len(seeds) else "incomplete",
        "checkpoints": available,
        "expected_checkpoints": 5 * len(seeds),
        "seeds": seeds,
    }


@app.get("/api/samples")
def samples():
    # Deterministic examples from test data; never select by prediction quality.
    choices = test_samples()
    rng = random.Random(42)
    selected = []
    for technology in ("mono", "poly"):
        for label in (0, 1):
            ids = [
                key for key, row in choices.items()
                if row["cell_type"] == technology and int(row["label"]) == label
            ]
            for key in rng.sample(ids, min(3, len(ids))):
                selected.append(sample_info(key, choices[key]))
    return selected


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: int):
    path = sample_path(sample_record(sample_id))
    return FileResponse(path)


def decode_image(data: bytes):
    if not data:
        raise HTTPException(422, "The selected image is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Images must be at most 8 MB.")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ("PNG", "JPEG"):
                raise HTTPException(422, "Use a PNG or JPEG electroluminescence image.")
            if original.width * original.height > MAX_PIXELS:
                raise HTTPException(422, "Image dimensions are too large.")
            original.load()
            return original.convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "The file is not a readable PNG or JPEG image.") from error


@lru_cache(maxsize=12)
def load_model(path_str: str, modified_ns: int, protocol_hash: str):
    """Cache only trusted local checkpoints. The mtime detects replaced files."""
    import torch
    from src.models.baseline_cnn import BaselineCNN

    checkpoint = torch.load(path_str, map_location="cpu", weights_only=True)
    if checkpoint.get("protocol_hash") != protocol_hash:
        raise HTTPException(409, "Checkpoint protocol differs from the current configuration or dataset split.")
    model_config = checkpoint["model_config"]
    model = BaselineCNN(
        input_channels=model_config["input_channels"],
        convolution_channels=model_config["convolution_channels"],
        dropout=model_config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_image(image, variant, seed, source):
    import torch
    from src.data.transforms import get_transforms

    settings = config()
    if seed not in settings["experiments"]["seeds"]:
        raise HTTPException(422, "Seed is not part of the research protocol.")
    manifest = manifest_path()
    if not manifest.is_file():
        raise HTTPException(503, "Dataset split manifest is missing.")
    protocol_hash = hashlib.sha256(
        (ROOT / "configs" / "experiment.yaml").read_bytes() + manifest.read_bytes()
    ).hexdigest()
    predictions = []
    for technology in (["mono", "poly"] if source == "both" else [source]):
        path = checkpoint_path(variant, technology, seed)
        if not path.is_file():
            raise HTTPException(503, f"Checkpoint missing: {path.name}")
        model, checkpoint = load_model(str(path), path.stat().st_mtime_ns, protocol_hash)
        transform = get_transforms(
            image_size=settings["dataset"]["image_size"],
            training=False,
            mean=checkpoint["mean"],
            std=checkpoint["std"],
        )
        tensor = transform(image).unsqueeze(0)
        with torch.inference_mode():
            score = torch.sigmoid(model(tensor)).item()
        threshold = float(checkpoint["threshold"])
        predictions.append({
            "source": technology,
            "model_run": path.stem,
            "seed": seed,
            "variant": variant,
            "defect_score": score,
            "threshold": threshold,
            "predicted_label": int(score >= threshold),
            "best_epoch": checkpoint["best_epoch"],
            "training_samples": checkpoint["train_samples"],
        })
    return predictions


@app.post("/api/predict")
def upload_predict(
    image: UploadFile = File(...),
    variant: Variant = Form("main"),
    seed: int = Form(42),
    source: Source = Form("both"),
):
    try:
        decoded = decode_image(image.file.read(MAX_BYTES + 1))
    finally:
        image.file.close()
    return {
        "image": {"width": decoded.width, "height": decoded.height},
        "predictions": predict_image(decoded, variant, seed, source),
    }


class SampleRequest(BaseModel):
    sample_id: int
    variant: Variant = "main"
    seed: int = 42
    source: Source = "both"


@app.post("/api/predict/sample")
def predict_sample(request: SampleRequest):
    row = sample_record(request.sample_id)
    decoded = decode_image(sample_path(row).read_bytes())
    return {
        "sample": sample_info(request.sample_id, row),
        "image": {"width": decoded.width, "height": decoded.height},
        "predictions": predict_image(decoded, request.variant, request.seed, request.source),
    }


def numeric_rows(path):
    rows = read_csv(path)
    for row in rows:
        for key, value in row.items():
            if key in {"variant", "experiment", "comparison", "metric", "source", "target", "model_run"}:
                continue
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


@app.get("/api/research")
def research():
    directory = ROOT / config()["results"]["metrics_dir"] / "formal"
    return {
        "summary": numeric_rows(directory / "experiment_summary.csv"),
        "bootstrap": numeric_rows(directory / "bootstrap_results.csv"),
        "runs": numeric_rows(directory / "all_experiment_results.csv"),
    }
