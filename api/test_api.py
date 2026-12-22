"""Small API integration checks using temporary fixtures, not real predictions."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient
from PIL import Image

from api import main


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patch = patch.object(main, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.temp.cleanup)
        settings = {
            "dataset": {"raw_dir":"data/raw/elpv-dataset","splits_dir":"data/splits","image_size":128},
            "results": {"checkpoints_dir":"results/checkpoints","metrics_dir":"results/metrics"},
            "experiments":{"seeds":[42,123,456,789,1024]}
        }
        (self.root / "configs").mkdir()
        (self.root / "configs" / "experiment.yaml").write_text(yaml.safe_dump(settings))
        dataset = self.root / "data/raw/elpv-dataset"
        (dataset / "images").mkdir(parents=True)
        (dataset / "labels.csv").write_text("fixture")
        rows = []
        for i, (tech, label, split) in enumerate([
            ("mono",0,"train"),("mono",1,"test"),("poly",0,"test"),
        ]):
            name = f"images/cell{i}.png"
            Image.new("L", (16,16), 110).save(dataset / name)
            rows.append({"image_path":name,"defect_probability":float(label),"cell_type":tech,"label":label,"is_uncertain":False,"split":split})
        write_csv(self.root / "data/splits/dataset_splits.csv", rows)
        metrics = self.root / "results/metrics/formal"
        write_csv(metrics / "experiment_summary.csv",[{"variant":"main","experiment":"E1","f1_mean":0.5}])
        write_csv(metrics / "bootstrap_results.csv",[{"variant":"main","comparison":"mono_to_poly_gap","metric":"f1","estimate":0.1}])
        write_csv(metrics / "all_experiment_results.csv",[{"variant":"main","experiment":"E1","seed":42,"f1":0.5}])
        self.client = TestClient(main.app)

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["checkpoints"], 0)
        self.assertEqual(response.json()["expected_checkpoints"], 25)

    def test_samples_are_held_out(self):
        response = self.client.get("/api/samples")
        self.assertEqual(response.status_code, 200)
        self.assertEqual({row["id"] for row in response.json()}, {1,2})
        self.assertEqual(self.client.get("/api/samples/0/image").status_code, 404)
        self.assertEqual(self.client.get("/api/samples/1/image").status_code, 200)

    def test_invalid_upload_rejected(self):
        response = self.client.post("/api/predict",files={"image":("bad.png", b"not an image", "image/png")})
        self.assertEqual(response.status_code, 422)

    def test_research_csv_numbers(self):
        response = self.client.get("/api/research")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"][0]["f1_mean"], 0.5)
        self.assertEqual(response.json()["runs"][0]["seed"], 42)

    def test_matched_mono_reuses_main(self):
        self.assertEqual(main.checkpoint_path("matched", "mono", 42).name, "main_mono_seed42.pt")


if __name__ == "__main__":
    unittest.main()
