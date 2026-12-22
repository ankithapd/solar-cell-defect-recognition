# SolarInspect UI

A local Next.js + MUI interface and FastAPI adapter for the existing Solar Cell Defect Recognition research project.

## Install into the existing repository

Extract this archive in the root of `solar-cell-defect-recognition`. It adds `frontend/`, `api/` and this README. Do not overwrite any existing folder of the same name without reviewing its contents. Keep your existing `src/`, `configs/`, `data/`, `results/`, `docs/` and `.venv/` unchanged.

The application expects the previously implemented:
- `src.models.baseline_cnn.BaselineCNN`
- `src.data.transforms.get_transforms`
- `configs/experiment.yaml` and `data/splits/dataset_splits.csv` (original, unchanged bytes)
- ELPV images and labels in the configured raw dataset directory
- Formal checkpoints (25, or the selected model subset) and the formal CSV outputs:
  `experiment_summary.csv`, `all_experiment_results.csv`, `bootstrap_results.csv`.

The app reads those assets; it does not retrain, modify checkpoints, tune thresholds or overwrite research results.

## Run locally (Windows PowerShell)

Open two terminals in the project root.

Terminal 1 — backend:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r api/requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs to inspect the API. Check http://127.0.0.1:8000/api/health for checkpoint availability.

Terminal 2 — frontend (Node.js 20.9 or newer; use a supported Node LTS):

```powershell
node --version
cd frontend
npm ci
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000 in your browser.

For the production frontend verification:

```powershell
npm run typecheck
npm run build
npm run start -- --hostname 127.0.0.1 --port 3000
```

The two local services communicate through a Next.js rewrite to FastAPI on port 8000. The Python dependencies for ML come from your existing virtual environment, including CPU PyTorch and Torchvision.

## Pages

- Home: project introduction, actual held-out EL samples and entry points.
- Inspection: select a held-out sample or upload a single PNG/JPEG EL image, choose source model, experiment variant and training seed.
- Comparison: evaluate the same image using both models.
- Research: aggregate mean/SD metrics, individual seed results and bootstrapped gaps from the actual CSV files.
- About: research question, methodology and limitations.

The application uses MUI for all UI components and MUI X Charts for the main chart. It uses standard system fonts, a customized restrained light theme, and no Tailwind CSS.

## Technical safeguards

- Only trusted local checkpoint files are loaded with `weights_only=True`.
- Checkpoint protocol hashes must match the original config and split bytes.
- Source-specific statistics and the saved decision threshold are applied, with evaluation mode and no random augmentation.
- Matched-size Mono reuses the main Mono checkpoint.
- Samples are selected deterministically from the held-out split, by class and technology, not prediction quality.
- Uploaded images are limited to 8 MB and PNG/JPEG and are not persisted by the API.
- Defect scores are not calibrated probabilities; uploaded images have no verified technology or ground-truth label.
- The API is intended for loopback-only local operation, not public deployment.

## Tests

Run `python -m unittest api.test_api` from the project root to exercise the API with small temporary test fixtures. These tests do not train or load a real CNN. Run a real inspection from the UI to confirm compatibility with your own checkpoints.

The ELPV image license should be honored and attribution retained. This is a research prototype; industrial use requires additional validation and appropriate rights.
