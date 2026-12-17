# Machine Learning Systems — labs

Python 3.11.8.

## Setup (Windows, PowerShell)

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Lab 1

Run from the repository root:

    python lab01/src/print_versions.py
    python lab01/src/train_baselines.py
    python lab01/src/measure_cost.py
    python lab01/src/budget_fit.py

Report: [lab01/report.md](lab01/report.md).

## Lab 2

Run from the repository root:

    python lab02/src/print_versions.py
    python lab02/src/checks.py
    python lab02/src/train.py
    python lab02/src/timing.py

Report: [lab02/report.md](lab02/report.md).

## Lab 3

Run from the repository root (Fashion-MNIST is downloaded to data/ if missing):

    python lab03/src/print_versions.py
    python lab03/src/train.py
    python lab03/src/costs.py
    python lab03/src/plots.py

Report: [lab03/report.md](lab03/report.md).

## Lab 4

One command (downloads UCI Adult to data/openml if missing, writes data/processed/):

    python lab04/src/pipeline.py

Tests: `python -m pytest lab04/src`

Report: [lab04/report.md](lab04/report.md), data card: [lab04/data_card.md](lab04/data_card.md).

## Lab 5

Run from the repository root (`moons.py` takes about 12 minutes):

    python lab05/src/print_versions.py
    python lab05/src/verify.py
    python lab05/src/moons.py
    python lab05/src/execution.py

Tests: `python -m pytest lab05/src`

Report: [lab05/report.md](lab05/report.md).

## Lab 6

Run from the repository root. One training run, with optional overrides:

    python lab06/src/train.py
    python lab06/src/train.py --set optimizer.name=sgd --set optimizer.lr=0.01

All studies (about 1 hour on a laptop CPU), then the accumulation check:

    python lab06/src/studies.py
    python lab06/src/accumulation_check.py

MLflow runs are stored in data/mlflow: `mlflow ui --backend-store-uri data/mlflow`

Report: [lab06/report.md](lab06/report.md), configuration: [lab06/config.yaml](lab06/config.yaml).

## Lab 7

Run from the repository root, in this order (about 1.5 hours on a laptop CPU; saved models go to data/lab07_models):

    python lab07/src/print_versions.py
    python lab07/src/pruning.py
    python lab07/src/distill.py
    python lab07/src/measure.py

Report: [lab07/report.md](lab07/report.md).

## Lab 8

Needs the models saved by Lab 7 in data/lab07_models. Run from the repository root, with the machine otherwise idle (`variants.py` takes about 7 minutes):

    python lab08/src/print_versions.py
    python lab08/src/manual_quant.py
    python lab08/src/variants.py

Report: [lab08/report.md](lab08/report.md). Project baseline: [project/README.md](project/README.md).

## Lab 9

Plug in the laptop, close other applications, then run from the repository root (about 10 minutes; the argument is the ISO code of the country for the carbon estimate):

    python lab09/src/run_all.py POL
    python lab09/src/check_export.py

Protocol: [lab09/protocol.md](lab09/protocol.md). Report: [lab09/report.md](lab09/report.md).

## Lab 10

Tests (36, no PyTorch needed; the same command runs in GitHub Actions, see `.github/workflows/ci.yml`):

    python -m pytest lab10/tests

Run the service (`GET /health`, `POST /predict`, interactive docs at `/docs`):

    uvicorn app:app --app-dir lab10/src

Load test (plugged in, other applications closed, about 4 minutes), drift simulation, daily drift check of `lab10/logs/requests.jsonl`:

    python lab10/src/loadtest.py
    python lab10/src/drift_demo.py
    python lab10/src/check_drift.py

`python lab10/src/export_model.py` recreates the model artifact and the fixed test data from the project baseline (needs PyTorch).

Report: [lab10/report.md](lab10/report.md).
