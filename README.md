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
