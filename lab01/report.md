# Lab 1: Environment and first system measurements

## 1. Goal

Set up a reproducible Python environment, train a linear and a tree-ensemble baseline, measure what each model costs to run, and decide which deployment tiers it fits.

## 2. Method

**Environment.** Python 3.11.8 in a virtual environment; versions are listed in `results/versions.txt`. One deviation from the manual: it pins `pyarrow==16.1.0`, but `mlflow==2.14.1` requires `pyarrow<16`, so the two cannot be installed together. `pyarrow==15.0.2` is used instead. pyarrow is not used in this lab.

**Hardware.** Windows 11 laptop, Intel Core i5-12450HX, 15.7 GB RAM, CPU only.

**Data and models.** Breast Cancer Wisconsin, 30 features, stratified 70/30 split (398 train, 171 test), `random_state=42`. Logistic Regression (`max_iter=1000`) and Random Forest (100 trees). No feature scaling, as the manual specifies only the estimators.

**Measurements.**

- Training time: 1 warm-up, then the median of 5 runs.
- Inference latency: 1 warm-up, then the median of 100 single-sample `predict` calls.
- Model size: size of the `joblib.dump` file. Both models are saved (`model_logreg.joblib`, `model_random_forest.joblib`); `model.joblib` is a copy of the linear one.
- Peak memory: process RSS sampled with `psutil` about every millisecond, in a fresh process for each model and phase. The operation is repeated for 2 s so that short runs are observed. "Start" is the RSS after imports and data loading, before the measured operation.

## 3. Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Test accuracy | 0.9415 | 0.9357 |
| Training time, median (ms) | 297.5 | 117.5 |
| Single-sample inference, median (ms) | 0.033 | 1.600 |
| Model size (bytes) | 1 055 | 290 889 |
| Model size (KB) | 1.03 | 284.07 |
| Training RSS, start → peak (MB) | 142.5 → 143.2 | 142.5 → 143.1 |
| Inference RSS, start → peak (MB) | 142.4 → 142.5 | 142.3 → 143.6 |

Logistic Regression stopped at the 1000-iteration limit without converging (the features are on very different scales). Its accuracy and training time describe this unconverged fit.

A second full run of the measurements gave the same deployment decisions. Training time varied the most (Random Forest: 140 ms and 118 ms).

### Resource budgets

A model passes a tier if inference peak RSS fits in the tier's memory (upper bound of the range; no upper limit for Cloud), and latency and size are within limits.

| Tier | Budget (memory / latency / size) | Logistic Regression | Random Forest |
|---|---|---|---|
| Cloud | ≥ 1 GB / ≤ 100 ms / ≤ 500 MB | fits | fits |
| Edge | 256–1024 MB / ≤ 50 ms / ≤ 50 MB | fits | fits |
| Mobile | 64–256 MB / ≤ 20 ms / ≤ 10 MB | fits, with a condition | fits, with a condition |
| TinyML | ≤ 256 KB / ≤ 10 ms / ≤ 100 KB | fails: memory | fails: memory and size |

**Deployment argument.**

- **Cloud and Edge:** both models are far inside every limit (about 143 MB of memory, under 2 ms, under 0.3 MB).
- **Mobile:** latency and size pass easily. Memory passes only on devices that can give the process at least about 144 MB; a 64 MB device could not run this Python process.
- **TinyML:** neither model can run as measured. The Python process alone needs hundreds of times more than 256 KB. The linear model's file (1 KB) would be small enough, so it could plausibly run if its coefficients were exported to C code without Python. This was not tested. The Random Forest file (284 KB) exceeds the 100 KB limit, so it would also need fewer or shallower trees.

**Limitations.** All timings and memory values come from a laptop, not from edge, mobile or microcontroller hardware; real latency on those devices would be higher. Memory is dominated by the interpreter and libraries, so the RSS differences between the two models (about 1 MB) are too small to rank them.

## 4. Conclusions

1. The simpler model is the better choice here: Logistic Regression is about 48 times faster per prediction and 276 times smaller than the Random Forest, with no loss of accuracy. The accuracy gap is one test sample out of 171, too small to call it more accurate.
2. Training cost and inference cost do not go together. Logistic Regression took longer to train (it ran all 1000 iterations) but was much cheaper to use.
3. For small models the memory budget is set by the software stack, not by the model. About 142 MB is already in use before training or prediction starts, so moving to TinyML requires removing the Python runtime, not only shrinking the model.
