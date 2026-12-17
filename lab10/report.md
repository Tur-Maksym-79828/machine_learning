# Lab 10: Deployment and MLOps

## 1. Goal

Deploy the project model as a validated REST service, test it automatically, measure its latency under concurrent load, and monitor it for data drift with a retraining policy.

## 2. Method

**Model artifact (task 1).** The project baseline of Lab 8: the Lab 3 CNN (20 490 parameters), exported to ONNX and served with ONNX Runtime, as the project proposal says. It is saved in `model/baseline.onnx` (83 KB) with `model/model_info.json` (hash of the file, normalisation constants, class names, accuracy and threshold). `src/export_model.py` creates both from `project/models/baseline.pt`.

| | |
|---|---|
| Input | one 28×28 grayscale image, float32, normalised as (pixel / 255 − 0.2856) / 0.3527, so every value lies in [−0.810, 2.026] |
| Output | 10 class probabilities (sum 1), the predicted class and its label, and the confidence |

*Choice to note:* "Lab 8 model accuracy" is read as the test accuracy of the project baseline committed in Lab 8 (0.8959, `project/metrics.json`). The larger pruned model of Labs 7 and 8 (0.9261) would give a different threshold; the project baseline is the one the project proposal deploys.

**Service (`src/app.py`).** FastAPI. The model is loaded once, in the startup code, and kept in the application state. `POST /predict` takes `{"image": [[...28 numbers...] × 28]}`. `GET /health` reports that the model is loaded and its file hash. Shape, type, finite values and range are checked in `src/preprocessing.py`; any violation returns HTTP **400** with a message that names the problem, including errors in the JSON itself (FastAPI's default would be 422).

**Tests (`tests/`, 36 in 4 files).** Preprocessing units (14), API tests with `TestClient` (10), the regression test (2), and monitoring logic (10). The regression test classifies the **fixed first 1000 test images** (stored in `tests/fixtures/`, so that CI needs no download) and requires accuracy ≥ 0.8959 − 0.02 = **0.8759**. The `MIN_ACCURACY` environment variable overrides the threshold.

**CI (`.github/workflows/ci.yml`).** On every push: Python 3.11, install `lab10/requirements-ci.txt` (a short list without PyTorch), run `pytest lab10/tests`. A manual run (`workflow_dispatch`) takes an optional accuracy threshold, so a deliberately failing run needs no broken code.

**Load test (`src/loadtest.py`, `src/locustfile.py`).** Locust, 1, 10, 50 and 100 users, each sending a request as soon as the previous reply arrives. 40 s per level on a fresh server; the first 10 s are dropped. Locust rounds times to whole milliseconds, so every response time is recorded separately instead. Single uvicorn process on logical processors 0, 2, 4; Locust on processor 6; one ONNX Runtime thread. Conditions as in Lab 9: plugged in, other applications closed, processor load 7.4% before the start.

**Monitoring (`src/monitoring.py`, `src/check_drift.py`).** See section 3.

## 3. Results

### Service behaviour

| Request | Reply |
|---|---|
| valid image | 200, ten probabilities, class, label, confidence |
| 27×28 array | 400 "image must have shape 28x28, got 27x28" |
| raw pixels 0–255 | 400 "pixel values must be normalised and lie in [-0.810, 2.026], got values from … to …" |
| text instead of numbers, NaN, missing `image`, invalid JSON | 400 with a message |

### Tests and regression

All 36 tests pass, also in a clean environment containing only the CI dependencies. Accuracy on the fixed 1000 images is **0.902** (threshold 0.8759). The test that sets `MIN_ACCURACY=0.99` fails as intended: `accuracy 0.9020 on 1000 test images is below 0.9900`. One test checks that the model file matches the hash that was evaluated.

### CI runs

The workflow is in the repository (`.github/workflows/ci.yml`).

- **Passing run** on push (commit `2455cbf`, 43 s, all tests passed): [run 49958457865](https://github.com/Tur-Maksym-79828/machine_learning/actions/runs/49958457865). GitHub shows one warning, that the `checkout` and `setup-python` actions are forced onto a newer Node.js version; it does not affect the result.
- **Deliberately failing run:** manual run with `min_accuracy` = 0.99: [run 49958942126](https://github.com/Tur-Maksym-79828/machine_learning/actions/runs/49958942126). The same failure was reproduced locally (see above).

### Load test

| Users | Requests | Failures | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Handler p50 (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13 674 | 0 | 476 | 1.94 | 2.54 | 3.51 | 0.20 |
| 10 | 25 949 | 0 | 884 | 10.9 | 13.4 | 19.8 | 0.42 |
| 50 | 25 584 | 0 | 870 | 56.2 | 69.0 | 84.6 | 0.34 |
| 100 | 25 382 | 0 | 863 | 113.8 | 136.2 | 141.8 | 0.34 |

"Handler" is the time spent inside the endpoint (validation, model, logging), taken from the request log.

**Comparison with Lab 9.** Offline, ONNX Runtime needed 0.028 ms per image (p50, 4 threads). One request over HTTP costs **1.94 ms**, about 70 times more:

- the endpoint itself takes 0.20 ms: converting 784 numbers from nested lists, hashing, and writing a log line cost about seven times the model call;
- the remaining 1.7 ms is the network stack, parsing the 8 KB JSON body and building the reply. I did not profile this split.

**Concurrency.** Throughput stops growing at about 870 requests/s from 10 users on; more users only wait longer. The latency then follows users ÷ throughput (100 ÷ 863 = 116 ms against the measured mean 116 ms), as expected for a closed loop. Whether the one server process or the one Locust process was the limit was not tested; both ran on a single core. Nothing failed. At every level p95 is 1.2–1.3 times p50 and p99 is 1.2–1.8 times p50; only rare outliers are large (the slowest request at 1 user took 27 ms, 14 times the median).

### Monitoring

**Request log.** Every request, also rejected ones, appends a line to `logs/requests.jsonl`: time, input hash, prediction, confidence, latency, status (and the mean value of the input, which the drift check needs; rejected requests carry the error message). Example: `{"time": "2026-03-01T12:00:00+00:00", "status": 200, "input_hash": "2c45d0d308bc4c66", "prediction": 7, "confidence": 0.978, "latency_ms": 0.34, "input_mean": -0.392}`.

**Drift check.** Once per day, the mean value of each input image is compared with 10 000 training images: two-sample KS test and PSI (bins at the deciles of the reference). **Alert if p < 0.01 or PSI > 0.2.** One number per image is a coarse summary, but it is cheap and does not need labels.

**Simulation** (`src/drift_demo.py`, through the real service, with a controllable clock): five days with 300 requests each; from day 3 every pixel is brightened by 0.2 (a brighter camera or lighting).

| Day | KS statistic | KS p | PSI | Alert |
|---|---|---|---|---|
| 1 | 0.049 | 0.46 | 0.034 | no |
| 2 | 0.026 | 0.98 | 0.015 | no |
| 3 | 0.572 | 2e-90 | 3.77 | **yes** |
| 4 | 0.577 | 4e-92 | 3.69 | **yes** |
| 5 | 0.571 | 6e-90 | 3.77 | **yes** (retraining triggered) |

![Drift simulation](results/drift_demo.png)

The alerts and the retraining decision are in `results/drift_demo_alerts.jsonl`, the request log of the simulation in `results/drift_demo_requests.jsonl`. On the shifted images accuracy falls from 0.902 to **0.773** (12.9 points). With p < 0.01 a day without drift raises a false alarm about once in 100 days (0.9% in a separate check on 1000 synthetic days without drift; a test requires less than 3% over 500).

**Retraining trigger policy.**

- Retrain when a drift alert is raised on **3 consecutive days**, or when accuracy on labelled samples falls by **more than 5 percentage points** (my reading of "5%").
- One or two alert days only produce a warning; three consecutive false alarms would be about one in a million.
- Days with fewer than 100 requests are not tested.
- The accuracy rule needs labels. In production they would come from a small audited sample; this system has no such source yet (see debt below).
- In the simulation the drift rule fires on day 5 and the accuracy rule fires at once (12.9 points).

**Hidden technical debt.**

1. **The preprocessing exists twice.** Normalisation constants and the 0–1 scaling are implemented in the training pipeline (`project/src/data_pipeline.py`) and copied into `model_info.json` and `preprocessing.py` for serving. If training changes one and the service not the other, predictions become wrong without any error (training-serving skew). The regression test only catches this if it uses the service's own preprocessing, which it does; it cannot catch a change of the training side.
2. **Monitoring depends on unmanaged data and is narrow.** The drift reference file, the one-number summary of the input, and the thresholds are separate artifacts that are not tied to a model version. Drift in the shape of images, or in the labels, would pass unseen, and the accuracy rule has no label feedback to run on. A new model needs a new reference, and nothing enforces that.

A smaller third item: two dependency lists (`requirements.txt` and `requirements-ci.txt`) must be kept in step by hand.

**Limitations.** One laptop; load generator and server share the processor; the drift is simulated by one kind of shift; CI not yet seen on GitHub; no Docker image (optional).

## 4. Conclusions

1. A model that is fast in isolation is not a fast service. The call took 0.03 ms; the request took 2 ms, dominated by everything around the model, and under load the delay is set by the queue.
2. Tests are what makes changes safe to ship. Validation, the fixed-image accuracy check and the file hash would each catch a different realistic mistake, and CI makes the check automatic. A threshold that can be overridden made it possible to show a failing run without breaking anything.
3. Monitoring needs a decision rule decided in advance. Brightening the inputs cost 13 points of accuracy; the input-only check caught it on the first day, but it could only do so because a reference, thresholds and a retraining policy existed before the problem did.
