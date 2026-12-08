# Benchmark protocol (written before the measurements)

Follows the benchmark components of Reddi, Chapter 12.4.

| Component | Decision |
|---|---|
| Question | How fast is single-image inference of the Fashion-MNIST CNN on this laptop, how does it scale, and is ONNX Runtime faster than PyTorch? |
| Task and data | 10-class classification; Fashion-MNIST test images, normalised with the training statistics of the project pipeline. |
| Model | Project baseline CNN (`project/models/baseline.pt`, 20 490 parameters, float32). The ONNX file is exported from the same weights. |
| System | Intel Core i5-12450HX (4 performance + 4 efficient cores), 16 GB DDR5-4800 in two modules, Windows 11, CPU only. |
| Software | Python 3.11.8, PyTorch 2.3.1, ONNX Runtime 1.18.0 (`results/versions.txt`). |
| Run rules | Warm-up 10 calls, then 100 timed calls. Seed 42. Each run is a new process. |
| Threads and cores | Default for latency, batch and runtime tests: 4 threads pinned to the performance cores (logical processors 0, 2, 4, 6). |
| Metrics | Latency p50, p95, p99 (ms); throughput (images per second) = batch size / median latency. |
| Repetition | Latency and runtime comparison: 10 runs per runtime, alternating. Batch and thread sweeps: 3 runs per setting; the median run is reported. |
| Runtime comparison | The difference of the median run p50 values is compared with the spread of the 10 runs of each runtime, and with a Mann-Whitney U test on the run p50 values. |
| Conditions | Laptop plugged in, other applications closed. The script refuses to start on battery or if processor load is above 15%, and records both. |
| What is timed | Only the model call. Loading, preprocessing and the first calls are recorded separately as cold start. |
| Thread sweep | 1, 2, 4, 8 and 12 threads on the first n of the processors 0, 2, 4, 6 (performance cores), 8, 9, 10, 11 (efficient cores), 1, 3, 5, 7 (second hardware threads). |
| Out of scope | GPU, other machines, accuracy (measured in Lab 8 and the project). |

Known threats: Windows scheduling and power management, temperature and turbo frequency, background services, and p99 resting on one or two of the 100 calls.
