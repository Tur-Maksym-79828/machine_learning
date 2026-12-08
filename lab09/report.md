# Lab 9: Benchmarking and acceleration concepts

## 1. Goal

Benchmark inference of the Fashion-MNIST CNN under a written protocol, study its scaling, place simple workloads on a roofline, estimate energy and carbon, and compare PyTorch with ONNX Runtime.

## 2. Method

The protocol is in [protocol.md](protocol.md) and was written before the measurements. In short: project baseline CNN (20 490 parameters), 10 warm-up and 100 timed calls, seed 42, each run in a new process, 4 threads pinned to the performance cores unless stated.

Conditions of the reported run: laptop plugged in, processor load 13.2% before the start (limit 15%; a first attempt was refused at 15.6%). The load was checked only at the start.

The ONNX model gives the same outputs as PyTorch (largest difference 7.6e-6 over 10 000 images, same predicted class everywhere).

## 3. Results

### Single-image latency

10 runs per runtime. Each value is the median over the runs, with the smallest and largest run in brackets.

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|
| PyTorch | 0.138 (0.136–0.155) | 0.59 (0.26–2.44) | 1.64 (1.33–6.22) |
| ONNX Runtime | 0.028 (0.026–0.042) | 0.035 (0.028–0.059) | 0.055 (0.030–1.47) |

![Latency histograms](results/latency_histogram.png)

- The median is stable between runs; the tail is not. With 100 calls, p99 rests on the two slowest ones.
- PyTorch has a second group of calls around 1.2–1.9 ms, about ten times its median. The cause was not investigated; waking up worker threads or being moved by the scheduler are possibilities. The last bar of the histogram also collects everything slower.
- A mean would hide this: the typical call and the slow call differ by an order of magnitude.

### Cold start

Medians over the 10 runs:

| Runtime | Import library | Load model | First call | Second call | Steady p50 |
|---|---|---|---|---|---|
| PyTorch | 2.3 s | 160 ms | 60 ms | 0.23 ms | 0.138 ms |
| ONNX Runtime | 76 ms | 28 ms | 0.17 ms | 0.045 ms | 0.028 ms |

The first PyTorch call is about 400 times slower than a steady one (13–76 ms across runs). By the second call most of the cost is gone. This is why the warm-up is excluded, and why it still matters for a service that starts often.

### Throughput against batch size

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| PyTorch (images/s) | 7 100 | 9 500 | 14 000 | 16 000 | **20 300** | 14 400 | 14 900 | 15 200 |
| ONNX Runtime (images/s) | 35 000 | 54 000 | 74 000 | 97 000 | 115 000 | 128 000 | 135 000 | **177 000** |

![Throughput](results/throughput.png)

PyTorch **stops improving at batch 16** and then falls to about 15 000 images per second; probably the intermediate data no longer fits in the fast caches, but cache use was not measured. ONNX Runtime was still improving at 128, so its limit was not found.

### Threads

| Threads | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| Speed-up, batch 1 | 1.00 | 1.08 | 1.13 | 0.52 | 0.51 |
| Speed-up, batch 128 | 1.00 | 1.90 | 3.14 | 3.27 | 3.81 |

![Speed-up against threads](results/threads.png)

- **One image:** threads hardly help, and 8 or 12 make it twice as slow. The work per layer is too small to be worth splitting, and with more than 4 threads the efficient cores join and everyone waits for the slowest.
- **128 images:** close to linear up to the 4 performance cores (3.1 times), then almost flat. The efficient cores and the second hardware threads add little.

(PyTorch only.)

### Roofline

Published values for the i5-12450HX: **307.2 GFLOPS** ([Intel APP metrics](https://www.intel.com/content/www/us/en/content-details/841556/content-details.html)) and **76.8 GB/s** memory bandwidth ([Intel specification](https://www.intel.com/content/www/us/en/products/sku/228794/intel-core-i512450hx-processor-12m-cache-up-to-4-40-ghz/specifications.html)). The GFLOPS figure is an export-control metric for 64-bit arithmetic. This experiment uses 32-bit numbers, for which the same cores do twice as many operations, so the roof below uses 614.4 GFLOP/s. That doubling is my derivation, not a published figure. 8 threads, one per core.

| Workload | Working set | Achieved GFLOP/s | Achieved GB/s | FLOP per byte | Classification |
|---|---|---|---|---|---|
| matmul 128 | 0.2 MB | 59 | 2.8 | 21 | compute-bound (10% of peak) |
| matmul 256 | 0.8 MB | 134 | 3.1 | 43 | compute-bound (22%) |
| matmul 512 | 3.1 MB | 484 | 5.7 | 85 | compute-bound (79%) |
| matmul 1024 | 12.6 MB | 424 | 2.5 | 171 | compute-bound (69%) |
| matmul 2048 | 50.3 MB | 247 | 0.7 | 341 | compute-bound (40%) |
| add 10 000 | 0.1 MB | 5.1 | 61 | 0.083 | cache bandwidth and call overhead |
| add 100 000 | 1.2 MB | 15.5 | 185 | 0.083 | memory-bound (in cache) |
| add 1 000 000 | 12 MB | 7.1 | 85 | 0.083 | memory-bound (cache) |
| add 10 000 000 | 120 MB | 3.0 | 35 | 0.083 | **memory-bound (main memory)** |
| add 50 000 000 | 600 MB | 3.1 | 37 | 0.083 | **memory-bound (main memory)** |

![Roofline](results/roofline.png)

- The ridge point is 614.4 / 76.8 = 8 FLOP per byte. **Matrix multiplication** lies far to the right: it does many operations for every byte, so the arithmetic units set the limit. Not reaching the peak at small sizes is overhead of starting 8 threads, not memory. The drop at 2048 is probably because the matrices no longer fit in the 12 MB last-level cache.
- **Element-wise add** does one operation per 12 bytes. For large arrays it settles at about 36 GB/s, roughly half the published bandwidth, and only 0.5% of peak FLOP/s. The processor mostly waits for memory. (Writing the result may also first read it into cache, so the real traffic is likely higher than 3·4·N.)
- Bandwidth above 76.8 GB/s at 100 000 and 1 000 000 elements is possible because the data stays in cache.
- The CNN itself does about 2.06 million FLOP per image: 15 GFLOP/s in PyTorch and 74 in ONNX Runtime, both far below the roof. Here the software, not the hardware, sets the limit.

### Energy and carbon

CodeCarbon 2.4.2, grid of Poland.

| Run | Duration | CPU (Wh) | GPU (Wh) | RAM (Wh) | Total (Wh) | CO₂ (g) |
|---|---|---|---|---|---|---|
| Training, 5 epochs | 42 s | 0.49 | 0.38 | 0.07 | 0.94 | 0.60 |
| Inference, 100 000 single images | 43 s | 0.51 | 0.45 | 0.07 | 1.02 | 0.65 |

That is about 10 µWh (37 mJ, 6.5 µg CO₂) per image. At this rate, **about 92 000 inferences use as much energy as one training run**, so for a deployed model inference soon dominates.

**Why these are estimates and not measurements:**

- CodeCarbon could not read the processor's power on this system and does not know this model. It assumed a **constant 42.5 W**, whatever the load. CPU energy is therefore just time multiplied by a constant.
- RAM power is a formula based on the installed amount (5.9 W).
- GPU power is read from the NVIDIA driver, but **the GPU did none of this work**. About 40% of each total is unrelated to the model.
- Screen, storage and power-supply losses are not included.
- CO₂ uses an average intensity for the country (about 630 g/kWh here), not the real mix at that time. Manufacturing of the hardware is ignored.

### PyTorch against ONNX Runtime

| | PyTorch | ONNX Runtime |
|---|---|---|
| p50, median of 10 runs | 0.138 ms | 0.028 ms |
| Range of the 10 runs | 0.136–0.155 | 0.026–0.042 |

**The difference exceeds the run-to-run variation.** ONNX Runtime is about 5 times faster at the median; the two ranges do not overlap, and the Mann-Whitney U test on the run medians gives p = 0.0002. This holds for this model, on this machine, with 4 pinned threads, and does not show that ONNX Runtime is 5 times faster in general. In Lab 8, with other models, the gain was 3 to 4 times.

**Limitations.** One laptop; conditions checked only at the start; batch and thread sweeps use 3 runs; the matmul and add timings are one run of 100 repetitions; causes of the tail latency and of the cache effects were not measured.

## 4. Conclusions

1. A single number is not a benchmark. The median was repeatable, the 99th percentile was ten times larger and varied a lot, and the first call was hundreds of times slower.
2. More parallelism is not automatically faster. Batching and threads helped only up to a point, and for one image extra threads made the model slower.
3. It matters what limits a workload. Matrix multiplication was bounded by arithmetic and addition by memory, while for this small CNN the choice of runtime mattered more than the hardware peak.
