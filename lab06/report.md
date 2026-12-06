# Lab 6: Training systems

## 1. Goal

Turn the training script of Lab 3 into a configurable and resumable pipeline with experiment tracking, find its bottleneck, and measure the effect of batch size, learning-rate schedules, optimizers and gradient accumulation.

## 2. Method

**Pipeline (`src/train.py`).** All settings come from one file, `config.yaml`; any key can be overridden with `--set`. After every epoch a checkpoint stores the model, optimizer and scheduler states, the random state, the history and the MLflow run id. The best model by validation accuracy is saved separately. MLflow records parameters, per-epoch metrics, test accuracy, throughput, peak memory and the files of the run. The store is in `data/mlflow` (not committed); the table of its 15 runs is exported to `results/mlflow_runs.csv`.

**Model and data.** The CNN of Lab 3 (20 490 parameters) on Fashion-MNIST, split 55 000 / 5 000 / 10 000 as before. Images are converted and normalised on the fly, so that loading is real work.

**Batch order.** It depends only on the seed and the epoch number, through a generator used by the shuffling sampler alone. An earlier version shared this generator with `DataLoader`, which also draws worker seeds from it on first use. A resumed run then saw a different order than an uninterrupted one. The resume test exposed this; after the fix all studies were run again.

**Bottleneck study (`src/loading_study.py`).** `num_workers` 0, 1, 2, 4, 8: one warm-up epoch (reported separately), then the median of 5 epochs. Loading alone and training alone (batches already in memory) were timed too. `torch.profiler` recorded one epoch with the fewest and with the best number of workers.

**Studies (`src/studies.py`).** All training studies use the best number of workers, 4.

- Batch size 32 to 512: Adam, learning rate 1e-3 (not rescaled), 5 epochs.
- Schedules: Adam (1e-3) and SGD (0.01, momentum 0.9), each with step (×0.5 every 3 epochs), cosine and reduce-on-plateau (factor 0.5, patience 1, validation loss), 10 epochs. The learning rates were not tuned.
- Accumulation: batch 256 against 4 micro-batches of 64, 5 epochs. Each micro-batch loss is a sum divided by the size of the whole group, which also handles the short last group.
- Resume: 6 epochs without a stop, against 3 epochs, a process exit, and 3 more.

**Throughput and memory.** Throughput is 55 000 divided by the median epoch time of the run. Peak memory is the resident memory of the process and its workers, sampled every 50 ms; memory shared between processes is counted more than once.

**Hardware.** Intel Core i5-12450HX (12 logical processors), CPU only, PyTorch 2.3.1 with 8 threads.

## 3. Results

### Bottleneck

| num_workers | First epoch (s) | Epoch, median of 5 (s) | Min–max (s) | Loading only (s) |
|---|---|---|---|---|
| 0 | 17.5 | 14.8 | 13.9–16.9 | 4.8 |
| 1 | 14.2 | 9.9 | 9.8–10.3 | 4.5 |
| 2 | 16.7 | 8.3 | 8.2–8.5 | 2.5 |
| 4 | 26.5 | **8.2** | 8.0–8.5 | 1.5 |
| 8 | 44.2 | 8.7 | 7.9–8.8 | 1.2 |

Training alone takes 8.2 s per epoch.

![Epoch time against number of workers](results/num_workers.png)

Profile of one epoch, share of time:

| Phase | 0 workers | 4 workers |
|---|---|---|
| Data loading (waiting for a batch) | 55.6% | 2.6% |
| Forward | 16.9% | 36.8% |
| Backward | 23.6% | 50.0% |
| Optimizer step | 2.7% | 7.4% |
| Other | 1.2% | 3.2% |

- **With 0 workers the bottleneck is data loading.** The training process prepares every image itself and the model waits. The largest operator is the `DataLoader` iteration.
- **With workers it is computation.** Loading overlaps with training and the epoch falls to the time of training alone, 1.8 times faster. The largest operators are the convolution backward pass, max pooling and the convolution (`results/profile_ops_workers*.txt`).
- **More workers do not help beyond 2–4.** There is nothing left to hide, and workers compete with the training threads for the processor. The differences between 2, 4 and 8 are within the spread of the runs, so "4 is best" is weak.
- **Workers cost time at the start.** On Windows each worker is a new process; with 8 workers the first epoch took 44 s. They are kept alive between epochs, but for very short runs 0 or 1 worker can be faster.

The profiler adds overhead, so its shares are more reliable than its seconds.

### Batch size

| Batch | Samples/s | Median epoch (s) | Peak memory (MB) | Final train loss | Test accuracy |
|---|---|---|---|---|---|
| 32 | 2 656 | 20.7 | 2 061 | 0.223 | **0.9049** |
| 64 | 4 007 | 13.7 | 2 065 | 0.238 | 0.8969 |
| 128 | 5 421 | 10.1 | 2 075 | 0.262 | 0.8976 |
| 256 | 6 496 | 8.5 | 2 066 | 0.281 | 0.8926 |
| 512 | 7 702 | 7.1 | 2 082 | 0.316 | 0.8814 |

![Batch size study](results/batch_size.png)

- Throughput grows with batch size (2.9 times from 32 to 512), with smaller gains at each step, because the fixed cost of an update is shared by more samples.
- Memory hardly changes (about 1%). It is dominated by the Python processes and the libraries, not by the batch.
- Accuracy after the same 5 epochs falls with larger batches. A larger batch gives fewer updates per epoch (1 719 at 32, 108 at 512) and the learning rate was not increased to compensate. This does not show that large batches are worse in general.

### Schedules and optimizers

| Optimizer | Schedule | Final train loss | Final val accuracy | Test accuracy |
|---|---|---|---|---|
| Adam | step | 0.220 | 0.9056 | 0.9036 |
| Adam | cosine | 0.214 | 0.9062 | 0.9026 |
| Adam | plateau | 0.203 | 0.9090 | **0.9038** |
| SGD | step | 0.231 | 0.9040 | 0.9015 |
| SGD | cosine | 0.226 | 0.9056 | 0.9030 |
| SGD | plateau | 0.224 | 0.9044 | 0.9031 |

![Training curves and learning rates](results/schedules.png)

- Adam is clearly ahead in the first epochs (validation accuracy 0.869 against 0.859 after one).
- After 10 epochs the six test accuracies lie within 0.23 points. With one seed each, this does not rank them.
- Step is simple and predictable; its drop at epoch 4 is visible in the Adam loss. Cosine decays smoothly and needs the number of epochs in advance. Plateau reacts to the validation loss: for Adam it halved the rate once, before epoch 8; for SGD it never did, so that run is in effect a constant learning rate.

### Gradient accumulation

| Setting | Final train loss | Test accuracy |
|---|---|---|
| Batch 256 | 0.2810 | 0.8926 |
| 4 × 64 accumulated | 0.2811 | 0.8926 |

The training losses differ by at most 0.0008 in any epoch and the test accuracy is the same. The final weights, however, differ by up to 0.45. To separate a bug from rounding, one epoch was repeated in two precisions (`src/accumulation_check.py`), largest weight difference:

| Updates | 1 | 10 | 50 | 215 |
|---|---|---|---|---|
| float32 | 1.3e-7 | 7.2e-6 | 2.5e-4 | 5.1e-3 |
| float64 | 1.2e-16 | 1.2e-16 | 1.2e-16 | 1.7e-16 |

In float64 the two methods agree to machine precision, so the method is equivalent. In float32, summing in a different order gives tiny differences, and these grow from update to update over training. Accumulation saves memory for activations, not time. Its measured epoch time here was noisy and is not used.

### Resume

| Epoch | Train loss, uninterrupted | Train loss, resumed | Val accuracy, both |
|---|---|---|---|
| 3 | 0.300738 | 0.300738 | 0.8906 |
| 4 (first after resume) | 0.274496 | 0.274496 | 0.8954 |
| 5 | 0.258470 | 0.258470 | 0.8966 |
| 6 | 0.248595 | 0.248595 | 0.8998 |

The resumed run is identical: learning rates, losses and accuracies match in every epoch, and the largest difference in the final weights is 0. The stop was a clean exit after a checkpoint; a crash in the middle of an epoch would lose that epoch.

![Uninterrupted and resumed training](results/resume.png)

### Limitations

One seed per setting. Epoch times on this laptop were not stable: identical or equally expensive settings gave medians between about 8 and 25 s in the training studies (for example Adam cosine 24 s, SGD step 9 s). The throughput figures are therefore indicative; only large differences should be trusted. The times of the bottleneck study had a much smaller spread.

## 4. Conclusions

1. Measure before optimizing. Here more than half of the epoch was spent waiting for data, and 2 to 4 loader workers removed that without changing the model; adding more gave nothing.
2. Batch size and schedule are trade-offs, not free gains. Large batches processed more samples per second but learned less in the same number of epochs, and the schedules ended too close together to name a winner.
3. Reproducibility has to be tested. The resume code looked correct and still changed the batch order; only comparing against an uninterrupted run showed it. The same care separated rounding from a bug in gradient accumulation.
