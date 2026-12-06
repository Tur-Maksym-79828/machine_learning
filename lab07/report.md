# Lab 7: Compression by pruning and distillation

## 1. Goal

Compress a deliberately large CNN by magnitude pruning, structured pruning and knowledge distillation, and compare the results by accuracy, size, latency, compute and energy.

## 2. Method

**Data.** Fashion-MNIST, split 55 000 / 5 000 / 10 000 as in Lab 3, normalised, no augmentation.

**Baseline (also the teacher).** Three blocks of 3×3 convolution (64, 128, 256 filters), ReLU and 2×2 pooling, then linear layers 2304 → 256 → 10: 962 314 parameters. Adam, learning rate 1e-3, batch 128, 8 epochs.

**Unstructured pruning.** The smallest weights by absolute value are set to zero (biases are kept), at 0, 25, 50, 75, 90 and 95%. *Global*: one threshold over all layers. *Layer-wise*: the same share in every layer. Then 3 epochs of fine-tuning at learning rate 1e-4, with the mask applied after every step.

**Structured pruning.** In every convolution layer, 10, 25 or 50% of the filters with the smallest L2 norm are removed, which gives a physically smaller network. The next layer loses the matching inputs. Same fine-tuning.

**Distillation.** Student: convolutions with 16 and 32 filters, then 1568 → 64 → 10 (105 866 parameters). 10 epochs, learning rate 1e-3, with and without the teacher, seeds 42, 43, 44. Loss: α·CE + (1 − α)·T²·KL with T = 4, α = 0.5. The KL term is the standard one, KL(teacher ‖ student); the assignment writes the arguments in the order student, teacher, which I read as the PyTorch argument order.

**Measurements.** Latency is the median over 5 interleaved rounds (20 calls per round at batch 1, 4 at batch 128), after a warm-up. Sizes are of the saved weights: dense, dense compressed with gzip, COO, and CSR with 32-bit indices. Energy is a CodeCarbon estimate over 20 s of single-image inference.

**Hardware.** Intel Core i5-12450HX, CPU only, PyTorch 2.3.1, 8 threads.

## 3. Results

### Baseline

| Test accuracy | Parameters | Dense size | Latency, batch 1 | Latency, batch 128 | Multiply-adds per image |
|---|---|---|---|---|---|
| 0.9191 | 962 314 | 3.85 MB | 1.15 ms | 39.6 ms | 29.9 M |

### Pruning

![Accuracy against sparsity](results/accuracy_vs_sparsity.png)

Test accuracy, before → after fine-tuning:

| Sparsity | Global | Layer-wise |
|---|---|---|
| 0% | 0.9191 → 0.9306 | 0.9191 → 0.9306 |
| 25% | 0.9183 → 0.9302 | 0.9170 → 0.9312 |
| 50% | 0.9194 → 0.9301 | 0.8743 → 0.9273 |
| 75% | 0.9139 → 0.9292 | 0.6643 → 0.9174 |
| 90% | 0.7897 → 0.9207 | 0.1977 → 0.8604 |
| 95% | 0.4456 → 0.9039 | 0.1534 → 0.7832 |

| Filters removed | Parameters | Multiply-adds | Test accuracy, before → after |
|---|---|---|---|
| 10% | 831 751 | 24.4 M | 0.9163 → 0.9299 |
| 25% | 653 322 | 17.0 M | 0.9115 → 0.9292 |
| 50% | 390 410 | 7.7 M | 0.8584 → 0.9261 |

- **Fine-tuning alone adds 1.1 points** (the 0% row), so the baseline was not fully trained at the higher learning rate. Pruned models should be compared with 0.9306, not with 0.9191.
- **Global pruning is far better than layer-wise at high sparsity.** At 90% it loses 1.0 point, layer-wise 7.0. The global threshold takes most weights from the large linear layer and spares the small first convolution: at 90% overall, 95% of that linear layer but only 18% of the first convolution are zero (`results/layer_sparsity.csv`). Layer-wise pruning removes 90% from a layer of only 576 weights.
- **Structured pruning** keeps accuracy well up to 50% of filters (loss 0.45 points). At a similar share of parameters removed it is slightly below global pruning.

### Latency

| Model | Zero or removed parameters | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|---|
| Baseline | 0% | 1.15 | 39.6 |
| Global 90% | 90% zero | 1.20 | 39.4 |
| Layer-wise 90% | 90% zero | 1.11 | 38.8 |
| Structured 10% | 14% removed | 1.05 | 35.8 |
| Structured 25% | 32% removed | 0.94 | 26.5 |
| Structured 50% | 59% removed | 0.77 | 15.4 |
| Student | 89% fewer | 0.39–0.41 | 5.1 |

**Unstructured sparsity gave no speed-up at all**, even with 95% zeros. The reasons:

- Dense convolution and matrix kernels run the same fixed sequence of multiply-adds for any values. A multiplication by zero costs the same as any other, and the kernels do not test for zeros.
- Their speed comes from vector instructions on contiguous blocks. Zeros scattered at random cannot be skipped without breaking those blocks.
- A sparse format must read indices and jump around in memory, which costs more per remaining weight.

This was checked on the large linear layer alone (layer-wise masks, dense against CSR kernel):

| Layer sparsity | Batch 1, dense / CSR (ms) | Batch 128, dense / CSR (ms) |
|---|---|---|
| 0% | 0.07 / 0.35 | 1.19 / 2.65 |
| 50% | 0.08 / 0.22 | 1.51 / 0.94 |
| 75% | 0.08 / 0.16 | 0.77 / 0.56 |
| 90% | 0.08 / 0.13 | 1.51 / 0.31 |
| 95% | 0.08 / 0.12 | 0.75 / 0.21 |

For a single image the sparse kernel was slower at every level. At batch 128 it was clearly faster at 90–95%. The dense batch-128 times jump between about 0.75 and 1.5 ms although the dense work is identical, so the smaller gains at 50–75% are not reliable. The convolutions were not converted.

**Structured pruning does speed up**, because the tensors really become smaller and the same dense kernels have less to do: 1.5 times at batch 1 and 2.6 times at batch 128 at 50%. The single-image gain is smaller than the 3.9-fold drop in multiply-adds, probably because of fixed overhead per call.

### Size on disk

| Global sparsity | Dense | Dense + gzip | COO | CSR |
|---|---|---|---|---|
| 0% | 3.85 MB | 3.58 | 25.15 | 7.70 |
| 50% | 3.85 | 2.12 | 13.54 | 3.86 |
| 75% | 3.85 | 1.22 | 7.12 | 1.93 |
| 90% | 3.85 | 0.65 | 2.98 | 0.78 |
| 95% | 3.85 | 0.44 | 1.53 | 0.40 |

![Size against sparsity](results/size_vs_sparsity.png)

A dense file does not shrink, since zeros are stored too. Sparse formats pay for indices: COO here stores four 64-bit indices per convolution weight and is worse than dense until about 90%. CSR breaks even at 50%. Simply compressing the dense file is as good or better up to 90%.

### Distillation

| Seed | Plain student, test | Distilled student, test | Agreement with teacher, plain / distilled |
|---|---|---|---|
| 42 | 0.9132 | 0.9055 | 0.930 / 0.937 |
| 43 | 0.9072 | 0.9078 | 0.921 / 0.933 |
| 44 | 0.9075 | 0.9058 | 0.925 / 0.930 |
| **Mean** | **0.9093** | **0.9064** | 0.925 / 0.933 |

Both students have 105 866 parameters, 0.43 MB and about 0.4 ms per image.

**Distillation did not improve accuracy here.** The distilled student is 0.3 points lower on average, within the spread between seeds. It did copy the teacher more closely (agreement 0.933 against 0.925), so the soft targets had an effect. Likely reasons, none of them tested: the teacher is only about 1 point better than the plain student, so it has little to pass on; the task has only 10 classes; T and α were not tuned.

### Energy

CodeCarbon reported the same power, 48.4 W, for every model. On this system it is an estimate from assumed hardware power and not a measurement, so the energy figures only restate how many images were processed in 20 s.

### Summary by efficiency pillar

| Model | Data: epochs of 55 000 images | Model: parameters / dense size | Model: test accuracy | Compute: multiply-adds / latency | Energy (estimate, mJ per image) |
|---|---|---|---|---|---|
| Baseline | 8 | 962 k / 3.85 MB | 0.9191 | 29.9 M / 1.15 ms | 60 |
| Global 90% | 8 + 3 | 97 k non-zero / 3.85 MB (0.65 gzip) | 0.9207 | 29.9 M run, 6.4 M non-zero / 1.20 ms | 60 |
| Structured 50% | 8 + 3 | 390 k / 1.56 MB | 0.9261 | 7.7 M / 0.77 ms | 40 |
| Student, plain | 10 | 106 k / 0.43 MB | 0.9093 | 1.1 M / 0.39 ms | 20 |
| Student, distilled | 10 (+ 8 for the teacher) | 106 k / 0.43 MB | 0.9064 | 1.1 M / 0.41 ms | 21 |

Student accuracies are means of 3 seeds; latency and energy are of the seed 42 model.

**Choice.** If latency or size matters most, the plain small model is best: about 3 times faster and 9 times smaller than the baseline for 1 point of accuracy. If accuracy matters most, structured pruning by 50% is best here: more accurate than the baseline, 1.5 times faster and 2.5 times smaller. Part of its accuracy comes from the extra fine-tuning.

**Limitations.** One seed for the baseline and for each pruned model. One-shot pruning, not iterative. Differences below about half a point should not be interpreted. Latency is from one laptop.

## 4. Conclusions

1. Zeros are not speed. 90% of the weights could be removed with little accuracy loss, but the model ran no faster and the dense file was no smaller. Only removing whole filters changed what the processor actually computes.
2. Where the weights are removed matters. One global threshold adapted to the layers by itself, while an equal share per layer damaged the small layers at high sparsity.
3. A compression method has to be compared with a plain alternative. A small model trained normally was as good as the distilled one, and fine-tuning alone improved the baseline; without these controls both effects would have been credited to compression.
