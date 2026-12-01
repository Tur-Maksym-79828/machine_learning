# Lab 3: Architectures and their costs

## 1. Goal

Compare an MLP, a CNN and a small attention model on Fashion-MNIST by accuracy, parameter count, FLOPs and inference latency.

## 2. Method

**Data.** Fashion-MNIST, `ToTensor()` and `Normalize((0.2860,), (0.3530,))`. The 60 000 training images are split into 55 000 for training and 5 000 for validation (seed 42); the official 10 000 images are the test set.

**Models.**

- **MLP:** 784 → 256 → ReLU → 128 → ReLU → 10.
- **CNN:** Conv 1→16 (3×3) → ReLU → pool → Conv 16→32 (3×3) → ReLU → pool → Linear 1568→10.
- **Attention:** 16 patches of 7×7 → Linear 49→64 → two Transformer encoder layers (4 heads, feed-forward 128, PyTorch defaults including dropout 0.1) → mean over patches → Linear 64→10. The assignment lists no positional encoding, so none is used.

**Note on model size.** The assignment targets 100 000–150 000 parameters, but the layers it specifies give 235 146, 20 490 and 70 794. The specified layers were kept, so the models are not of similar size.

**Training.** Adam, learning rate 1e-3, batch 128, 5 epochs.

**Cost.** Parameters from `torchinfo.summary` (equal to the sum over the PyTorch parameters). FLOPs by hand and with `thop.profile`; `thop` reports multiply-accumulates, which are doubled here. Latency: one warm-up, then the median of 100 runs (batch 1) or 20 runs (batch 128).

**Hardware.** Intel Core i5-12450HX, CPU only (the pinned PyPI build of PyTorch has no CUDA on Windows), 8 PyTorch threads.

## 3. Results

| Model | Parameters | Weights (MB, float32) | FLOPs per image (hand) | Latency, batch 1 (ms) | Latency, batch 128 (ms) | Val accuracy | Test accuracy |
|---|---|---|---|---|---|---|---|
| MLP | 235 146 | 0.94 | 469 504 | 0.178 | 0.786 | 0.8864 | 0.8787 |
| CNN | 20 490 | 0.08 | 2 063 488 | 0.319 | 8.507 | 0.8946 | **0.8918** |
| Attention | 70 794 | 0.28 | 2 329 856 | 1.198 | 7.367 | 0.8268 | 0.8336 |

![Accuracy against parameters and latency](results/tradeoffs.png)

Latencies changed by up to about 15% between three runs; the order of the models did not change.

### FLOPs by hand: one layer of each type

Biases, activations, softmax and normalisation are not counted.

| Layer | Formula | FLOPs |
|---|---|---|
| Linear(784, 256) | 2 × 784 × 256 | 401 408 |
| Conv2d(1→16, 3×3), output 28×28 | 2 × 3 × 3 × 1 × 16 × 28 × 28 | 225 792 |
| Encoder layer, 16 tokens, d = 64 | sum of the parts below | 1 114 112 |

| Part of the encoder layer | Formula | FLOPs |
|---|---|---|
| Q, K, V projections | 2 × 16 × 64 × 3 × 64 | 393 216 |
| Attention scores Q·Kᵀ | 2 × 16² × 64 | 32 768 |
| Weighted sum A·V | 2 × 16² × 64 | 32 768 |
| Output projection | 2 × 16 × 64 × 64 | 131 072 |
| Feed-forward, 64→128→64 | 16 × (2×64×128 + 2×128×64) | 524 288 |

Whole models:

- **MLP:** 401 408 + 65 536 + 2 560 = 469 504.
- **CNN:** 225 792 + 1 806 336 + 31 360 = 2 063 488.
- **Attention:** 100 352 (patch projection) + 2 × 1 114 112 + 1 280 (output) = 2 329 856.

### Comparison with thop

| | Hand | thop, default | thop, fast path off |
|---|---|---|---|
| Linear(784, 256) | 401 408 | 401 408 | 401 408 |
| Conv2d(1→16) | 225 792 | 225 792 | 225 792 |
| Encoder layer | 1 114 112 | 0 | 540 672 |
| MLP | 469 504 | 469 504 | 469 504 |
| CNN | 2 063 488 | 2 063 488 | 2 063 488 |
| Attention model | 2 329 856 | 101 632 | 1 182 976 |

**Explanation of the gap.** Linear and convolution layers match exactly. For the attention model there are two causes:

1. **Fast path.** In evaluation mode PyTorch runs an encoder layer as one fused operation and does not call its submodules. `thop` counts through hooks on submodules, so it sees nothing inside the layer. Only the patch projection and the output layer remain (101 632).
2. **No counter for `MultiheadAttention`.** With the fast path off, `thop` counts the two feed-forward layers (524 288) and the two normalisations (16 384), but still nothing for attention.

The remaining difference reconciles exactly: two attention blocks of 589 824 FLOPs are missing from `thop` (1 179 648), and `thop` includes 32 768 FLOPs of normalisation that the hand count leaves out; 2 329 856 − 1 179 648 + 32 768 = 1 182 976.

The `torchinfo` figures for mult-adds and parameter size of the attention model (`results/torchinfo.txt`) are also far too low, probably for the same reason. Its parameter count is correct.

### Access patterns and cost-effectiveness

| Model | Multiply-adds per parameter | How data is accessed | Latency per image at batch 128 (µs) |
|---|---|---|---|
| MLP | 1.0 | Dense matrix products; each weight is used once; sequential reads | 6.1 |
| CNN | 50 | Small sliding window; the same weights are reused at every position; local, regular reads | 66 |
| Attention | 16 | Every patch interacts with every other; the mixing weights depend on the input; several reshapes and intermediate matrices | 58 |

- **MLP:** the fastest, although it has the most parameters. It does the fewest FLOPs, and large dense matrix products are very efficient on a CPU. It also gains the most from batching (per image about 29 times faster than at batch 1).
- **CNN:** the most accurate and 11 times smaller than the MLP. Weight reuse saves memory but not computation: it does 4.4 times more FLOPs than the MLP. It gains the least from batching (about 5 times) and is the slowest at batch 128.
- **Attention:** the least accurate here, with the most FLOPs and the highest single-image latency.

**Which is most cost-effective.** It depends on the scarce resource. If memory or model size is limited, the CNN is clearly best: highest accuracy with the smallest weights. If latency or throughput on a CPU is limited, the MLP is best: 1.3 points less accurate than the CNN, but about 1.8 times faster per image at batch 1 and 11 times faster at batch 128. The attention model is not the best choice on either count.

**Limitations.** One training run per model, 5 epochs, no tuning. The models differ in size. The attention model has no positional information, so mean pooling cannot tell where a patch came from; this probably lowers its accuracy, but it was not tested. Access patterns are explained from the structure of the operations; cache behaviour was not measured.

## 4. Conclusions

1. Parameter count does not predict speed. The MLP has 11 times more parameters than the CNN and is still faster, because it does less arithmetic in a form the CPU handles well.
2. Building knowledge about images into the model pays off. The CNN reuses local filters and reached the best accuracy with the fewest weights.
3. Profiling tools need to be checked against hand calculations. `thop` reported 23 times fewer FLOPs for the attention model than the hand count, without any warning that attention was missing.
