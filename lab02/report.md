# Lab 2: A neural network from scratch

## 1. Goal

Build a two-hidden-layer network without a deep learning framework, check its gradients numerically, compare learning rates and hidden widths, and measure the cost of the forward and backward passes.

## 2. Method

**Data.** `load_digits`: 8×8 images (64 inputs), 10 classes. Inputs divided by 16, labels one-hot encoded, stratified 70/30 split with `random_state=42` (1257 train, 540 test).

**Network.** 64 → W → ReLU → W → ReLU → 10 → softmax, with W = 16 and W = 64.

| Parameter | Shape | W = 16 | W = 64 |
|---|---|---|---|
| W1, b1 | (64, W), (W,) | 1 040 | 4 160 |
| W2, b2 | (W, W), (W,) | 272 | 4 160 |
| W3, b3 | (W, 10), (10,) | 170 | 650 |
| Total | | 1 482 | 8 970 |

Weights are drawn from N(0, 0.01), reading 0.01 as the variance (standard deviation 0.1). Biases start at zero.

The full design and the step-by-step gradient derivation are in [design.md](design.md); the formulas are summarised below.

**Forward pass.** For a batch X of B rows:

- z1 = X·W1 + b1, h1 = max(0, z1)
- z2 = h1·W2 + b2, h2 = max(0, z2)
- z3 = h2·W3 + b3, p = softmax(z3)

**Loss.** L = −(1/B) Σ_i Σ_k y_ik · log p_ik

**Backward pass (chain rule).** For softmax with cross-entropy the derivative with respect to the logits reduces to δ3 = (p − y)/B. The error is then carried back one layer at a time, where ⊙ is the element-wise product and [z > 0] is the derivative of ReLU:

| Layer | Weight gradient | Bias gradient | Error passed back |
|---|---|---|---|
| 3 | h2ᵀ·δ3 | sum of δ3 over rows | δ2 = (δ3·W3ᵀ) ⊙ [z2 > 0] |
| 2 | h1ᵀ·δ2 | sum of δ2 over rows | δ1 = (δ2·W2ᵀ) ⊙ [z1 > 0] |
| 1 | Xᵀ·δ1 | sum of δ1 over rows | — |

**Gradient check.** 10 random weights per width, central difference with step 1e-5, on the first 32 training samples, relative error |a − n| / (|a| + |n|). Weights fed by pixels that are zero in the whole batch are excluded from the draw, because their gradient is zero by construction. Biases are not checked.

**Training.** Plain mini-batch SGD, batch size 32, reshuffled every epoch, 50 epochs. Each run is seeded with 42. The logged loss is computed on the whole training set after each epoch.

**Timing.** One warm-up, then the median of 100 runs, for batches of 32 and 1257. The matrix products of each pass are also timed on their own. CPU: Intel Core i5-12450HX, default NumPy threading.

## 3. Results

### Sanity checks

| Check | W = 16 | W = 64 | Required |
|---|---|---|---|
| Output shape (full training set) | (1257, 10) | (1257, 10) | (batch, 10) |
| Largest row-sum error | 3.3e-16 | 4.4e-16 | < 1e-6 |
| Untrained loss | 2.3021 | 2.2899 | ≈ ln 10 = 2.3026 |
| Gradient check passed | 10/10 | 10/10 | ≥ 9/10 |
| Largest relative error | 4.8e-8 | 3.0e-8 | < 1e-6 |

In each width one of the 10 sampled weights had a gradient of exactly zero in both methods, so 9 of the 10 comparisons carry information. Per-weight values are in `results/gradient_check.csv`.

### Training

![Loss curves](results/loss_curves.png)

| Width | Learning rate | Final train loss | Train accuracy | Test accuracy |
|---|---|---|---|---|
| 16 | 0.001 | 2.2931 | 0.2037 | 0.2167 |
| 16 | 0.01 | 1.3254 | 0.5895 | 0.5685 |
| 16 | 0.1 | 0.0684 | 0.9761 | 0.9481 |
| 64 | 0.001 | 2.1672 | 0.3524 | 0.3574 |
| 64 | 0.01 | 0.2965 | 0.9244 | 0.9000 |
| 64 | 0.1 | 0.0141 | 0.9992 | **0.9611** |

### Effect of the initialisation

The first attempt read 0.01 as the standard deviation. It was changed after these results:

| | std = 0.01 | std = 0.1 |
|---|---|---|
| Gradient check, W = 16 / W = 64 | 7/10, 8/10 (fail) | 10/10, 10/10 |
| Test accuracy, lr 0.001 and 0.01 | 0.1019 (no learning) | 0.22 – 0.90 |
| Test accuracy, lr 0.1, W = 16 / W = 64 | 0.6722 / 0.9444 | 0.9481 / 0.9611 |

With very small weights the gradients in the early layers were around 1e-6 or less. The numerical slope then loses precision to floating-point rounding, and SGD with a small learning rate barely moves the weights.

### Forward and backward timing

Median times in microseconds:

| Width | Batch | Forward | Backward | Backward / forward | Matrix products only (fwd / bwd) | Multiply-add ratio |
|---|---|---|---|---|---|---|
| 16 | 32 | 19.3 | 21.2 | 1.10 | 5.7 / 9.4 | 1.29 |
| 16 | 1257 | 437.1 | 369.7 | 0.85 | 161.7 / 233.6 | 1.29 |
| 64 | 32 | 32.2 | 43.2 | 1.34 | 16.4 / 27.0 | 1.54 |
| 64 | 1257 | 2552.9 | 3299.8 | 1.29 | 645.3 / 1979.0 | 1.54 |

**Which dominates.** The backward pass is usually the more expensive one. It needs five matrix products (three weight gradients and two to carry the error back) against three in the forward pass. In multiply-add operations:

- forward: B·(64W + W² + 10W)
- backward: B·(64W + 2W² + 20W)

The timed matrix products follow this: backward is 1.4 to 3 times slower than forward. For the whole pass the gap is smaller, because the forward pass also computes ReLU and the softmax exponentials, and both passes have fixed NumPy overhead. At W = 16 these costs outweigh the difference in matrix work, and the large-batch ratio is unstable: over four runs it ranged from 0.85 to 1.07, so neither pass clearly dominates there. The effect of matrix multiplication is clearest at W = 64.

## 4. Conclusions

1. The learning rate mattered more than the width. At 0.1 both networks learned the task, while at 0.001 neither got far in 50 epochs. The small network at 0.1 beat the large one at 0.01.
2. Initialisation scale is not a detail. A ten times smaller standard deviation stopped learning completely at two of the three learning rates and made a correct gradient implementation fail its numerical check.
3. The wider network gained 1.3 points of test accuracy at lr 0.1 with about six times as many parameters, and its loss curve was much smoother. Its cost grows faster because the W × W layer scales with the square of the width.
