# Lab 8: Quantization and export

## 1. Goal

Quantize weights by hand, apply dynamic and static quantization, export to ONNX, and choose deployment variants by accuracy, latency and size.

## 2. Method

**Models.** From Lab 7: the baseline CNN (962 314 parameters), the structured-pruned model with 50% of filters removed (390 410) and the distilled student (105 866, seed 42). Test set: the 10 000 images of Fashion-MNIST.

**Manual quantization (`src/manual_quant.py`).** Symmetric, zero-point 0: scale = max|W| / q_max, q = round(W / scale), clipped to ±q_max, where q_max is 127, 7 and 1 for 8, 4 and 2 bits. *Per tensor*: one scale. *Per channel*: one scale per output channel. Errors are measured on the first linear layer (256 × 2304); accuracy is measured with the same rule applied to all weight tensors, activations left in float.

**Dynamic and static quantization.** PyTorch eager mode with the **fbgemm** backend (Intel and AMD). Dynamic: int8 weights in the linear layers only. Static: convolutions and linear layers fused with ReLU, default fbgemm settings (per-channel weights), ranges calibrated on **500 random training images** (seed 42).

**ONNX.** `torch.onnx.export`, opset 17, variable batch size. The outputs are compared with PyTorch on all test images and run with ONNX Runtime on the CPU. The three float models were exported; the quantized PyTorch models were not.

**Latency.** Each variant is measured in its own process, on 4 threads pinned to the four performance cores, in 5 rounds (20 calls at batch 1, 4 at batch 128, after a warm-up). The table gives the median of the rounds. Without these precautions the times were unusable: the same model varied several-fold, and a game running in the background raised the processor load to 88%. The final numbers were taken with the machine idle, twice (below, the second run).

**Hardware.** Intel Core i5-12450HX, CPU only, PyTorch 2.3.1, ONNX Runtime 1.18.0.

## 3. Results

### Manual quantization

Example (per-tensor int8, scale 0.002465): the weights 0.02101, 0.05266, −0.03260 become 9, 21, −13 and return as 0.02218, 0.05176, −0.03204.

| Bits | Scaling | Distinct values | Weights that become 0 | MSE | Signal / noise (dB) | Accuracy, all layers |
|---|---|---|---|---|---|---|
| 8 | per tensor | 213 | 4% | 5.0e-7 | 33.4 | 0.9188 |
| 8 | per channel | 255 | 2% | 1.5e-7 | 38.6 | 0.9192 |
| 4 | per tensor | 15 | 65% | 1.6e-4 | 8.3 | 0.9169 |
| 4 | per channel | 15 | 29% | 5.1e-5 | 13.4 | 0.9161 |
| 2 | per tensor | 3 | 99.8% | 1.1e-3 | 0.1 | 0.1230 |
| 2 | per channel | 3 | 89% | 9.3e-4 | 0.8 | 0.2463 |

![Reconstruction error](results/quantization_error.png)

- From 8 to 4 bits the MSE grows about 320 times, close to (127/7)² = 329: the step size is 18 times larger and the error grows with its square.
- **Per-channel scaling** cuts the MSE about 3 times at 8 and 4 bits. The largest weight of a channel ranges from 0.026 to 0.313, so one common scale wastes levels on small channels.
- Accuracy hardly changes down to 4 bits, although the weights are visibly distorted. At 2 bits only −s, 0 and +s remain, almost everything is rounded to zero and the model fails.

### Variants

| Variant | Runtime | Test accuracy | Size (MB) | Latency, 1 image (ms) | Latency, 128 images (ms) |
|---|---|---|---|---|---|
| Baseline | PyTorch | 0.9191 | 3.85 | 0.63 | 60.2 |
| Pruned | PyTorch | 0.9261 | 1.56 | 0.36 | 24.8 |
| Distilled | PyTorch | 0.9055 | 0.43 | 0.19 | 9.3 |
| Dynamic quant | PyTorch | 0.9185 | 2.08 | 0.78 | 55.1 |
| Static quant | PyTorch | 0.9200 | 0.99 | 0.36 | 20.9 |
| Pruned + quant | PyTorch | 0.9265 | 0.41 | 0.30 | 8.2 |
| Distilled + quant | PyTorch | 0.9067 | 0.12 | 0.21 | 5.4 |
| Baseline | ONNX Runtime | 0.9191 | 3.85 | 0.19 | 23.8 |
| Pruned | ONNX Runtime | 0.9261 | 1.56 | 0.08 | 6.8 |
| Distilled | ONNX Runtime | 0.9055 | 0.42 | 0.05 | 1.1 |

![Accuracy against latency and size](results/accuracy_latency_size.png)

The two idle runs agreed to within about 25% for most variants (the largest gap was dynamic quantization, 1.06 and 0.78 ms). Smaller differences should not be interpreted.

- **Dynamic quantization** halves the file, because the linear layers hold most of the weights, but gives no speed-up: almost all multiply-adds of this model are in the convolutions, which it does not touch.
- **Static quantization** makes the baseline 3.9 times smaller and about 1.7 (one image) to 2.9 (batch) times faster, with no loss of accuracy. The 0.1 point "gain" is noise.
- **Combined**, pruning and quantization give the best accuracy at about one ninth of the baseline size.
- For one image, quantizing the already small student does not help: the overhead of converting to and from int8 is as large as the arithmetic saved. At batch 128 it does help.
- The student used here is the distilled one, as the assignment asks. In Lab 7 distillation did not beat training the same student normally.

### Why the calibration set must represent real data

Static quantization fixes the scale of every activation from the ranges seen during calibration. If real inputs are larger than anything seen, they are clipped; if calibration contains extreme values that never occur, levels are wasted. The same quantization with other calibration sets:

| Calibration images | Test accuracy |
|---|---|
| 500 random training images | 0.9200 |
| 500 images of one class (Trouser) | 0.9189 |
| Uniform noise in the pixel range | 0.9185 |
| Random images at 25% brightness | **0.8238** |

Dim images give ranges that are too narrow, and normal images are then clipped: almost 10 points are lost. One class and noise did little harm here, probably because both still use the full pixel range. That is luck of this dataset and not a reason to calibrate on them.

### ONNX validation

| Model | Largest output difference, 10 000 images | Limit | Same predicted class |
|---|---|---|---|
| Baseline | 1.1e-5 | 1e-4 | 100% |
| Pruned | 9.5e-6 | 1e-4 | 100% |
| Distilled | 1.1e-5 | 1e-4 | 100% |

All three pass. With the same weights, ONNX Runtime was 3 to 4 times faster than PyTorch for single images.

### Which variant to deploy

| Target | Choice | Reason and caveat |
|---|---|---|
| Cloud | Pruned, ONNX Runtime | Size hardly matters; high accuracy (0.926) and high throughput (6.8 ms per 128 images). |
| Edge (small PC or single-board computer) | Pruned, ONNX Runtime; pruned + int8 if storage is tight | Fast for single images. int8 gives a 0.41 MB file; on ARM it needs the qnnpack backend or ONNX quantization and must be measured again. |
| Mobile | Pruned + int8 | Small download and good accuracy. Measured only with the x86 backend, so latency and energy on a phone are unknown. |
| TinyML (microcontroller) | Distilled + int8 | About 106 KB of int8 weights and 1.1 M multiply-adds. Pruned + int8 (390 k weights) is likely too large for many devices. Not tested: it needs conversion to an embedded runtime, and the PyTorch file cannot run there. |

### Project milestone

In `project/`: the data pipeline (`src/data_pipeline.py`, the stages of Lab 4 applied to Fashion-MNIST), the trained baseline (`models/baseline.pt`, Lab 3 CNN, 85 KB) and `metrics.json`. Test accuracy 0.8959; the weakest class is Shirt (0.663). No duplicates were found within or between the training and test sets.

**Limitations.** One calibration seed, one trained model per variant, latency from one laptop with pinned cores, and no int8 models in ONNX Runtime.

## 4. Conclusions

1. int8 is nearly free in accuracy here, and even 4-bit weights were tolerated, but 2 bits destroyed the model. The error grows with the square of the step, so each removed bit costs much more than the previous one.
2. What gets faster depends on what is quantized and where the work is. Dynamic quantization shrank the file and sped up nothing; static quantization covered the convolutions and did both. The runtime mattered as much: ONNX Runtime on float weights beat int8 in PyTorch for single images.
3. A measurement is only as good as its conditions. Calibration on unrepresentative images cost 10 points of accuracy, and latency measured with other programs running was off several-fold.
