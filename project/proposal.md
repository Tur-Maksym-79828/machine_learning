# Individual project proposal

**Student:** Maksym Tur  **ID:** 79828  **Status:** submitted for approval

## Problem

Classify a 28×28 grayscale image of a clothing item into one of 10 categories, on a CPU-only device with little storage, for example a sorting or cataloguing station without a GPU. The question of the project is how much int8 quantization reduces size and latency, and what it costs in accuracy, overall and per class.

## Dataset

Fashion-MNIST (the course default), loaded with `torchvision.datasets.FashionMNIST`: 60 000 training images, split into 55 000 for training and 5 000 for validation (seed 42), and 10 000 test images used only for the final results. 10 balanced classes. Availability: public and free to download (https://github.com/zalandoresearch/fashion-mnist), MIT licence, Zalando Research. Known limits: centred product photos on a plain background, one retailer, very low resolution, so results do not carry over to photos taken in real conditions.

## Success metrics

| Metric | Target |
|---|---|
| Test accuracy of the quantized model | at least 0.88 |
| Accuracy loss against the float32 model | at most 1 percentage point |
| Worst per-class accuracy loss | at most 3 percentage points |
| Single-image CPU latency (median of 100 runs) | at most 50 ms |
| Saved model file | at most 5 MB |

The latency and size limits are the required constraints. The CNN of Lab 3 (20 490 parameters, about 80 KB of float32 weights, well under 1 ms per image on a laptop) already meets them before optimization, so meeting them alone shows little. Two stricter goals measure the optimization itself: a saved file at least 2.5 times smaller than the float32 file, and lower median latency than float32 in the same runtime.

## Deployment constraints

- CPU only, single images (batch size 1).
- Latency at most 50 ms and model size at most 5 MB.
- The model runs from an exported file (ONNX with ONNX Runtime) without the training code.

## Baseline

The Lab 3 CNN: two convolution layers (16 and 32 channels) with ReLU and max pooling, and one linear layer. Test accuracy after 5 epochs in Lab 3: 0.8918. It is retrained with a YAML-configured pipeline, and runs are tracked in MLflow.

## Planned optimization: quantization

1. Export the float32 model and record accuracy, file size and latency.
2. Apply post-training static int8 quantization, calibrated on a sample of training images (never on test images).
3. Compare with dynamic quantization, which mainly affects the linear layer.
4. If static quantization loses more than 1 point, try quantization-aware training.
5. Report accuracy (overall and per class), file size, latency and peak memory for every variant.

## Risks

- The model is small, so file overhead may keep the size reduction well below the theoretical factor of 4.
- On small models the int8 version may not be faster; this would be reported as a result.
- Latency measured on a laptop does not predict latency on the target device.

## Plan

| Step | Output |
|---|---|
| Baseline in the pipeline | float32 model, metrics, MLflow run |
| Export and measurement harness | ONNX file, latency and size scripts |
| Quantization variants | comparison table |
| Error analysis and documentation | per-class results, data card, model card, report |
