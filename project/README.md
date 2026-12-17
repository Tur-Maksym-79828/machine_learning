# Individual project: int8 quantization of a Fashion-MNIST classifier

[Proposal](proposal.md)

## Baseline (Lab 8 milestone)

Run from the repository root:

    python project/src/data_pipeline.py
    python project/src/train_baseline.py

- Settings: [config.yaml](config.yaml)
- Data checks and hash: `results/validation_report.csv`, `results/pipeline_config.yaml`
- Trained model: `models/baseline.pt` (weights, normalisation values, class names)
- Results: [metrics.json](metrics.json). Latency there uses PyTorch's default threads, without core pinning.

## Deployed prototype (Lab 10)

The baseline is served as a REST service with ONNX Runtime. Run and test it as described in the Lab 10 section of the main [README](../README.md); details in [lab10/report.md](../lab10/report.md).
