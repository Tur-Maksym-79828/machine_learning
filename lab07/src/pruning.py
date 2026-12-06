"""Baseline training, magnitude pruning and structured filter pruning.

    python lab07/src/pruning.py
"""
import pandas as pd
import torch
from torch import nn

from common import (BASELINE, RESULTS, accuracy, apply_masks, build_cnn,
                    load_data, load_model, macs, nonzero_parameters, parameters,
                    save_model, set_seeds, train, weight_layers)

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACTIONS = [0.10, 0.25, 0.50]
BASE_EPOCHS, BASE_LR = 8, 1e-3
TUNE_EPOCHS, TUNE_LR = 3, 1e-4


def magnitude_masks(model, sparsity, scope):
    """Zero the `sparsity` share of weights (not biases) smallest in size."""
    sizes = [layer.weight.detach().abs().flatten() for layer in weight_layers(model)]
    groups = [torch.cat(sizes)] if scope == "global" else sizes
    masks = []
    for group in groups:
        mask = torch.ones_like(group)
        mask[group.argsort()[:round(sparsity * group.numel())]] = 0
        masks.append(mask)
    if scope == "global":
        masks = masks[0].split([s.numel() for s in sizes])
    return [m.view_as(layer.weight) for m, layer in zip(masks, weight_layers(model))]


def prune_filters(model, fraction):
    """Remove the conv filters with the smallest L2 norm in every conv layer.

    Returns a physically smaller model: the next layer loses the matching inputs.
    """
    layers = weight_layers(model)
    convs = [m for m in layers if isinstance(m, nn.Conv2d)]
    first_linear, last_linear = layers[len(convs):]
    keep = []
    for conv in convs:
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        n = conv.out_channels - round(fraction * conv.out_channels)
        keep.append(norms.topk(n).indices.sort().values)

    config = {"channels": [len(k) for k in keep], "hidden": BASELINE["hidden"]}
    small = build_cnn(**config)
    new_layers = weight_layers(small)
    with torch.no_grad():
        inputs = torch.tensor([0])
        for old, new, outputs in zip(convs, new_layers, keep):
            new.weight.copy_(old.weight[outputs][:, inputs])
            new.bias.copy_(old.bias[outputs])
            inputs = outputs
        # flattened features are ordered channel by channel
        per_channel = first_linear.in_features // convs[-1].out_channels
        columns = torch.cat([torch.arange(per_channel) + c * per_channel
                             for c in inputs.tolist()])
        new_layers[-2].weight.copy_(first_linear.weight[:, columns])
        new_layers[-2].bias.copy_(first_linear.bias)
        new_layers[-1].load_state_dict(last_linear.state_dict())
    return small, config


def row(method, target, model, data, before, name):
    dense, nonzero = macs(model)
    return {"model": name, "method": method, "target": target,
            "test_accuracy_before_finetune": before,
            "test_accuracy": accuracy(model, data["test"]),
            "val_accuracy": accuracy(model, data["val"]),
            "parameters": parameters(model),
            "nonzero_parameters": nonzero_parameters(model),
            "dense_macs": dense, "nonzero_macs": nonzero}


def main():
    data = load_data()

    set_seeds()
    baseline = build_cnn(**BASELINE)
    print(f"baseline parameters: {parameters(baseline)}")
    train(baseline, data, BASE_EPOCHS, BASE_LR, label="baseline")
    save_model(baseline, "baseline", BASELINE)
    rows = [row("baseline", 0.0, baseline, data, None, "baseline")]
    layer_rows = []

    for scope in ("global", "layerwise"):
        for sparsity in SPARSITIES:
            name = f"{scope}_{int(sparsity * 100):02d}"
            set_seeds()
            model = load_model("baseline")
            masks = magnitude_masks(model, sparsity, scope)
            apply_masks(model, masks)
            before = accuracy(model, data["test"])
            train(model, data, TUNE_EPOCHS, TUNE_LR, masks=masks, label=name)
            save_model(model, name, BASELINE)
            rows.append(row(scope, sparsity, model, data, before, name))
            for i, layer in enumerate(weight_layers(model)):
                layer_rows.append({
                    "model": name, "layer": f"{type(layer).__name__}{i + 1}",
                    "weights": layer.weight.numel(),
                    "sparsity": 1 - int(layer.weight.count_nonzero()) / layer.weight.numel()})
            pd.DataFrame(rows).to_csv(RESULTS / "pruning.csv", index=False)

    for fraction in FILTER_FRACTIONS:
        name = f"structured_{int(fraction * 100):02d}"
        set_seeds()
        model, config = prune_filters(load_model("baseline"), fraction)
        before = accuracy(model, data["test"])
        train(model, data, TUNE_EPOCHS, TUNE_LR, label=name)
        save_model(model, name, config)
        rows.append(row("structured", fraction, model, data, before, name))
        pd.DataFrame(rows).to_csv(RESULTS / "pruning.csv", index=False)

    pd.DataFrame(layer_rows).to_csv(RESULTS / "layer_sparsity.csv", index=False)
    print("DONE pruning")


if __name__ == "__main__":
    main()
