"""Symmetric quantization by hand: 8, 4 and 2 bits, per tensor and per channel.

    python lab08/src/manual_quant.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from quant_common import (RESULTS, accuracy, load_data, load_model, set_seeds,
                          weight_layers)


def quantize(W, bits, per_channel):
    """Return (integers, scale). Zero-point is 0; qmax is 127, 7 or 1.

    Per channel means one scale for each output channel (first dimension).
    """
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        largest = W.abs().flatten(1).max(dim=1).values
        scale = (largest / qmax).view(-1, *[1] * (W.dim() - 1))
    else:
        scale = W.abs().max() / qmax
    scale = scale.clamp_min(1e-12)
    q = torch.round(W / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def reconstruct(q, scale):
    return q.float() * scale


def main():
    set_seeds()
    data = load_data()
    model = load_model("baseline")
    layers = weight_layers(model)
    W = layers[-2].weight.detach()          # the first linear layer, 256 x 2304

    rows = []
    for bits in (8, 4, 2):
        for per_channel in (False, True):
            q, scale = quantize(W, bits, per_channel)
            error = W - reconstruct(q, scale)
            # the same rule applied to every weight tensor of the model
            copy = load_model("baseline")
            with torch.no_grad():
                for layer in weight_layers(copy):
                    layer.weight.copy_(reconstruct(
                        *quantize(layer.weight, bits, per_channel)))
            rows.append({
                "bits": bits,
                "scaling": "per channel" if per_channel else "per tensor",
                "levels_used": len(q.unique()),
                "zero_share": (q == 0).float().mean().item(),
                "mse": error.pow(2).mean().item(),
                "sqnr_db": (10 * torch.log10(
                    W.pow(2).mean() / error.pow(2).mean())).item(),
                "max_abs_error": error.abs().max().item(),
                "accuracy_all_layers": accuracy(copy, data["test"])})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "manual_quantization.csv", index=False)
    print(table.to_string(index=False))

    q, scale = quantize(W, 8, False)
    channel = W.abs().max(dim=1).values
    (RESULTS / "manual_example.txt").write_text(
        f"tensor shape {tuple(W.shape)}, max|W| {W.abs().max():.6f}\n"
        f"per-tensor int8 scale {scale.item():.8f}\n"
        f"first 6 weights {[round(v, 5) for v in W[0, :6].tolist()]}\n"
        f"int8           {q[0, :6].tolist()}\n"
        f"reconstructed  {[round(v, 5) for v in reconstruct(q, scale)[0, :6].tolist()]}\n"
        f"per-channel max|W| ranges from {channel.min():.4f} to {channel.max():.4f}\n",
        encoding="utf-8")

    fig, axis = plt.subplots(figsize=(7, 3.8))
    for bits in (8, 4, 2):
        q, scale = quantize(W, bits, False)
        axis.hist((W - reconstruct(q, scale)).flatten().numpy(), bins=101,
                  histtype="step", label=f"{bits}-bit", density=True)
    axis.set(xlabel="Reconstruction error (per tensor)", ylabel="Density",
             yscale="log")
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "quantization_error.png", dpi=150)


if __name__ == "__main__":
    main()
