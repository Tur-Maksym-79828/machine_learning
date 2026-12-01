"""Parameters, FLOPs (by hand and with thop) and inference latency."""
import copy
import statistics
import time

import pandas as pd
import torch
from thop import profile
from torch import nn
from torchinfo import summary

from common import MODELS, RESULTS, set_seeds


def linear_flops(n_in, n_out):
    return 2 * n_in * n_out


def conv_flops(k, c_in, c_out, h, w):
    return 2 * k * k * c_in * c_out * h * w


def encoder_layer_flops(seq=16, d=64, ff=128):
    return {
        "QKV projections": 2 * seq * d * 3 * d,
        "attention scores (Q K^T)": 2 * seq * seq * d,
        "weighted sum (A V)": 2 * seq * seq * d,
        "output projection": 2 * seq * d * d,
        "feed-forward, 2 linear": seq * (linear_flops(d, ff) + linear_flops(ff, d)),
    }


def hand_totals():
    return {
        "MLP": linear_flops(784, 256) + linear_flops(256, 128) + linear_flops(128, 10),
        "CNN": (conv_flops(3, 1, 16, 28, 28) + conv_flops(3, 16, 32, 14, 14)
                + linear_flops(32 * 7 * 7, 10)),
        "Attention": (16 * linear_flops(49, 64)
                      + 2 * sum(encoder_layer_flops().values())
                      + linear_flops(64, 10)),
    }


def thop_flops(module, example, fastpath=True):
    """thop counts multiply-accumulates; one MAC is two FLOPs.

    With PyTorch's fused fast path (the default in eval mode) an encoder layer
    does not call its submodules, so thop's hooks never fire inside it.
    """
    torch.backends.mha.set_fastpath_enabled(fastpath)
    try:
        macs, _ = profile(copy.deepcopy(module), inputs=(example,), verbose=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return int(2 * macs)


def layer_table():
    layer = nn.TransformerEncoderLayer(64, 4, 128, batch_first=True)
    cases = [
        ("Linear(784, 256)", linear_flops(784, 256),
         nn.Linear(784, 256), torch.randn(1, 784)),
        ("Conv2d(1, 16, 3) on 28x28", conv_flops(3, 1, 16, 28, 28),
         nn.Conv2d(1, 16, 3, padding=1), torch.randn(1, 1, 28, 28)),
        ("Encoder layer (16 x 64)", sum(encoder_layer_flops().values()),
         layer, torch.randn(1, 16, 64)),
    ]
    rows = [{"layer": name, "hand_flops": hand, "thop_flops": thop_flops(m, x),
             "thop_flops_no_fastpath": thop_flops(m, x, fastpath=False)}
            for name, hand, m, x in cases]
    return pd.DataFrame(rows)


@torch.inference_mode()
def latency_ms(model, batch, runs):
    x = torch.randn(batch, 1, 28, 28)
    model(x)  # warm-up
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def main():
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    rows, summaries = [], []
    hand = hand_totals()

    for name, build in MODELS.items():
        model = build().eval()
        info = summary(copy.deepcopy(model), input_size=(1, 1, 28, 28), verbose=0)
        summaries.append(f"===== {name} =====\n{info}\n")
        assert info.total_params == sum(p.numel() for p in model.parameters())
        rows.append({
            "model": name,
            "parameters": info.total_params,
            "hand_flops": hand[name],
            "thop_flops": thop_flops(model, torch.randn(1, 1, 28, 28)),
            "thop_flops_no_fastpath": thop_flops(
                model, torch.randn(1, 1, 28, 28), fastpath=False),
            "latency_b1_ms": round(latency_ms(model, 1, 100), 4),
            "latency_b128_ms": round(latency_ms(model, 128, 20), 3),
        })

    (RESULTS / "torchinfo.txt").write_text("\n".join(summaries), encoding="utf-8")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "costs.csv", index=False)
    layers = layer_table()
    layers.to_csv(RESULTS / "layer_flops.csv", index=False)
    pd.Series(encoder_layer_flops(), name="hand_flops").to_csv(
        RESULTS / "encoder_layer_hand.csv", index_label="part")

    print(f"torch threads: {torch.get_num_threads()}")
    print(table.to_string(index=False))
    print(layers.to_string(index=False))


if __name__ == "__main__":
    main()
