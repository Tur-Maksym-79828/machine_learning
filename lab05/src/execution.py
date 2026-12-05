"""Graph inspection, eager against compiled/traced execution, and contiguity."""
import statistics
import warnings

import pandas as pd
import torch
from torch import nn

from common import RESULTS, median_time, set_seeds

RUNS = 100
WARMUP = 20  # the JIT profiles the first calls before it optimises
ROUNDS = 7   # modes are interleaved, so slow drift hits all of them


def tiny():
    return nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())


def wider():
    return nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512),
                         nn.ReLU(), nn.Linear(512, 10))


def autograd_graph(tensor):
    """Text form of the graph that eager execution records for backward."""
    lines = []

    def walk(fn, depth):
        if fn is None:
            return
        lines.append("  " * depth + type(fn).__name__)
        for parent, _ in fn.next_functions:
            walk(parent, depth + 1)

    walk(tensor.grad_fn, 0)
    return "\n".join(lines)


def try_compile(model, x):
    """Return (compiled model, "") or (None, reason).

    A call that raises no error is not proof of compilation, so first check with
    a counting backend that torch.compile really hands a graph to a backend.
    """
    graphs = []

    def counting_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    try:
        torch.compile(model, backend=counting_backend)(x)
        if not graphs:
            return None, ("unsupported here: torch.compile raised no error, but "
                          "no graph ever reached the backend (code runs eagerly)")
        compiled = torch.compile(model)
        compiled(x)
        return compiled, ""
    except Exception as error:  # report whatever the platform says
        return None, f"{type(error).__name__}: {str(error).splitlines()[0]}"


def compare_execution():
    graphs, rows = [], []
    model = tiny().eval()
    x = torch.randn(4, 2)
    graphs.append("== eager: autograd graph ==\n" + autograd_graph(model(x)))
    traced = torch.jit.trace(model, x)
    graphs.append("== torch.jit.trace: graph ==\n" + str(traced.inlined_graph))
    compiled, reason = try_compile(tiny().eval(), x)
    graphs.append("== torch.compile ==\n" + (reason or "available"))
    (RESULTS / "graphs.txt").write_text("\n\n".join(graphs), encoding="utf-8")

    for name, build, n_in in (("tiny 2-8-1", tiny, 2),
                              ("wider 256-512-512-10", wider, 256)):
        for batch in (1, 1024):
            model = build().eval()
            x = torch.randn(batch, n_in)
            traced = torch.jit.trace(model, x)
            variants = {"eager": model, "traced": traced,
                        "traced + frozen": torch.jit.freeze(traced)}
            compiled, _ = try_compile(model, x)
            if compiled is not None:
                variants["torch.compile"] = compiled
            with torch.inference_mode():
                times = {variant: [] for variant in variants}
                for module in variants.values():
                    assert torch.allclose(module(x), model(x), atol=1e-6)
                for _ in range(ROUNDS):
                    for variant, module in variants.items():
                        times[variant].append(median_time(
                            lambda: module(x), RUNS, WARMUP) * 1e6)
            base = statistics.median(times["eager"])
            for variant, values in times.items():
                us = statistics.median(values)
                rows.append({"model": name, "batch": batch, "mode": variant,
                             "median_us": round(us, 2),
                             "min_us": round(min(values), 2),
                             "max_us": round(max(values), 2),
                             "speedup_vs_eager": round(base / us, 2)})
    return pd.DataFrame(rows), reason


def describe(name, t):
    return {"tensor": name, "shape": str(tuple(t.shape)), "dtype": str(t.dtype),
            "stride": str(t.stride()), "contiguous": t.is_contiguous()}


def contiguity():
    base = torch.randn(2000, 2000)
    wide = torch.randn(2000, 4000)
    pairs = {  # same values and shape, different memory layout
        "transpose": (base.t(), base.t().contiguous()),
        "every 2nd column": (wide[:, ::2], wide[:, ::2].contiguous()),
    }
    other = torch.randn(2000, 2000)
    operations = {
        "sum": lambda t: t.sum(),
        "add 1": lambda t: t + 1.0,
        "relu": torch.relu,
        "sum over rows (dim=1)": lambda t: t.sum(dim=1),
        "matmul": lambda t: t @ other,
        "flatten with reshape": lambda t: t.reshape(-1),
    }
    layouts, rows = [describe("base", base)], []
    for view_name, (view, packed) in pairs.items():
        assert torch.equal(view, packed)
        layouts += [describe(view_name, view),
                    describe(view_name + " .contiguous()", packed)]
        for op_name, op in operations.items():
            packed_times, view_times = [], []
            for _ in range(ROUNDS):
                packed_times.append(median_time(lambda: op(packed), 20, 3) * 1000)
                view_times.append(median_time(lambda: op(view), 20, 3) * 1000)
            contiguous_ms = statistics.median(packed_times)
            view_ms = statistics.median(view_times)
            ratios = [v / c for v, c in zip(view_times, packed_times)]
            rows.append({"view": view_name, "operation": op_name,
                         "contiguous_ms": round(contiguous_ms, 4),
                         "non_contiguous_ms": round(view_ms, 4),
                         "slowdown": round(statistics.median(ratios), 2),
                         "slowdown_min": round(min(ratios), 2),
                         "slowdown_max": round(max(ratios), 2)})
        copy_ms = median_time(lambda: view.contiguous(), 20, 3) * 1000
        rows.append({"view": view_name, "operation": "cost of .contiguous()",
                     "non_contiguous_ms": round(copy_ms, 4)})
    try:
        base.t().view(-1)
        view_error = ""
    except RuntimeError as error:
        view_error = str(error).splitlines()[0]
    return pd.DataFrame(layouts), pd.DataFrame(rows), view_error


def main():
    warnings.filterwarnings("ignore")
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    timings, reason = compare_execution()
    timings.to_csv(RESULTS / "execution_modes.csv", index=False)
    layouts, rows, view_error = contiguity()
    layouts.to_csv(RESULTS / "tensor_layouts.csv", index=False)
    rows.to_csv(RESULTS / "contiguity.csv", index=False)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    print("torch.compile:", reason or "available")
    print(timings.to_string(index=False))
    print(layouts.to_string(index=False))
    print(rows.to_string(index=False))
    print("view() on a transposed tensor:", view_error)


if __name__ == "__main__":
    main()
