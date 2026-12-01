"""Check the measured costs against the Cloud / Edge / Mobile / TinyML budgets."""
import pandas as pd

from common import RESULTS

# (name, memory available on the device in MB, max latency ms, max model size KB)
# For tiers given as a memory range the upper bound is the pass limit;
# Cloud is "at least 1 GB", so memory is not an upper limit there.
BUDGETS = [
    ("Cloud", float("inf"), 100, 500 * 1024),
    ("Edge", 1024, 50, 50 * 1024),
    ("Mobile", 256, 20, 10 * 1024),
    ("TinyML", 256 / 1024, 10, 100),
]


def main():
    cost = pd.read_csv(RESULTS / "system_cost.csv")
    rows = []
    for _, m in cost.iterrows():
        for tier, mem_mb, latency_ms, size_kb in BUDGETS:
            memory_ok = m["inference_peak_rss_mb"] <= mem_mb
            latency_ok = m["inference_ms_median"] <= latency_ms
            size_ok = m["model_size_kb"] <= size_kb
            rows.append({
                "model": m["model"],
                "tier": tier,
                "memory_ok": memory_ok,
                "latency_ok": latency_ok,
                "size_ok": size_ok,
                "fits": memory_ok and latency_ok and size_ok,
            })
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "budget_fit.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
