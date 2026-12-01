"""Train both baselines and record test accuracy."""
import warnings

import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning

from common import MODELS, RESULTS, SEED, load_split, set_seeds


def main():
    set_seeds()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    X_train, X_test, y_train, y_test = load_split()
    print(f"train={X_train.shape} test={X_test.shape}")

    rows = []
    for name, build in MODELS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = build().fit(X_train, y_train)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        accuracy = model.score(X_test, y_test)
        extra = f", iterations={model.n_iter_[0]}" if name == "logreg" else ""
        print(f"{name}: accuracy={accuracy:.4f}, converged={converged}{extra}")
        rows.append({"model": name, "test_accuracy": f"{accuracy:.4f}"})

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "baseline_accuracy.csv", index=False)


if __name__ == "__main__":
    main()
