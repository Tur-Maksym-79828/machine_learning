"""One command: ingest, validate, split, clean, evaluate, audit, hash.

    python lab04/src/pipeline.py
"""
import hashlib
import logging
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import print_versions
from loader import ROOT, RESULTS, SEED, load_raw, set_seeds
from preprocess import LOWER_Q, UPPER_Q, build_cleaner, build_preprocessor
from schema import (EXPECTED_COLUMNS, EXPECTED_ROWS, FEATURES, NUMERIC,
                    POSITIVE, RAW_TARGET, TARGET)
from validate import (duplicate_conflicts, row_flags, shared_feature_rows,
                      validate)

TEST_SIZE = 0.3
PROCESSED = ROOT / "data" / "processed"
log = logging.getLogger("lab04")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest():
    raw = load_raw()
    log.info("ingestion: rows=%d columns=%d", *raw.shape)
    assert raw.shape == (EXPECTED_ROWS, EXPECTED_COLUMNS), raw.shape
    # The raw frame is left as loaded; only this copy gets the name "income".
    return raw.rename(columns={RAW_TARGET: TARGET})


def evaluate(X_train, y_train, X_test, y_test):
    """Logistic regression with and without the derived features."""
    rows = []
    for derive in (False, True):
        model = Pipeline([
            ("prep", build_preprocessor(derive)),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        predicted = model.fit(X_train, y_train).predict(X_test)
        rows.append({
            "derived_features": "with" if derive else "without",
            "n_inputs": model.named_steps["prep"].transform(X_test.head(1)).shape[1],
            "accuracy": round(accuracy_score(y_test, predicted), 4),
            "f1_positive_class": round(f1_score(y_test, predicted), 4)})
    return pd.DataFrame(rows)


def write_processed(cleaner, X_train, y_train, X_test, y_test):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
        table = cleaner.transform(X).assign(
            **{TARGET: np.where(y == 1, POSITIVE, "<=50K")})
        paths[name] = PROCESSED / f"{name}.csv"
        table.to_csv(paths[name], index=False, lineterminator="\n")
    combined = hashlib.sha256(paths["train"].read_bytes()
                              + paths["test"].read_bytes()).hexdigest()
    return {"train_sha256": sha256_file(paths["train"]),
            "test_sha256": sha256_file(paths["test"]),
            "combined_sha256": combined}


def audit(df, X_train_raw, X_test):
    flags = row_flags(df)
    sample = df.sample(50, random_state=SEED)
    sample_flags = flags.loc[sample.index]
    sample.assign(any_impossible=sample_flags.any(axis=1)).to_csv(
        RESULTS / "audit_sample_50.csv")
    duplicated, conflicts = duplicate_conflicts(df)
    conflicts.to_csv(RESULTS / "duplicate_conflicts.csv", index=False)
    result = {
        "sample_rows": len(sample),
        "sample_impossible_rows": int(sample_flags.any(axis=1).sum()),
        "all_rows_impossible": int(flags.any(axis=1).sum()),
        "duplicate_feature_groups": len(duplicated),
        "conflicting_groups": len(conflicts),
        "rows_in_conflicting_groups": int(conflicts["rows"].sum()),
        "test_rows_with_features_in_train": shared_feature_rows(X_train_raw, X_test),
    }
    log.info("audit: %s", result)
    return result


def dataset_stats(df):
    positive = df[TARGET] == POSITIVE
    stats = {"rows": len(df), "positive_share": positive.mean(),
             "male_share": (df["sex"] == "Male").mean(),
             "white_share": (df["race"] == "White").mean(),
             "us_native_share": (df["native-country"] == "United-States").mean(),
             "positive_share_male": positive[df["sex"] == "Male"].mean(),
             "positive_share_female": positive[df["sex"] == "Female"].mean()}
    for race, group in df.groupby("race", observed=True):
        stats[f"positive_share_{race}"] = (group[TARGET] == POSITIVE).mean()
        stats[f"count_{race}"] = len(group)
    for column in ("workclass", "occupation", "native-country"):
        stats[f"missing_share_{column}"] = df[column].isna().mean()
    stats["rows_with_any_missing"] = int(df[FEATURES].isna().any(axis=1).sum())
    stats["capital_gain_99999_rows"] = int((df["capital-gain"] == 99999).sum())
    return pd.Series(stats)


def run():
    RESULTS.mkdir(exist_ok=True)
    set_seeds()
    print_versions.main()

    df = ingest()
    report = validate(df)
    report.to_csv(RESULTS / "validation_report.csv", index=False)
    violations = report[(report["violations"] > 0) & (report["check"] != "missing")]
    log.info("validation: %d checks, %d with violations (missing values reported "
             "separately)", len(report), len(violations))
    log.info("\n%s", report[report["violations"] > 0].to_string(index=False))

    # Split first. Everything below that learns something sees only train.
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET],
                                   random_state=SEED)
    log.info("split: train=%d test=%d", len(train), len(test))
    duplicates = int(train.duplicated().sum())
    train = train[~train.duplicated()]  # train only; test stays untouched
    log.info("duplicates dropped from train: %d (train=%d, test=%d kept as is)",
             duplicates, len(train), len(test))

    X_train, X_test = train[FEATURES], test[FEATURES]
    y_train = (train[TARGET] == POSITIVE).astype(int)
    y_test = (test[TARGET] == POSITIVE).astype(int)

    comparison = evaluate(X_train, y_train, X_test, y_test)
    comparison.to_csv(RESULTS / "feature_comparison.csv", index=False)
    log.info("\n%s", comparison.to_string(index=False))

    preprocessor = build_preprocessor(derive=True).fit(X_train)
    joblib.dump(preprocessor, RESULTS / "preprocessor.joblib")
    cleaner = preprocessor.named_steps["clean"]
    hashes = write_processed(cleaner, X_train, y_train, X_test, y_test)
    log.info("sha256: %s", hashes)

    findings = audit(df, X_train, X_test)
    dataset_stats(df).to_csv(RESULTS / "dataset_stats.csv", header=["value"])

    bounds = cleaner.named_steps["clip"].bounds_
    config = {
        "seed": SEED, "source": "fetch_openml(name='adult', version=2)",
        "rows": EXPECTED_ROWS, "columns": EXPECTED_COLUMNS,
        "split": {"test_size": TEST_SIZE, "stratified": True,
                  "train_rows_before_dedup": len(train) + duplicates,
                  "train_duplicates_dropped": duplicates,
                  "train_rows": len(train), "test_rows": len(test)},
        "imputation": {"numeric": "median", "categorical": "most_frequent"},
        "clipping": {"lower_quantile": LOWER_Q, "upper_quantile": UPPER_Q,
                     "bounds": {c: [int(b[0]), int(b[1])] for c, b in bounds.items()}},
        "derived_features": ["capital_net", "hours_per_age"],
        "model": "LogisticRegression(max_iter=1000, random_state=42)",
        "processed_sha256": hashes,
        "audit": findings,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (RESULTS / "pipeline_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {"comparison": comparison, "hashes": hashes, "bounds": bounds,
            "train": train, "test": test, "findings": findings}


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.FileHandler(RESULTS / "pipeline.log", mode="w",
                                      encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])
    run()
