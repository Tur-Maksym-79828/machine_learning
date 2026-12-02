"""Schema, range, missing-value, duplicate and consistency checks.

Nothing is dropped or changed here: the checks only report.
"""
import numpy as np
import pandas as pd

from schema import (ALLOWED, CATEGORY_COLUMNS, EDUCATION_NUM, FEATURES,
                    INT_COLUMNS, RANGES, TARGET)


def validate(df):
    """Return one row per check with the number of violating rows or columns."""
    rows = []

    def add(check, column, rule, violations, total):
        rows.append({"check": check, "column": column, "rule": rule,
                     "violations": int(violations), "of": int(total)})

    n = len(df)
    for column in INT_COLUMNS:
        ok = pd.api.types.is_integer_dtype(df[column])
        add("type", column, "int", 0 if ok else n, n)
    for column in CATEGORY_COLUMNS + [TARGET]:
        ok = isinstance(df[column].dtype, pd.CategoricalDtype)
        add("type", column, "category", 0 if ok else n, n)

    for column, (low, high) in RANGES.items():
        bad = ((df[column] < low) | (df[column] > high)).sum()
        add("range", column, f"{low}..{high}", bad, n)
    add("range", "fnlwgt", "> 0", (df["fnlwgt"] <= 0).sum(), n)

    for column in CATEGORY_COLUMNS + [TARGET]:
        allowed = set(ALLOWED[column]) | {"?"}
        values = df[column].astype(object)
        unexpected = values.notna() & ~values.isin(allowed)
        add("category", column, "in data dictionary or '?'", unexpected.sum(), n)

    for column in CATEGORY_COLUMNS + INT_COLUMNS + [TARGET]:
        nan = df[column].isna().sum()
        literal = (df[column].astype(object) == "?").sum()
        add("missing", column, "NaN or '?'", nan + literal, n)

    mapped = df["education"].astype(object).map(EDUCATION_NUM)
    add("consistency", "education / education-num", "dictionary pairs",
        (mapped != df["education-num"]).sum(), n)
    add("consistency", "relationship / sex", "Husband not Female",
        ((df["relationship"] == "Husband") & (df["sex"] == "Female")).sum(), n)
    add("consistency", "relationship / sex", "Wife not Male",
        ((df["relationship"] == "Wife") & (df["sex"] == "Male")).sum(), n)

    add("duplicate", "all columns", "exact duplicate rows",
        df.duplicated().sum(), n)
    return pd.DataFrame(rows)


def row_flags(df):
    """Boolean impossible-value flags per row (used for the 50-row audit)."""
    flags = pd.DataFrame(index=df.index)
    for column, (low, high) in RANGES.items():
        flags[f"{column} out of range"] = (df[column] < low) | (df[column] > high)
    for column in CATEGORY_COLUMNS:
        values = df[column].astype(object)
        flags[f"{column} not in dictionary"] = (
            values.notna() & ~values.isin(set(ALLOWED[column]) | {"?"}))
    flags["education-num mismatch"] = (
        df["education"].astype(object).map(EDUCATION_NUM) != df["education-num"])
    flags["Husband but Female"] = (df["relationship"] == "Husband") & (df["sex"] == "Female")
    flags["Wife but Male"] = (df["relationship"] == "Wife") & (df["sex"] == "Male")
    return flags


def duplicate_conflicts(df):
    """Groups of rows with identical features but different income labels."""
    groups = (df.groupby(FEATURES, observed=True, dropna=False)[TARGET]
              .agg(rows="size", labels="nunique").reset_index())
    duplicated = groups[groups["rows"] > 1]
    conflicts = duplicated[duplicated["labels"] > 1]
    return duplicated, conflicts


def shared_feature_rows(a, b):
    """Number of rows of b whose 14 feature values also occur in a."""
    def keys(frame):
        return set(pd.util.hash_pandas_object(
            frame[FEATURES].astype(str), index=False))
    in_a = keys(a)
    hashes = pd.util.hash_pandas_object(b[FEATURES].astype(str), index=False)
    return int(np.isin(hashes, list(in_a)).sum())
