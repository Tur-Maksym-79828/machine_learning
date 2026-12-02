# Lab 4: Data pipeline and quality

## 1. Goal

Build a reproducible, leakage-free pipeline for the UCI Adult dataset, check the quality of the data, test two derived features, and document the result with a hash, a configuration file and a data card.

### Problem definition

**Task.** Predict from 14 attributes of a person (age, workclass, final sampling weight, education, education-num, marital status, occupation, relationship, race, sex, capital gain, capital loss, hours per week, native country) whether their yearly income is above 50 000 USD. The data is a 1994 US Census extract (48 842 rows).

**Metrics.** F1 for the positive class (income above 50K) and accuracy. Only 23.9% of rows are positive, so always answering "<=50K" already gives about 76% accuracy; F1 shows how well the minority class is found.

**Constraints.**

- No leakage: everything learned from data (imputation values, clipping bounds, scaling, category lists) comes from the training rows only; the test rows are only transformed.
- The pipeline is reproducible: one command, fixed seed, pinned library versions, and the output is identified by a SHA256 hash.
- The data describes 1994 and carries social biases (see `data_card.md`), so the model is for the exercise and not for decisions about people.

## 2. Method

Run with `python lab04/src/pipeline.py`. The steps:

1. **Ingestion.** `fetch_openml(name='adult', version=2, as_frame=True)`; the loaded data is not changed. The row and column counts are checked (48 842 and 15) and logged in `results/pipeline.log`. OpenML calls the label column `class`; only a copy is renamed to `income`.
2. **Validation.** The schema and ranges from the assignment, plus allowed categories from the UCI data dictionary, missing values, duplicates, and two consistency checks (education against education-num, relationship against sex). Nothing is dropped or changed here.
3. **Split.** 70/30, stratified by income, seed 42, done before any cleaning.
4. **Cleaning, learned on training rows only.** Exact duplicates are removed from the training part only. Then median (numeric) and most frequent value (categorical) imputation, then clipping to the 1st and 99th percentile. The percentile bounds are real data values (nearest rank), so integer columns stay integers. Scaling and one-hot encoding follow for the model; unseen categories in the test set are ignored.
5. **Derived features.** `capital_net` and `hours_per_age`, computed from the cleaned (clipped) columns.
6. **Baseline.** Logistic Regression (`max_iter=1000`, seed 42) with and without the derived features.
7. **Label quality.** 50 random rows and a duplicate-conflict audit.
8. **Hash and configuration.** SHA256 of the processed training and test files, stored in `results/pipeline_config.yaml`.

**Tests.** `python -m pytest lab04/src` runs 5 checks: the clipping bounds equal the training quantiles; transforming the test set does not change the fitted values; the test set keeps its duplicates; an unseen category in the test set does not fail; the processed-data hash is identical in two runs. All pass.

**Note on missing values.** The assignment says `?` marks missing values. In the OpenML copy the missing values are already stored as missing (NaN) and no literal `?` occurs. The pipeline treats both the same way.

## 3. Results

### Validation report

48 checks were run (`results/validation_report.csv`). There are no violations of the types, the ranges (age 17–90, hours 1–99, capital-gain 0–99 999, capital-loss 0–4 356), or the allowed categories.

| Check | Column | Violations | Of |
|---|---|---|---|
| Missing | workclass | 2 799 (5.7%) | 48 842 |
| Missing | occupation | 2 809 (5.8%) | 48 842 |
| Missing | native-country | 857 (1.8%) | 48 842 |
| Consistency | relationship Husband, sex Female | 1 | 48 842 |
| Consistency | relationship Wife, sex Male | 3 | 48 842 |
| Duplicate | exact duplicate rows | 52 | 48 842 |

Education and education-num agree in every row. 3 620 rows (7.4%) have at least one missing value. The data is not changed by validation; missing values are filled in only in the cleaning step, and the 24 duplicates that fall in the training part are removed there.

### Split and cleaning

| | Rows |
|---|---|
| Training before duplicate removal | 34 189 |
| Duplicates removed from training | 24 |
| Training after | 34 165 |
| Test (untouched) | 14 653 |

Clipping bounds learned on the training part:

| Column | Lower | Upper |
|---|---|---|
| age | 17 | 74 |
| fnlwgt | 27 037 | 509 629 |
| education-num | 3 | 16 |
| capital-gain | 0 | 15 024 |
| capital-loss | 0 | 1 980 |
| hours-per-week | 8 | 80 |

Clipping capital-gain at 15 024 also changes the 244 rows with the value 99 999, which looks like a cap on larger values.

### Derived features

Logistic Regression baseline, trained on the cleaned training rows and scored on the untouched test rows:

| Features | Model inputs | Test accuracy | Test F1 (>50K) |
|---|---|---|---|
| Without derived features | 105 | 0.8540 | 0.6601 |
| With `capital_net` and `hours_per_age` | 107 | 0.8578 | 0.6696 |

The test set has 14 653 rows. Accuracy rises by 0.38 percentage points and F1 by 0.95 points. Only one run was made and no significance test was done, so this is a small gain whose reliability is not established.

### Label quality

| Check | Result |
|---|---|
| 50 random rows (seed 42, `results/audit_sample_50.csv`) with an impossible value | 0 |
| Rows with an impossible value in the whole data | 4 (all relationship/sex contradictions) |
| Groups of rows with identical features | 54 |
| Of these, groups with conflicting income labels | 5 (10 rows) |
| Test rows whose features also occur in the training part | 27 |

The 50 rows were checked against the data dictionary by a script (ranges, allowed categories, education against education-num, Husband/Wife against sex) and also read through; nothing impossible was found. A few rows are unusual but possible, for example age 25, married, relationship "Own-child". The 5 conflicting groups (`results/duplicate_conflicts.csv`) are a lower bound on label noise: any two people with identical features can legitimately differ in income, so no model can be perfect on this data.

### Reproducibility

SHA256 of the processed data (training file followed by test file):

```
c5ff5150dc2e06fa6c5e5e0a27fa548cf8be74f77c1d16008165eb5a8027ed99
```

Repeated full runs gave the same hash and the same configuration file. The processed files (34 165 and 14 653 rows, 17 columns) are written to `data/processed/`, which is not committed. The fitted transformer is saved as `results/preprocessor.joblib`.

### Download problem

The address that scikit-learn 1.5.0 uses for OpenML (`api.openml.org`) returned an HTML "not found" page on 2 December 2026, while the same API worked on `openml.org`. The loader tries the normal call first and, if it fails, retries with the address switched to `openml.org`. The loaded data is the same dataset 1590 version 2 with 48 842 rows and 15 columns.

## 4. Conclusions

1. The raw data is quite clean: no range or type problems, only 7.4% of rows with missing values, 52 duplicates. The real quality issues are subtler: 4 impossible relationship and sex pairs, a probable cap on capital-gain, and identical people with different labels.
2. Leakage is prevented by order, not by care alone: the split comes first, and every statistic is learned on the training rows through a fitted object that is only applied to the test rows. The tests check this.
3. The derived features helped only a little (+0.38 points of accuracy, +0.95 points of F1), because the model already has the capital gain, capital loss and hours as separate inputs. The class imbalance matters more: the accuracy of 0.85 should be read against 0.76 for always answering "<=50K".
