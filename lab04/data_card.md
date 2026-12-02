# Data card: UCI Adult (Census Income), as processed in Lab 4

## Summary

Tabular data about people from the 1994 US Census. Each row has 14 attributes (demographic and employment) and a label: whether the person's yearly income is above 50 000 USD. The task is binary classification.

## Source

- **Origin:** UCI Machine Learning Repository, "Adult" dataset, donated on 30 April 1996. Extracted by Barry Becker from the 1994 Census Bureau database using the conditions age > 16, adjusted gross income > 100, final weight > 1 and hours per week > 0.
- **Downloaded from:** OpenML, dataset 1590, version 2 (the original training and test files merged), with `fetch_openml(name='adult', version=2, as_frame=True)`.
- **Citation:** R. Kohavi, "Scaling Up the Accuracy of Naive-Bayes Classifiers: a Decision-Tree Hybrid", KDD-96, 1996.

## License

- UCI lists the dataset under Creative Commons Attribution 4.0 International (CC BY 4.0), which requires attribution.
- The OpenML metadata gives the licence as "Public".

Checked on the dataset pages on 2 December 2026.

## Size and format

| | |
|---|---|
| Rows × columns | 48 842 × 15 (14 features and the label) |
| Raw download | ARFF file, about 6 MB |
| Positive class (>50K) | 23.9% of rows |
| Processed training set | 34 165 rows, 17 columns (14 features, 2 derived, label) |
| Processed test set | 14 653 rows, same columns |

**Features.** Numeric: age, fnlwgt (census sampling weight), education-num, capital-gain, capital-loss, hours-per-week. Categorical: workclass, education, marital-status, occupation, relationship, race, sex, native-country.

**Derived (Lab 4):** `capital_net` = capital-gain − capital-loss; `hours_per_age` = hours-per-week / (age − 16).

## Processing

Run `python lab04/src/pipeline.py`. Details are in `results/pipeline_config.yaml`.

1. Stratified 70/30 split with seed 42, before any cleaning.
2. Exact duplicate rows removed from the training part only (24 rows). The test part is not changed.
3. Missing values (`?`, stored as missing in OpenML): median for numeric and most frequent value for categorical columns, learned on the training part.
4. Numeric columns clipped to the 1st and 99th percentile of the training part.
5. Derived features added.

**SHA256 of the processed data** (`data/processed/train.csv` followed by `data/processed/test.csv`):

```
c5ff5150dc2e06fa6c5e5e0a27fa548cf8be74f77c1d16008165eb5a8027ed99
```

The same hash was produced in every repeated run with the pinned library versions. The hashes of the two files separately are in the config file.

## Data quality

- No type, range or category violations against the schema of the assignment.
- Missing values: workclass 5.7%, occupation 5.8%, native-country 1.8%; 3 620 rows (7.4%) have at least one.
- 52 exact duplicate rows in the whole dataset.
- 5 groups of two rows have identical features but different labels.
- 4 rows contradict the data dictionary: 3 with relationship "Wife" and sex Male, 1 with "Husband" and sex Female.
- 244 rows have capital-gain exactly 99 999, which looks like a cap on larger values rather than a real amount.

## Known biases

- **Age of the data.** The data is from 1994. Incomes are not adjusted for inflation, and the labour market and the meaning of the 50 000 threshold have changed.
- **Sex.** 66.9% of rows are male. 30.4% of men are labelled above 50K, against 10.9% of women. A model learns this gap, and "relationship" (Husband, Wife) and "marital-status" carry sex-related information even if `sex` is removed.
- **Race.** 85.5% of rows are White. Amer-Indian-Eskimo has 470 rows and Other has 406, so results for these groups are very uncertain. The categories are coarse and dated.
- **Origin.** 89.7% of rows have native country United States.
- **Selection.** Only people meeting the extraction conditions are included (for example income above 100 and age above 16), so the data does not represent the whole population.
- **Missing values are probably not random.** They occur in workclass, occupation and native-country, and imputing the most frequent value (mostly "Private" and "United-States") hides this.
- **Labels.** Income is a threshold on a reported number and is not a measure of individual merit or ability. Class imbalance (23.9% positive) makes accuracy look better than the model is: always predicting "<=50K" gives about 76%.
- **Sampling weights.** `fnlwgt` is kept as a feature, but the weights are not used to reweight the sample, so statistics do not describe the US population.

## Privacy

- There are no names or direct identifiers.
- The rows are individual-level census records, and combinations of ordinary attributes can single out a person. Using age, sex, race and native country, 3.1% of rows are unique; using seven attributes (adding marital status, education and occupation), 32.0% are unique and 55.4% share their combination with fewer than 5 other rows. Linking with another dataset could therefore re-identify people.
- Race, sex, marital status and income are sensitive attributes. Do not combine this data with other personal data.
- 54 groups of rows have identical features, so some people cannot be told apart.

## Intended and not intended use

- **Intended:** teaching, and comparing data processing and modelling methods.
- **Not intended:** decisions about real people (credit, hiring, housing, benefits), or any claim about the present-day population.
