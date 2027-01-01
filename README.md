# Stroke Prediction Fairness Audit

Can a classifier score 95% accuracy while missing every recorded stroke? On this dataset, it can. This AI ethics project examines who gets missed when a rare outcome is summarized with a single accuracy score. It compares two classifiers on the same held-out records and measures errors by age and recorded gender.

## Findings

The source contains 5,110 records and 249 positive stroke labels (4.9%). The test set contains 1,022 records, including 50 positives.

| Model | Accuracy | Positive cases identified | Positive cases missed | False alarms among 972 negatives |
| --- | ---: | ---: | ---: | ---: |
| Always predict no stroke | 95.1% | 0 of 50 | 50 | 0 |
| Class-weighted logistic regression | 74.6% | 40 of 50 | 10 | 250 |

The weighted model identified 80% of positives overall. Every positive prediction came from the 40-and-older group. For that group, the model identified 40 of 45 positives, but also flagged 250 of 525 negatives. Among people under 40, it missed all five positives. Each case in that younger group changes measured sensitivity by 20 percentage points.

| Group | Identified / actual positives | Sensitivity | False alarms / actual negatives |
| --- | ---: | ---: | ---: |
| Age under 40 | 0 / 5 | 0.0% | 0 / 447 |
| Age 40 and older | 40 / 45 | 88.9% | 250 / 525 |
| Recorded gender Female | 24 / 29 | 82.8% | 144 / 570 |
| Recorded gender Male | 16 / 21 | 76.2% | 106 / 402 |

The sensitivity difference was −88.9 percentage points for under 40 minus 40 and older, and +6.6 points for Female minus Male. These are descriptive equal-opportunity gaps on one split. Small positive counts make their size uncertain. The always-negative baseline also illustrates a limit of this metric: both age groups have identical sensitivity when a model misses everyone.

## Method and tools

- **Python and pandas** read the selected features, define comparison groups, and produce aggregate tables.
- **scikit-learn** makes a stratified 80/20 train/test split (seed 42). A pipeline learns median imputation and scaling for numeric features, plus mode imputation and one-hot encoding for categorical features, using the training partition alone.
- **Model evaluation** compares a constant negative prediction with logistic regression using balanced class weights and its default decision boundary. Age and recorded gender are among the model inputs. The record ID is excluded.
- **Automation and Jupyter** provide two entry points. A command regenerates the aggregate CSV, and a notebook walks through the baseline, subgroup denominators, and sensitivity differences.

Age bands cover everyone, including people aged exactly 40. Gender rows use the source labels Female and Male. The remaining source category has too few observations for a meaningful separate estimate. Overall metrics include all held-out records. The dataset records stroke status without a follow-up period. These results describe label classification on this dataset and cannot establish clinical utility or the cause of a subgroup difference.

## Reproduce the audit

Use Python 3.12. Download the source CSV from the [Stroke Prediction Dataset by fedesoriano](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place it at `data/healthcare-dataset-stroke-data.csv` in your local checkout. Keep the original row order to reproduce the split.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py data/healthcare-dataset-stroke-data.csv
```

The command writes [results/holdout.csv](results/holdout.csv). To explore the results interactively, open [fairness-audit.ipynb](fairness-audit.ipynb) in Jupyter with the same Python environment. The [research notes](research-notes.md) trace the original course question to the decisions in this audit.

## Further Reading

Cathy O’Neil’s *Weapons of Math Destruction: How Big Data Increases Inequality and Threatens Democracy* (Crown, 2016) asks readers to consider who bears the cost of a model’s errors. That question motivates a closer look at the audit’s 80% overall sensitivity. The model detected 40 of 45 recorded stroke cases among people aged 40 and older and missed all five among those under 40. With only five younger cases in the test set, that result warrants further study. [Publisher’s book page](https://www.penguinrandomhouse.com/books/241363/weapons-of-math-destruction-by-cathy-oneil/)
