"""Reproduce the aggregate error audit for the Stroke Prediction Dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CATEGORICAL = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
SEED = 42


def error_counts(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "records": len(actual),
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
        "accuracy": (tp + tn) / len(actual),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "false_positive_rate": fp / (fp + tn) if fp + tn else float("nan"),
    }


def evaluate(csv_path):
    data = pd.read_csv(csv_path, usecols=NUMERIC + CATEGORICAL + ["stroke"])
    if set(data.stroke.unique()) != {0, 1} or data.age.isna().any():
        raise ValueError("Expected complete binary stroke labels and nonmissing ages.")

    train, test = train_test_split(
        data, test_size=0.2, stratify=data.stroke, random_state=SEED
    )
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    classifier = make_pipeline(
        preprocessing, LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    features = NUMERIC + CATEGORICAL
    classifier.fit(train[features], train.stroke)
    predictions = {
        "always_negative": pd.Series(0, index=test.index),
        "weighted_logistic": pd.Series(classifier.predict(test[features]), index=test.index),
    }
    groups = {
        "overall": pd.Series(True, index=test.index),
        "age_under_40": test.age < 40,
        "age_40_plus": test.age >= 40,
        "gender_female": test.gender == "Female",
        "gender_male": test.gender == "Male",
    }
    rows = []
    for model, predicted in predictions.items():
        for group, mask in groups.items():
            if mask.sum() >= 20:
                counts = error_counts(test.loc[mask, "stroke"], predicted[mask])
                rows.append({"model": model, "group": group, **counts})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local path to the source CSV")
    parser.add_argument("--output", type=Path, default=Path("results/holdout.csv"))
    args = parser.parse_args()
    report = evaluate(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False, float_format="%.6f", na_rep="NA")


if __name__ == "__main__":
    main()
