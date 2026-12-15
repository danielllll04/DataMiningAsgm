"""Shared model inputs and preprocessing for all five models (Option 3).

Follows the team's evaluation protocol (Section 1 of the group notebook):

- the official stratified 80/20 split in ``results/test_split_ids.csv`` (seed 42),
  joined to the final dataset on ``customer_id``: 1,200 train and 300 test customers;
- the LLM text features from ``data/text_features.csv``;
- every learned transformation is fitted on the training customers only, which is
  guaranteed by putting it inside a scikit-learn Pipeline that is fitted on train.

Example
-------
    from src.preprocessing import load_model_data, make_preprocessor, NUMERIC_COLUMNS, TEXT_COLUMNS

    train, test = load_model_data()
    pre = make_preprocessor(TEXT_COLUMNS, scale=True)   # scale=True for LogReg and k-NN
    model = Pipeline([("features", pre), ("model", ...)]).fit(train[NUMERIC_COLUMNS + TEXT_COLUMNS], train[TARGET])
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn_30d"
NUMERIC_COLUMNS = [
    "orders_last_30d",
    "days_since_last_order",
    "avg_basket_value",
    "late_deliveries_last_30d",
    "refunds_last_30d",
]
# Main comparison across the five models (agreed with Option 1).
TEXT_COLUMNS = ["sentiment", "complaint_category"]
# Optional extra, tested separately from the main comparison.
CHURN_INTENT_COLUMN = "churn_intent"


def load_model_data(root: str | Path = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join the dataset, official split and text features, check them, and return (train, test)."""
    root = Path(root)
    dataset = pd.read_csv(root / "data/grocery_churn_data.csv")
    split = pd.read_csv(root / "results/test_split_ids.csv")
    features = pd.read_csv(root / "data/text_features.csv",
                           usecols=["customer_id", *TEXT_COLUMNS, CHURN_INTENT_COLUMN])

    for name, table in [("split", split), ("text features", features)]:
        ids = table["customer_id"]
        if ids.isna().any() or ids.duplicated().any() or set(ids) != set(dataset["customer_id"]):
            raise ValueError(f"{name} must contain exactly one row for each customer in the dataset.")

    data = (dataset.merge(split, on="customer_id", validate="one_to_one")
                   .merge(features, on="customer_id", validate="one_to_one"))
    if data["split"].value_counts().to_dict() != {"train": 1200, "test": 300}:
        raise ValueError("Expected the official 1,200/300 train/test assignments.")
    if data[TEXT_COLUMNS + [CHURN_INTENT_COLUMN]].isna().any().any():
        raise ValueError("Text features must include the no-message defaults.")

    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    return train, test


def make_preprocessor(categorical_columns: list[str] | None = None, scale: bool = False,
                      extra_numeric: list[str] | None = None) -> ColumnTransformer:
    """Numeric columns (scaled only if ``scale``) plus one-hot encoded categorical columns.

    Tree models (Decision Tree, Random Forest, Gradient Boosting) do not need scaling.
    Logistic Regression and k-NN should use ``scale=True``.
    """
    numeric = NUMERIC_COLUMNS + (extra_numeric or [])
    transformers = [("numeric", StandardScaler() if scale else "passthrough", numeric)]
    if categorical_columns:
        transformers.append(("text", OneHotEncoder(handle_unknown="ignore"), categorical_columns))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
