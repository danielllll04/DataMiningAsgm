"""Collect and score every model's test predictions on the same footing (Option 4).

Each model owner exports one row per test customer in the team's handoff format
(Section 1 of the group notebook): ``customer_id``, ``actual_churn``, ``predicted_churn``
and ``churn_probability``. This module

- reads every known predictions file from ``results/``, skipping (with a printed note) any
  model whose file does not exist yet, so a model appears as soon as its owner pushes it;
- renames older column names (``actual``, ``predicted``, ``probability``) to the handoff format;
- checks that every model covers exactly the 300 official test customers with the same labels;
- recalculates all metrics from the predictions, so every model is scored the same way.

Example
-------
    from src.evaluation import load_predictions, score_predictions

    predictions = load_predictions(".")
    scores = score_predictions(predictions)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

HANDOFF_COLUMNS = ["customer_id", "actual_churn", "predicted_churn", "churn_probability"]
OLD_COLUMN_NAMES = {"actual": "actual_churn", "predicted": "predicted_churn", "probability": "churn_probability"}

# (model family, owner, predictions file, how to map the file's rows to model names).
# A file that holds several models has a ``model`` column. ``rename`` maps its values to the
# names used in the comparison; rows whose name is not listed are ignored.
SOURCES = [
    ("Decision Tree", "Option 1", "decision_tree_numeric_predictions.csv", "decision_tree_numeric"),
    ("Decision Tree", "Option 1", "decision_tree_with_text_predictions.csv", "decision_tree_with_text"),
    ("Logistic Regression", "Option 2", "logreg_predictions.csv", {
        "logreg_numeric": "logistic_regression_numeric",
        "logreg_numeric_plus_ai": "logistic_regression_with_text",
    }),
    ("Random Forest", "Option 3", "random_forest_numeric_predictions.csv", "random_forest_numeric"),
    ("Random Forest", "Option 3", "random_forest_with_text_predictions.csv", "random_forest_with_text"),
    ("Gradient Boosting", "Option 4", "gradient_boosting_numeric_predictions.csv", "gradient_boosting_numeric"),
    ("Gradient Boosting", "Option 4", "gradient_boosting_with_text_predictions.csv", "gradient_boosting_with_text"),
    ("k-Nearest Neighbors", "Option 5", "knn_numeric_predictions.csv", "knn_numeric"),
    ("k-Nearest Neighbors", "Option 5", "knn_with_text_predictions.csv", "knn_with_text"),
]
FAMILY_ORDER = ["Decision Tree", "Logistic Regression", "Random Forest", "Gradient Boosting", "k-Nearest Neighbors"]


def _test_labels(root: Path) -> pd.Series:
    """True churn label of the 300 official test customers, indexed by customer_id."""
    split = pd.read_csv(root / "results/test_split_ids.csv")
    data = pd.read_csv(root / "data/grocery_churn_data.csv", usecols=["customer_id", "churn_30d"])
    test_ids = split.loc[split["split"] == "test", "customer_id"]
    return data.set_index("customer_id").loc[test_ids, "churn_30d"]


def _check(name: str, frame: pd.DataFrame, labels: pd.Series) -> None:
    """Raise if a model's predictions do not match the official test customers and labels."""
    if frame["customer_id"].duplicated().any() or set(frame["customer_id"]) != set(labels.index):
        raise ValueError(f"{name}: expected exactly one row for each of the {len(labels)} official test customers.")
    actual = frame.set_index("customer_id")["actual_churn"]
    if not actual.equals(labels.loc[actual.index].astype(actual.dtype)):
        raise ValueError(f"{name}: actual_churn does not match churn_30d in the dataset.")
    if not frame["predicted_churn"].isin([0, 1]).all():
        raise ValueError(f"{name}: predicted_churn must be 0 or 1.")
    if not frame["churn_probability"].between(0, 1).all():
        raise ValueError(f"{name}: churn_probability must be between 0 and 1.")


def load_predictions(root: str | Path = ".", verbose: bool = True) -> pd.DataFrame:
    """Return all available test predictions in one long table.

    Columns: ``model``, ``family``, ``owner``, ``feature_set`` (``numeric`` or ``with_text``)
    plus the four handoff columns. Models whose file is missing are skipped with a note.
    """
    root = Path(root)
    labels = _test_labels(root)
    frames, missing = [], []
    for family, owner, filename, names in SOURCES:
        path = root / "results" / filename
        if not path.exists():
            missing.append(f"{family} ({owner}): results/{filename}")
            continue
        table = pd.read_csv(path).rename(columns=OLD_COLUMN_NAMES)
        if isinstance(names, str):
            parts = {names: table}
        else:
            parts = {new: table[table["model"] == old] for old, new in names.items() if (table["model"] == old).any()}
        for model, frame in parts.items():
            frame = frame[HANDOFF_COLUMNS].reset_index(drop=True)
            _check(model, frame, labels)
            frames.append(frame.assign(model=model, family=family, owner=owner,
                                       feature_set="with_text" if model.endswith("_with_text") else "numeric"))
    if verbose:
        print(f"Loaded {len(frames)} models on {len(labels)} test customers.")
        for note in missing:
            print(f"  Not available yet, skipped: {note}")
    if not frames:
        raise FileNotFoundError("No prediction files found in results/.")
    columns = ["model", "family", "owner", "feature_set"] + HANDOFF_COLUMNS
    return pd.concat(frames, ignore_index=True)[columns]


def metrics(actual, predicted, probability) -> dict:
    """All comparison metrics for one model. F1, precision and recall refer to the churn class."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted),
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probability),
        "pr_auc": average_precision_score(actual, probability),
        "brier": brier_score_loss(actual, probability),
        "churners_caught": int(((predicted == 1) & (actual == 1)).sum()),
        "churners_missed": int(((predicted == 0) & (actual == 1)).sum()),
        "false_alarms": int(((predicted == 1) & (actual == 0)).sum()),
    }


def score_predictions(predictions: pd.DataFrame, add_baseline: bool = True) -> pd.DataFrame:
    """One row of metrics per model, in team order, optionally with a 'predict nobody churns' row.

    The baseline predicts 0 for everyone and gives every customer the same churn probability (the
    test churn rate), so its accuracy is the share of retained customers and its ROC-AUC is 0.5.
    """
    rows = []
    for model, frame in predictions.groupby("model", sort=False):
        first = frame.iloc[0]
        rows.append({"model": model, "family": first["family"], "owner": first["owner"],
                     "feature_set": first["feature_set"],
                     **metrics(frame["actual_churn"], frame["predicted_churn"], frame["churn_probability"])})
    scores = pd.DataFrame(rows)
    scores["family"] = pd.Categorical(scores["family"], FAMILY_ORDER, ordered=True)
    scores = scores.sort_values(["family", "feature_set"], kind="stable").reset_index(drop=True)
    scores["family"] = scores["family"].astype(str)

    if add_baseline:
        actual = predictions.drop_duplicates("customer_id")["actual_churn"].to_numpy()
        baseline = {"model": "predict_nobody_churns", "family": "Baseline", "owner": "-", "feature_set": "-",
                    **metrics(actual, np.zeros_like(actual), np.full(len(actual), actual.mean()))}
        scores = pd.concat([pd.DataFrame([baseline]), scores], ignore_index=True)
    return scores


def bootstrap_scores(predictions: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """F1 and ROC-AUC of every model on ``n_boot`` bootstrap resamples of the test customers.

    The resamples are paired: in each draw every model is scored on the same resampled customers,
    so differences between models can be read directly from the same draw. Returns one row per
    (draw, model) with the columns ``draw``, ``model``, ``f1`` and ``roc_auc``.
    """
    wide = {name: frame.set_index("customer_id").sort_index() for name, frame in predictions.groupby("model", sort=False)}
    first = next(iter(wide.values()))
    actual = first["actual_churn"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(n_boot):
        idx = rng.integers(0, len(actual), len(actual))
        y = actual[idx]
        for name, frame in wide.items():
            rows.append({"draw": draw, "model": name,
                         "f1": f1_score(y, frame["predicted_churn"].to_numpy()[idx], zero_division=0),
                         "roc_auc": roc_auc_score(y, frame["churn_probability"].to_numpy()[idx])})
    return pd.DataFrame(rows)


def confidence_intervals(boot: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Percentile confidence interval of F1 and ROC-AUC for each model from ``bootstrap_scores``."""
    tail = (1 - level) / 2
    out = boot.groupby("model", sort=False)[["f1", "roc_auc"]].quantile([tail, 1 - tail]).unstack()
    out.columns = [f"{metric}_{'low' if q == tail else 'high'}" for metric, q in out.columns]
    return out.reset_index()


def paired_difference(boot: pd.DataFrame, model_a: str, model_b: str, level: float = 0.95) -> dict:
    """Bootstrap difference ``model_a - model_b`` in F1 and ROC-AUC, with its confidence interval.

    If the interval contains 0, the test set cannot tell the two models apart on that metric.
    """
    tail = (1 - level) / 2
    a = boot[boot["model"] == model_a].set_index("draw")
    b = boot[boot["model"] == model_b].set_index("draw")
    result = {"model_a": model_a, "model_b": model_b}
    for metric in ["f1", "roc_auc"]:
        diff = a[metric] - b[metric]
        low, high = diff.quantile([tail, 1 - tail])
        result |= {f"{metric}_diff": diff.mean(), f"{metric}_low": low, f"{metric}_high": high,
                   f"{metric}_clear": not (low <= 0 <= high)}
    return result
