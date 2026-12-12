"""Check LLM-extracted text features against the simulator's known answers.

The dataset's support messages come from fixed templates in ``src/generate_data.py``
(Option 2), and each template belongs to exactly one complaint category. That gives
a ground truth for ``complaint_category`` that the LLM never sees, so we can measure
its accuracy instead of only eyeballing outputs.

``churn_intent`` is checked against the phrases where the customer says they are
leaving ("switching to another app", "Not ordering again", "cancelling my account").
The simulator also appends "Very disappointed." as a churn-intent phrase, but it does
not mention leaving, so under our definition it counts as churn_intent = 0.

Usage
-----
    python -m src.check_text_features data/grocery_churn_data.csv data/text_features.csv
    python -m src.check_text_features DATA FEATURES --generator path/to/generate_data.py
"""

from __future__ import annotations

import argparse
import importlib.util
import re

import pandas as pd

LEAVING_PHRASES = ["switching to another app", "Not ordering again", "cancelling my account"]


def load_templates(generator_path: str) -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location("generate_data", generator_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TEMPLATES


def true_category(message: str, templates: dict[str, list[str]]) -> str | None:
    """Return the category whose template the message was built from."""
    for category, patterns in templates.items():
        for template in patterns:
            regex = re.escape(template).replace(r"\{n\}", r"\d+").replace(r"\{ordinal\}", r"\w+")
            if re.match(regex, message):
                return category
    return None


def add_answer_key(df: pd.DataFrame, templates: dict[str, list[str]]) -> pd.DataFrame:
    """Keep customers with a message and add true_category and true_churn_intent."""
    msg = df[df["support_message"].notna()].copy()
    msg["true_category"] = msg["support_message"].map(lambda m: true_category(m, templates))
    msg["true_churn_intent"] = msg["support_message"].str.contains(
        "|".join(LEAVING_PHRASES), case=False).astype(int)
    return msg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data")
    parser.add_argument("features")
    parser.add_argument("--generator", default="src/generate_data.py")
    args = parser.parse_args()

    templates = load_templates(args.generator)
    df = pd.read_csv(args.data).merge(pd.read_csv(args.features), on="customer_id")
    msg = add_answer_key(df, templates)

    unmatched = msg["true_category"].isna().sum()
    cat_acc = (msg["complaint_category"] == msg["true_category"]).mean()
    churn_acc = (msg["churn_intent"] == msg["true_churn_intent"]).mean()

    print(f"Messages checked: {len(msg)} ({unmatched} not matched to a template)")
    print(f"complaint_category accuracy: {cat_acc:.1%}")
    print(f"churn_intent accuracy:       {churn_acc:.1%}")
    print("\nCategory confusion (rows = true, columns = LLM):")
    print(pd.crosstab(msg["true_category"], msg["complaint_category"]).to_string())

    wrong = msg[(msg["complaint_category"] != msg["true_category"])
                | (msg["churn_intent"] != msg["true_churn_intent"])]
    if len(wrong):
        print("\nDistinct messages with an error:")
        cols = ["support_message", "true_category", "complaint_category",
                "true_churn_intent", "churn_intent"]
        with pd.option_context("display.max_colwidth", 80, "display.width", 250):
            print(wrong.drop_duplicates("support_message")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
