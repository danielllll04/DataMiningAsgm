# WIE3007 Data Mining Group Project

## Start here

1. Open `WIE3007_Group_Project.ipynb` in Jupyter or Google Colab.
2. Agree on the business problem, prediction target, and data columns before modelling.
3. Use a shared train/test split and metrics. Fit preprocessing on training data only.

| Option | Notebook ownership | Model |
| --- | --- | --- |
| 1 · Daniel | Project setup, evaluation protocol and baseline | Decision Tree |
| 2 | GenAI-assisted simulation and EDA | Logistic Regression |
| 3 | LLM/SLM feature extraction and preprocessing | Random Forest |
| 4 | Evaluation and model comparison | Gradient Boosting |
| 5 | Feature importance, interpretation and business insights | k-Nearest Neighbors |

Options 2–5 are pending teammate selection.

## GitHub workflow

- Create your own branch from `main`, for example `daniel/decision-tree`.
- Make at least six meaningful commits during Weeks 5–13. Each person contributes to a notebook section and their own model.
- Open a pull request to `main`. Review or comment on at least one teammate's pull request.
- Merge using **Create a merge commit** to preserve individual commits. Coordinate edits to the shared notebook to avoid conflicts.
- Keep credentials out of notebooks and committed files. Record AI prompts, model names and validation steps in your section.

## Delivery

Aim to finish model runs by the end of Week 12 and complete the notebook, report and video by the end of Week 13. Submit the repo, final notebook, report (PDF/DOCX) and recorded presentation in Week 14. Confirm the report page limit with the lecturer.

## Churn dataset and data generation

Topic: predict which grocery delivery customers will not order again in the next 30 days
(`churn_30d`), and test whether AI-extracted sentiment and complaint categories from
support messages improve the predictions.

### Project layout

```
src/        data generation scripts
data/       generated datasets and the LLM message cache
docs/       data dictionary and AI usage notes
notebooks/  EDA and Logistic Regression notebook
figures/    plots saved by the notebook
results/    metrics, predictions and split ids saved by the notebook
```

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Regenerating the data

All numeric columns and the churn label come from a seeded simulation (seed 42,
1,500 customers). The generator only decides what the support messages say.

Without an API key (template-based messages, fully deterministic):

```bash
python src/generate_data.py
```

With an API key (messages written by an LLM, cached in `data/llm_messages.csv`):

```bash
export ANTHROPIC_API_KEY="your-key-here"
python src/generate_data.py --llm
```

Messages already in the cache are reused, so reruns do not call the API again. If the
key is missing or a call fails, the affected customers fall back to template messages
and the script still finishes. The numeric columns and `churn_30d` are identical
under both modes.

See `docs/data_dictionary.md` for every column and `docs/ai_usage.md` for how GenAI was used.

## EDA and Logistic Regression notebook

`notebooks/01_eda_logreg.ipynb` holds the exploratory analysis (sections a to f), the Logistic Regression model
(g), coefficient interpretation (h), a numeric versus AI features comparison (i) and the metrics export (j).

### Running it

Install the requirements as described above, then run the notebook from the `notebooks/` folder because its paths
are relative:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda_logreg.ipynb
```

or open it in Jupyter and choose Run All. The notebook reads `data/grocery_churn_data.csv`, so no API key is
needed. To rebuild the dataset first, use `python src/generate_data.py` (templates) or
`python src/generate_data.py --llm` with `ANTHROPIC_API_KEY` set, as described above.

Section i compares the model with and without AI features. It reads `sentiment` and `complaint_category` from
`data/text_features.csv` (joined on `customer_id`) and runs on the same train/test split. If that file is missing it
is skipped with a printed note.

### Where outputs are saved

- `figures/`: all plots as PNG files, numbered in notebook order (`01_` to `11_`).
- `results/logreg_metrics.csv`: test metrics with the columns `model`, `accuracy`, `precision`, `recall`, `f1`,
  `roc_auc`. Other models can write a file in the same format and be concatenated with it.
- `results/test_split_ids.csv`: `customer_id` and `split` (`train` or `test`) for every customer. The 80/20 stratified
  split (seed 42) is provisional until the team agrees its evaluation protocol.
- `results/logreg_predictions.csv`: `model`, `customer_id`, `actual_churn`, `predicted_churn`, `churn_probability` for the 300 test
  customers, one block of rows per model (`logreg_numeric` and `logreg_numeric_plus_ai`), so other models can be
  compared on the same held-out rows.

### Logistic Regression results

Numeric features plus the `has_message` flag, scaled and L2-regularised with balanced class weights, `C` chosen by
5-fold cross-validation on the training set (stratified 80/20 split, seed 42). Metrics on the held-out test set
of 300 customers (88 churners, threshold 0.5):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| 0.723 | 0.520 | 0.750 | 0.614 | 0.807 |

The strongest drivers are the number of orders (lowers churn odds), late deliveries and refunds (raise them).

With the AI features `sentiment` and `complaint_category` added (same split, same metrics), the test results are
accuracy 0.730, precision 0.528, recall 0.739, F1 0.616 and ROC-AUC 0.811. The gain of 0.005 ROC-AUC is within
sampling noise for 88 test churners, so there is no clear improvement over the numeric model.

## AI text features (Option 3)

A small language model, **Qwen 2.5 3B** run locally with Ollama, reads each `support_message` and labels it with
`sentiment`, `complaint_category` and an optional `churn_intent` flag. The output follows the AI feature contract in
`docs/data_dictionary.md`, so every model can join it on `customer_id`.

### Using the features (no Ollama needed)

```python
import pandas as pd
data = pd.read_csv("data/grocery_churn_data.csv")
features = pd.read_csv("data/text_features.csv")
df = data.merge(features[["customer_id", "sentiment", "complaint_category", "churn_intent"]], on="customer_id")
```

All 1,500 customers are included. Customers without a message have `sentiment = neutral` and
`complaint_category = no_message`.

### Regenerating them

```bash
ollama pull qwen2.5:3b
python -m src.text_features data/grocery_churn_data.csv data/text_features.csv
python -m src.check_text_features data/grocery_churn_data.csv data/text_features.csv
```

### Files

- `src/text_features.py`: prompt, worked examples, output schema, validation and the extraction run.
- `src/check_text_features.py`: scores the labels against the simulator's message templates.
- `data/text_features.csv`: the extracted features (prompt v4).
- `src/preprocessing.py`: shared model inputs for all five models. Joins the dataset, the official split and the text
  features, checks them, and builds the preprocessing (one-hot text features, optional scaling).
- `notebooks/02_text_features_rf.ipynb`: text feature analysis and validation (sections a to f), shared
  preprocessing (g) and Random Forest (h).
- `figures/text_01_*.png` to `figures/text_03_*.png`, `figures/rf_01_*.png` to `figures/rf_03_*.png`: plots saved by
  the notebook.
- `results/text_feature_accuracy.csv`: accuracy of `complaint_category` and `churn_intent` against the templates.
- `results/random_forest_metrics.csv` and `results/random_forest_*_predictions.csv`: Random Forest test metrics and
  predictions in the team's handoff format (`customer_id`, `actual_churn`, `predicted_churn`, `churn_probability`).
- `docs/text_features.md`: method, validation and sample outputs.

### Running the notebook

Run it from the `notebooks/` folder because its paths are relative. Section e uses `src/generate_data.py`
(Option 2) as the answer key. The Random Forest search takes about a minute and a half.

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 02_text_features_rf.ipynb
```

### Validation

Checked against the simulator's templates, which the model never sees: `complaint_category` is 99.9% correct and
`churn_intent` 97.8% (687 messages). Customers flagged with `churn_intent = 1` churn at 58% against 28% for the rest.
Accuracy is optimistic because the messages are templated. See `docs/text_features.md`.

### Random Forest results

Official split (1,200 train, 300 test), balanced class weights, depth, leaf size and features per split tuned by
5-fold cross-validation on the training set (churn-class F1). Test metrics:

| Feature set | Churn-class F1 | ROC-AUC |
| --- | ---: | ---: |
| Five numeric features | 0.641 | 0.816 |
| Numeric + sentiment and complaint category (main comparison) | 0.598 | 0.816 |
| Numeric + sentiment, complaint category and churn_intent (separate test) | 0.602 | 0.809 |

The forest beats the Decision Tree baseline (F1 0.591, ROC-AUC 0.769). The text features do not improve it:
`days_since_last_order`, late deliveries, order count and refunds drive the predictions, and in this simulated data
the complaint categories largely repeat what the late-delivery and refund counts already show.
