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
- `notebooks/02_text_features_rf.ipynb`: text feature analysis and validation (sections a to f), shared
  preprocessing (g) and Random Forest (h). Sections g and h wait for the shared train/test split.
- `figures/text_01_*.png` to `figures/text_03_*.png`: plots saved by the notebook.
- `results/text_feature_accuracy.csv`: accuracy of `complaint_category` and `churn_intent` against the templates.
- `docs/text_features.md`: method, validation and sample outputs.

### Running the notebook

Run it from the `notebooks/` folder because its paths are relative. Section e needs `src/generate_data.py`
(Option 2) as the answer key and prints a skip note if it is missing.

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 02_text_features_rf.ipynb
```

### Validation

Checked against the simulator's templates, which the model never sees: `complaint_category` is 99.9% correct and
`churn_intent` 97.8% (687 messages). Customers flagged with `churn_intent = 1` churn at 58% against 28% for the rest.
Accuracy is optimistic because the messages are templated. See `docs/text_features.md`.
