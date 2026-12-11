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
notebooks/  analysis notebooks (added later)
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
