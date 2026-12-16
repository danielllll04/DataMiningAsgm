# AI Text Features (Option 3)

This file documents how sentiment, complaint category and churn intent were extracted from
`support_message` with a small language model. It feeds Section 3 of the notebook and the final report.

## 1. Output

File: `data/text_features.csv`. One row per customer, all 1,500 customers, joined to
`data/grocery_churn_data.csv` on `customer_id`. The format follows the **AI feature contract** in
`docs/data_dictionary.md` (Option 2), so the Logistic Regression comparison can use it unchanged.

| Column | Values | Model input? |
| --- | --- | --- |
| `customer_id` | Join key, `C0001` to `C1500`. | No (key) |
| `sentiment` | `positive`, `neutral`, `negative`. Customers without a message get `neutral` (contract rule). | Yes |
| `complaint_category` | `late_delivery`, `missing_or_wrong_items`, `damaged_or_spoiled`, `refund_issue`, `substitution`, `app_or_promo`, `support_response`, `positive_feedback`, or `no_message`. | Yes |
| `churn_intent` | `1` if the customer says they will leave, cancel or switch apps, else `0`. **Optional extra**, not part of the contract. | Team to decide |
| `llm_status` | `ok` (labelled by the model), `skipped` (no message, model not called), `invalid` (model output failed validation twice). | No (audit) |
| `llm_model`, `prompt_version` | Model and prompt used for the row, for reproducibility. | No (audit) |

Current file: 687 `ok`, 813 `skipped`, 0 `invalid`. Prompt version `v4`.

## 2. How it works

```
support_message ──► empty? ──yes──► neutral / no_message / 0   (no model call)
                       │
                       no
                       ▼
           Qwen 2.5 3B (local, Ollama)
           system prompt + 7 worked examples
           JSON schema forces the allowed labels
                       ▼
           validate: valid JSON? labels in the allowed lists?
               ok ──► save          fail ──► retry once ──► still fails ──► unknown
```

- **Model:** `qwen2.5:3b` run locally with [Ollama](https://ollama.com). It is a small language model (SLM),
  free, needs no API key, and no customer text leaves the machine.
- **Deterministic:** temperature 0 and seed 42, so the same message always gets the same labels.
- **Structured output:** the request passes a JSON schema to Ollama, which limits the model to the allowed labels.
  `validate()` checks every response again before it is saved.
- **Duplicates:** identical messages are labelled once and the result is reused (131 distinct texts across
  687 messages).
- **Leakage:** the model sees only the message text. It never sees `churn_30d` or any numeric column.

The prompt and examples are in `src/text_features.py` (`SYSTEM_PROMPT`, `FEW_SHOT`).

## 3. Running it

Requires Python with `pandas`, and Ollama with the model downloaded. Teammates who only need the features can
load `data/text_features.csv` and skip this.

```bash
ollama pull qwen2.5:3b
python -m src.text_features --demo                    # label 10 built-in test messages
python -m src.text_features data/grocery_churn_data.csv data/text_features.csv
python -m src.check_text_features data/grocery_churn_data.csv data/text_features.csv
```

The extraction takes about 4 minutes on a laptop. It saves progress every 50 rows and resumes from the output
file if stopped. Delete the output file to relabel from scratch.

## 4. Validation

The simulator builds each message from a fixed template, and each template belongs to one complaint category
(`TEMPLATES` in `src/generate_data.py`). `src/check_text_features.py` uses that as an answer key the model never
sees. For `churn_intent`, the answer key is whether the message says the customer is leaving.

| Feature | Accuracy (687 messages) | Errors |
| --- | --- | --- |
| `complaint_category` | **99.9%** | 1 row: a late delivery with melted frozen items labelled `damaged_or_spoiled`. |
| `churn_intent` | **97.8%** | 15 rows, one sentence: "I have contacted you three times and got no answer." flagged as leaving. |

`sentiment` has no answer key. It was checked by reading every distinct message.

### Sample outputs

| support_message | sentiment | complaint_category | churn_intent |
| --- | --- | --- | --- |
| Order came 48 minutes after the estimated time. | negative | late_delivery | 0 |
| Received someone else's groceries in my delivery. Not ordering again. | negative | missing_or_wrong_items | 1 |
| Packaging was damaged and the items were crushed. | negative | damaged_or_spoiled | 0 |
| I was charged twice and nobody has refunded me yet. | negative | refund_issue | 0 |
| Please stop replacing my items without asking me first. | negative | substitution | 0 |
| How do I change my delivery address? | neutral | app_or_promo | 0 |
| Support never replied to my earlier message. Thinking of cancelling my account. | negative | support_response | 1 |
| Great service, delivery was early! | positive | positive_feedback | 0 |
| *(no message)* | neutral | no_message | 0 |

### Early signal

| Group | Customers | Churn rate |
| --- | --- | --- |
| `churn_intent = 1` | 77 | 58.4% |
| `churn_intent = 0` | 1,423 | 27.9% |
| `complaint_category = support_response` | 60 | 53.3% |
| `complaint_category = positive_feedback` | 104 | 22.1% |
| `complaint_category = no_message` | 813 | 25.0% |
