"""LLM-based feature extraction from customer support messages (Option 3).

Uses a small local language model served by Ollama (default: qwen2.5:3b) to turn
each free-text ``support_message`` into three structured features:

    sentiment           positive | neutral | negative
    complaint_category  late_delivery | missing_or_wrong_items | damaged_or_spoiled |
                        refund_issue | substitution | app_or_promo |
                        support_response | positive_feedback
    churn_intent        1 if the customer signals they may stop using the app, else 0

Customers with no support message get sentiment ``neutral``, category
``no_message`` and churn_intent 0
without calling the model. Invalid model outputs are retried once and then
recorded as ``unknown`` so they can be counted and reviewed.

Results are cached to CSV keyed by ``customer_id`` so teammates can load the
features without installing Ollama, and so interrupted runs can resume.

Usage
-----
    python -m src.text_features --demo
    python -m src.text_features data/customers.csv data/text_features.csv
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

import pandas as pd

MODEL = "qwen2.5:3b"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
PROMPT_VERSION = "v4"

SENTIMENTS = ["positive", "neutral", "negative"]
# Categories follow the "AI feature contract" in docs/data_dictionary.md
# (feature/hm-data-eda-logreg) so the Logistic Regression comparison can use them.
CATEGORIES = [
    "late_delivery",
    "missing_or_wrong_items",
    "damaged_or_spoiled",
    "refund_issue",
    "substitution",
    "app_or_promo",
    "support_response",
    "positive_feedback",
]
NO_MESSAGE = "no_message"
NO_MESSAGE_SENTIMENT = "neutral"  # contract: customers without a message are neutral
UNKNOWN = "unknown"
FEATURE_COLUMNS = ["sentiment", "complaint_category", "churn_intent"]

SYSTEM_PROMPT = """You label customer support messages for a grocery delivery app.
Return only JSON with these fields:

- "sentiment": the customer's overall tone. One of: "positive", "neutral", "negative".
- "complaint_category": the main topic of the message. One of:
    "late_delivery"           order arrived late or the delivery slot was missed
    "missing_or_wrong_items"  items missing, or the customer received the wrong order
    "damaged_or_spoiled"      goods arrived damaged, crushed, spoiled, wilted or near expiry
    "refund_issue"            refund delayed or missing, or the customer was charged wrongly
    "substitution"            the store replaced items with other products or brands
    "app_or_promo"            app crash, checkout or payment failure, promo codes, or a
                              question about the account, address or order settings
    "support_response"        customer support did not reply or was slow to answer
    "positive_feedback"       praise or thanks with no complaint
- "churn_intent": 1 if the customer says or clearly implies they will stop using
  the app, cancel, or switch to a competitor; otherwise 0. Anger, urgency or a
  repeated problem alone is NOT churn intent: the customer must mention leaving.
  "Very disappointed" or "still waiting" is NOT churn intent.

If several problems are mentioned, pick the one the customer is most upset about."""

# Few-shot examples are written for this prompt and deliberately differ from the
# dataset's messages, so the model is not copying labels from near-duplicates.
FEW_SHOT = [
    (
        "My groceries came 2 hours late again and the ice cream had melted.",
        {"sentiment": "negative", "complaint_category": "late_delivery", "churn_intent": 0},
    ),
    (
        "Hello?? My order was due at noon and it's 3pm now. Where is it???",
        {"sentiment": "negative", "complaint_category": "late_delivery", "churn_intent": 0},
    ),
    (
        "Emailed you about my voucher twice and still no reply. Very disappointed.",
        {"sentiment": "negative", "complaint_category": "support_response", "churn_intent": 0},
    ),
    (
        "Overcharged on my last order and still waiting for the money back.",
        {"sentiment": "negative", "complaint_category": "refund_issue", "churn_intent": 0},
    ),
    (
        "They swapped my oat milk for a random brand without asking.",
        {"sentiment": "negative", "complaint_category": "substitution", "churn_intent": 0},
    ),
    (
        "Your app logged me out again and emptied my cart. Deleting it and going elsewhere.",
        {"sentiment": "negative", "complaint_category": "app_or_promo", "churn_intent": 1},
    ),
    (
        "Thanks, the driver was really friendly today!",
        {"sentiment": "positive", "complaint_category": "positive_feedback", "churn_intent": 0},
    ),
]

# JSON schema passed to Ollama's structured-output mode to constrain generation.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": SENTIMENTS},
        "complaint_category": {"type": "string", "enum": CATEGORIES},
        "churn_intent": {"type": "integer", "enum": [0, 1]},
    },
    "required": FEATURE_COLUMNS,
}

DEMO_MESSAGES = [
    "Where is my order?? It was supposed to arrive at 6pm and it's now 8pm.",
    "I ordered 2kg chicken but got 1kg, and no refund was given.",
    "The milk was already expired when it arrived. Disgusting.",
    "Can I change my delivery address for tomorrow's order?",
    "App keeps crashing at checkout, I've tried 5 times.",
    "Honestly this is the third time this month. Cancelling my membership.",
    "Promo code SAVE10 didn't apply, I was charged full price.",
    "Love the fresh veggies, keep it up!",
    "",
    None,
]


def _build_messages(text: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_text, example_label in FEW_SHOT:
        messages.append({"role": "user", "content": example_text})
        messages.append({"role": "assistant", "content": json.dumps(example_label)})
    messages.append({"role": "user", "content": text})
    return messages


def _call_ollama(text: str, model: str, host: str, timeout: int = 120) -> str:
    payload = {
        "model": model,
        "messages": _build_messages(text),
        "format": OUTPUT_SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "seed": 42},
    }
    request = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["message"]["content"]


def validate(raw: str) -> dict | None:
    """Parse and check a model response. Returns None if it does not fit the schema."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    sentiment = str(data.get("sentiment", "")).strip().lower()
    category = str(data.get("complaint_category", "")).strip().lower()
    try:
        churn = int(data.get("churn_intent"))
    except (TypeError, ValueError):
        return None
    if sentiment not in SENTIMENTS or category not in CATEGORIES or churn not in (0, 1):
        return None
    return {"sentiment": sentiment, "complaint_category": category, "churn_intent": churn}


def is_missing(text) -> bool:
    return text is None or (isinstance(text, float) and pd.isna(text)) or not str(text).strip()


def extract_one(text, model: str = MODEL, host: str = OLLAMA_HOST, retries: int = 1) -> dict:
    """Extract features for one message. Never raises on bad model output."""
    if is_missing(text):
        return {"sentiment": NO_MESSAGE_SENTIMENT, "complaint_category": NO_MESSAGE,
                "churn_intent": 0, "llm_status": "skipped"}
    for _ in range(retries + 1):
        result = validate(_call_ollama(str(text).strip(), model, host))
        if result is not None:
            return {**result, "llm_status": "ok"}
    return {"sentiment": UNKNOWN, "complaint_category": UNKNOWN,
            "churn_intent": 0, "llm_status": "invalid"}


def extract_features(
    df: pd.DataFrame,
    cache_path: str | None = None,
    id_col: str = "customer_id",
    text_col: str = "support_message",
    model: str = MODEL,
    host: str = OLLAMA_HOST,
) -> pd.DataFrame:
    """Return one row of text features per customer, resuming from cache_path if given."""
    done = pd.DataFrame()
    if cache_path and os.path.exists(cache_path):
        done = pd.read_csv(cache_path)
    done_ids = set(done[id_col]) if not done.empty else set()

    todo = df.loc[~df[id_col].isin(done_ids), [id_col, text_col]]
    rows = []
    # Identical messages get identical labels (temperature 0), so label each
    # distinct text once and reuse it. Keyed on stripped text.
    seen: dict[str, dict] = {}
    for i, (customer_id, text) in enumerate(todo.itertuples(index=False), start=1):
        key = None if is_missing(text) else str(text).strip()
        if key is None or key not in seen:
            features = extract_one(text, model, host)
            if key is not None:
                seen[key] = features
        else:
            features = seen[key]
        rows.append({id_col: customer_id, **features})
        # Save progress every 50 rows so a long run can be resumed.
        if cache_path and i % 50 == 0:
            _save(done, rows, cache_path, model)
        print(f"\r{i}/{len(todo)} messages labelled", end="", flush=True)
    if len(todo):
        print()

    result = _save(done, rows, cache_path, model) if cache_path else pd.DataFrame(rows)
    return result


def _save(done: pd.DataFrame, rows: list[dict], path: str, model: str) -> pd.DataFrame:
    new = pd.DataFrame(rows)
    if not new.empty:
        new["llm_model"] = model
        new["prompt_version"] = PROMPT_VERSION
    out = pd.concat([done, new], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out.to_csv(path, index=False)
    return out


def _demo(model: str, host: str) -> None:
    demo = pd.DataFrame({
        "customer_id": [f"DEMO{i:03d}" for i in range(1, len(DEMO_MESSAGES) + 1)],
        "support_message": DEMO_MESSAGES,
    })
    features = extract_features(demo, model=model, host=host)
    shown = demo.merge(features, on="customer_id")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(shown.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", nargs="?", help="CSV with customer_id and support_message")
    parser.add_argument("output", nargs="?", default="data/text_features.csv")
    parser.add_argument("--demo", action="store_true", help="Label built-in example messages")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--host", default=OLLAMA_HOST)
    args = parser.parse_args()

    if args.demo:
        _demo(args.model, args.host)
        return
    if not args.input:
        parser.error("input CSV is required unless --demo is used")
    features = extract_features(pd.read_csv(args.input), args.output,
                                model=args.model, host=args.host)
    print(features["llm_status"].value_counts().to_string())
    print(f"Saved {len(features)} rows to {args.output}")


if __name__ == "__main__":
    main()
