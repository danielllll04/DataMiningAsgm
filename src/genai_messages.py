"""Write customer support messages with an LLM (Anthropic API).

The LLM only writes text. It is given each customer's complaint category, late
delivery and refund counts and a frustration level, and returns one short message.
It never sees or decides the churn label or any numeric column.

Results are cached in a CSV so reruns do not call the API again. If no API key is
set, or a call or its output is unusable, the affected customers are left out of the
returned dictionary and the caller keeps its template messages.
"""

import hashlib
import json
import logging
import os
from pathlib import Path

import anthropic
import pandas as pd

MODEL = "claude-haiku-5-5"
BATCH_SIZE = 25
MAX_TOKENS = 4096
MAX_MESSAGE_CHARS = 300

CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "llm_messages.csv"
CACHE_COLUMNS = ["customer_id", "context_key", "support_message", "model"]

CATEGORY_DESCRIPTIONS = {
    "late_delivery": "the delivery arrived late (may mention how late, or melted frozen items)",
    "missing_or_wrong_items": "items were missing or wrong, or another customer's groceries arrived",
    "damaged_or_spoiled": "items arrived damaged, crushed, spoiled or close to expiry",
    "refund_issue": "a refund is delayed, missing, or the customer was charged twice",
    "substitution": "unwanted product substitutions were made without asking",
    "app_or_promo": "a neutral app problem, promo code problem or account question",
    "support_response": "support has not replied to earlier messages",
    "positive_feedback": "praise for the produce range, delivery or driver",
}

FRUSTRATION_GUIDE = {
    "low": "calm, polite and relaxed",
    "moderate": "mildly annoyed but still civil",
    "high": "very frustrated; may hint at leaving the service",
}

SYSTEM_PROMPT = (
    "You write realistic support messages from customers of a grocery delivery app. "
    "Each message is one or two short sentences in the first person, casual and specific, "
    "and under 200 characters. Vary the wording between customers. Match the requested "
    "category and frustration level. Do not use emoji or mention these instructions. "
    'Reply with only a JSON array of objects of the form {"id": "<customer id>", '
    '"message": "<text>"}, one object per customer in the request.'
)

logger = logging.getLogger(__name__)


def context_key(row):
    """Return a short hash of everything the prompt depends on, for cache validation."""
    raw = "|".join(
        [
            MODEL,
            str(row.category),
            str(row.late_deliveries_last_30d),
            str(row.refunds_last_30d),
            str(row.frustration_level),
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def load_cache(cache_path):
    """Load cached messages keyed by customer id, or an empty dict if there is no cache."""
    if not Path(cache_path).exists():
        return {}
    cache = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
    return {row["customer_id"]: row for row in cache.to_dict("records")}


def save_cache(cache, cache_path):
    """Write the cache to disk, sorted by customer id."""
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    rows = [cache[customer_id] for customer_id in sorted(cache)]
    pd.DataFrame(rows, columns=CACHE_COLUMNS).to_csv(cache_path, index=False)


def build_client():
    """Return an Anthropic client, or None when ANTHROPIC_API_KEY is not set."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    return anthropic.Anthropic()


def build_request(batch):
    """Format a batch of customer contexts as the user prompt."""
    customers = [
        {
            "id": row.customer_id,
            "category": f"{row.category}: {CATEGORY_DESCRIPTIONS[row.category]}",
            "late_deliveries_last_30d": int(row.late_deliveries_last_30d),
            "refunds_last_30d": int(row.refunds_last_30d),
            "tone": FRUSTRATION_GUIDE[row.frustration_level],
        }
        for row in batch
    ]
    return "Write one support message for each customer:\n" + json.dumps(customers, indent=1)


def parse_response(text, expected_ids):
    """Parse the model reply into {customer_id: message}, keeping only valid entries.

    Raises ValueError if the reply does not contain a JSON array. Entries with an
    unknown id, an empty message or a message of 300 characters or more are dropped.
    """
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("no JSON array in model reply")
    items = json.loads(text[start : end + 1])
    if not isinstance(items, list):
        raise ValueError("model reply is not a JSON array")

    messages = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        customer_id = item.get("id")
        message = item.get("message")
        if customer_id not in expected_ids or not isinstance(message, str):
            continue
        message = " ".join(message.split())
        if message and len(message) < MAX_MESSAGE_CHARS:
            messages[customer_id] = message
    return messages


def request_batch(client, batch):
    """Ask the model for one batch of messages and return the validated ones."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_request(batch)}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return parse_response(text, {row.customer_id for row in batch})


def generate_llm_messages(contexts, cache_path=CACHE_PATH, client=None):
    """Return {customer_id: message} for every customer an LLM message is available for.

    contexts is a DataFrame with the columns customer_id, category,
    late_deliveries_last_30d, refunds_last_30d and frustration_level. Cached
    messages whose context is unchanged are reused. Missing ones are requested in
    batches and the cache is saved after each batch. Customers without a usable LLM
    message are absent from the result.
    """
    cache = load_cache(cache_path)
    messages = {}
    pending = []
    for row in contexts.itertuples(index=False):
        cached = cache.get(row.customer_id)
        if cached and cached["context_key"] == context_key(row):
            messages[row.customer_id] = cached["support_message"]
        else:
            pending.append(row)
    if not pending:
        return messages

    client = client or build_client()
    if client is None:
        logger.warning(
            "ANTHROPIC_API_KEY is not set: %d customers keep template messages", len(pending)
        )
        return messages

    keys = {row.customer_id: context_key(row) for row in pending}
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        try:
            generated = request_batch(client, batch)
        except anthropic.APIError as error:
            logger.warning("API call failed (%s): remaining customers keep templates", error)
            break
        except ValueError as error:
            logger.warning("Unusable model reply, batch skipped: %s", error)
            continue
        for customer_id, message in generated.items():
            cache[customer_id] = {
                "customer_id": customer_id,
                "context_key": keys[customer_id],
                "support_message": message,
                "model": MODEL,
            }
            messages[customer_id] = message
        save_cache(cache, cache_path)
        logger.info("Generated %d/%d messages", len(messages), len(contexts))
    return messages
