"""Simulate grocery delivery customer records for 30-day churn prediction.

Target population: customers with at least one order in the last 30 days.
Order count, days since last order and average basket value are all derived
from one simulated 30-day order history per customer, so they stay consistent.

Columns
-------
customer_id               Unique customer identifier
orders_last_30d           Number of orders placed in the last 30 days
days_since_last_order     Days since the most recent order
avg_basket_value          Average basket value per order (RM)
late_deliveries_last_30d  Orders delivered late in the last 30 days
refunds_last_30d          Refunds issued in the last 30 days
support_message           Free-text message sent to support (blank if none)
churn_30d                 1 if the customer does not order in the next 30 days

Usage
-----
    python src/generate_data.py          # template messages, fully deterministic
    python src/generate_data.py --llm    # LLM messages (needs ANTHROPIC_API_KEY)

The simulation fixes every numeric column and the churn label. The message source
only changes the wording of support_message.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 1500
TARGET_CHURN_RATE = 0.28
WINDOW_DAYS = 30

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "grocery_churn_data.csv"

TEMPLATES = {
    "late_delivery": [
        "Driver was {n} mins late and my frozen items were melted.",
        "Delivery arrived way past the slot I chose.",
        "Late again. This is the {ordinal} time this month.",
        "Order came {n} minutes after the estimated time.",
    ],
    "missing_or_wrong_items": [
        "Wrong items again, I ordered something completely different.",
        "Item missing from my bag, please check.",
        "Received someone else's groceries in my delivery.",
    ],
    "damaged_or_spoiled": [
        "Eggs were cracked and the milk was already near expiry.",
        "Vegetables arrived wilted and some fruit was spoiled.",
        "Packaging was damaged and the items were crushed.",
    ],
    "refund_issue": [
        "Asked for a refund last week and I am still waiting.",
        "Refund took two weeks to appear, very slow.",
        "I was charged twice and nobody has refunded me yet.",
    ],
    "substitution": [
        "Substitutions were terrible, I did not ask for these brands.",
        "Please stop replacing my items without asking me first.",
    ],
    "app_or_promo": [
        "Promo code did not apply at checkout.",
        "The app crashed while I was paying.",
        "How do I change my delivery address?",
    ],
    "support_response": [
        "Support never replied to my earlier message.",
        "I have contacted you three times and got no answer.",
    ],
    "positive_feedback": [
        "Love the fresh produce range, thanks!",
        "Great service, delivery was early!",
        "Driver was very friendly, thank you.",
    ],
}

CHURN_INTENT = [
    " I am switching to another app if this keeps happening.",
    " Not ordering again.",
    " Very disappointed.",
    " Thinking of cancelling my account.",
]

ORDINALS = ["second", "third", "fourth"]


def sigmoid(x):
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


def build_message(rng, category, frustration):
    """Return a template message for a category, with tone driven by frustration."""
    template = rng.choice(TEMPLATES[category])
    text = template.format(n=int(rng.integers(25, 90)), ordinal=rng.choice(ORDINALS))
    if category not in ("positive_feedback", "app_or_promo") and frustration > 0.8 and rng.random() < 0.6:
        text += rng.choice(CHURN_INTENT)
    elif category not in ("positive_feedback", "app_or_promo") and frustration < -0.3 and rng.random() < 0.4:
        text += " Thanks for sorting it out."
    return text


def choose_category(rng, late, refunds, frustration):
    """Pick the complaint category of a message from the customer's situation."""
    if frustration < -0.7 and rng.random() < 0.6:
        return "positive_feedback"
    weights = {
        "late_delivery": 0.5 + 2.0 * (late > 0),
        "missing_or_wrong_items": 0.7,
        "damaged_or_spoiled": 0.6,
        "refund_issue": 0.4 + 2.0 * (refunds > 0),
        "substitution": 0.5,
        "app_or_promo": 0.9,
        "support_response": 0.3 + 0.5 * max(frustration, 0),
        "positive_feedback": 0.4,
    }
    names = list(weights)
    probs = np.array([weights[k] for k in names])
    probs = probs / probs.sum()
    return str(rng.choice(names, p=probs))


def calibrate_intercept(linear_part, target_rate):
    """Find the intercept that gives a mean predicted probability equal to target_rate."""
    low, high = -15.0, 15.0
    for _ in range(60):
        mid = (low + high) / 2
        if sigmoid(linear_part + mid).mean() > target_rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def simulate_order_history(rng, orders, frustration, loyalty):
    """Simulate each customer's orders inside the 30-day window.

    Returns days_since_last_order and avg_basket_value, both derived from the
    same set of simulated orders. Frustrated customers tend to have their
    orders earlier in the window (more recently disengaged).
    """
    n = len(orders)
    days = np.arange(1, WINDOW_DAYS + 1)
    days_since = np.zeros(n, dtype=int)
    avg_basket = np.zeros(n)
    base_basket = 80.0 * np.exp(0.10 * loyalty)

    for i in range(n):
        weights = np.exp(0.9 * frustration[i] * days / WINDOW_DAYS)
        weights = weights / weights.sum()
        order_days = rng.choice(days, size=orders[i], replace=False, p=weights)
        days_since[i] = order_days.min()
        order_values = rng.lognormal(np.log(base_basket[i]), 0.30, orders[i])
        avg_basket[i] = order_values.mean()

    return days_since, np.round(np.clip(avg_basket, 15, 300), 2)


def frustration_level(frustration):
    """Bucket hidden frustration using the thresholds that drive template tone."""
    if frustration > 0.8:
        return "high"
    if frustration < -0.3:
        return "low"
    return "moderate"


def generate(n=N_CUSTOMERS, seed=SEED):
    """Simulate n customers with a seeded generator.

    Returns the customer DataFrame (with template messages) and a DataFrame holding
    the situation behind each message, which the LLM message writer uses as its prompt.
    """
    rng = np.random.default_rng(seed)

    frustration = rng.normal(0, 1, n)
    loyalty = rng.normal(0, 1, n)

    extra_orders = rng.poisson(np.exp(0.75 + 0.45 * loyalty - 0.25 * frustration))
    orders = np.clip(1 + extra_orders, 1, WINDOW_DAYS)

    days_since, basket = simulate_order_history(rng, orders, frustration, loyalty)

    late = rng.binomial(orders, sigmoid(-1.9 + 0.7 * frustration))
    refund_p = sigmoid(-2.6 + 0.5 * frustration + 0.4 * (late > 0))
    refunds = np.minimum(rng.binomial(orders, refund_p), orders)

    linear = (
        0.09 * days_since
        - 0.30 * orders
        + 0.85 * late
        + 1.00 * refunds
        - 0.004 * basket
        + 0.70 * frustration
        + rng.normal(0, 0.9, n)
    )
    intercept = calibrate_intercept(linear, TARGET_CHURN_RATE)
    churn = (rng.random(n) < sigmoid(linear + intercept)).astype(int)

    msg_p = sigmoid(-0.6 + 0.55 * frustration + 0.5 * (late > 0) + 0.7 * (refunds > 0))
    has_message = rng.random(n) < msg_p

    customer_ids = [f"C{i + 1:04d}" for i in range(n)]
    messages = []
    contexts = []
    for i in range(n):
        if has_message[i]:
            category = choose_category(rng, late[i], refunds[i], frustration[i])
            messages.append(build_message(rng, category, frustration[i]))
            contexts.append(
                {
                    "customer_id": customer_ids[i],
                    "category": category,
                    "late_deliveries_last_30d": int(late[i]),
                    "refunds_last_30d": int(refunds[i]),
                    "frustration_level": frustration_level(frustration[i]),
                }
            )
        else:
            messages.append("")

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "orders_last_30d": orders,
            "days_since_last_order": days_since,
            "avg_basket_value": basket,
            "late_deliveries_last_30d": late,
            "refunds_last_30d": refunds,
            "support_message": messages,
            "churn_30d": churn,
        }
    )
    validate(df)
    return df, pd.DataFrame(contexts)


def apply_llm_messages(df, llm_messages):
    """Replace template messages with LLM messages where one is available."""
    df = df.copy()
    df["support_message"] = [
        llm_messages.get(customer_id, text)
        for customer_id, text in zip(df["customer_id"], df["support_message"])
    ]
    return df


def validate(df):
    """Check that the simulated records are internally consistent."""
    assert (df["orders_last_30d"] >= 1).all(), "customer with no order in window"
    assert df["days_since_last_order"].between(1, WINDOW_DAYS).all(), "recency outside window"
    assert (df["late_deliveries_last_30d"] <= df["orders_last_30d"]).all()
    assert (df["refunds_last_30d"] <= df["orders_last_30d"]).all()
    assert (df["avg_basket_value"] > 0).all()
    assert df["customer_id"].is_unique


def main():
    """Generate the dataset and write it to OUTPUT_PATH."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--llm",
        action="store_true",
        help="write support messages with the LLM (falls back to templates on failure)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df, contexts = generate()
    source = "templates"
    if args.llm:
        from genai_messages import generate_llm_messages

        llm_messages = generate_llm_messages(contexts)
        df = apply_llm_messages(df, llm_messages)
        if len(llm_messages) == len(contexts):
            source = "llm"
        elif llm_messages:
            source = f"mixed ({len(llm_messages)} of {len(contexts)} messages from the LLM)"

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH} (message source: {source})")


if __name__ == "__main__":
    main()
