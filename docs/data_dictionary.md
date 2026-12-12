# Data Dictionary

File: `data/grocery_churn_data.csv`. One row per customer, 1,500 rows, 8 columns.
Produced by `src/generate_data.py` (seed 42). All data is simulated.

**Target population:** customers with at least one order in the last 30 days. Order count,
days since the last order and average basket value are all derived from one simulated 30-day
order history per customer, so they are consistent with each other (no customer has zero orders,
and the last order is always inside the window).

**Prediction point:** the prediction is made at the end of the 30-day window, using only information from inside
that window. Support messages are those sent inside the window, and `churn_30d` describes the 30 days after it.

## Message source of the committed dataset

**Template messages.** The committed CSV was generated without an API key, so every
`support_message` comes from the template generator in `src/generate_data.py`. The LLM
step (`src/genai_messages.py`) is implemented but has not been run for the committed
data. To regenerate with LLM-written messages see the README. Only `support_message`
changes between the two sources; every other column, including `churn_30d`, is identical.

## Columns

| Column | Type | Meaning |
| --- | --- | --- |
| `customer_id` | string | Unique identifier, `C0001` to `C1500`. |
| `orders_last_30d` | integer, 1-18 | Orders placed in the last 30 days. Always at least 1. |
| `days_since_last_order` | integer, 1-30 | Days since the most recent order. Always inside the 30-day window. |
| `avg_basket_value` | float, 29.58-179.64 | Mean value of the customer's orders in the window, in RM (clipped to 15-300). |
| `late_deliveries_last_30d` | integer, 0-4 | Orders delivered late in the last 30 days. Never exceeds `orders_last_30d`. |
| `refunds_last_30d` | integer, 0-5 | Refunds issued in the last 30 days. Never exceeds `orders_last_30d`. |
| `support_message` | string | Free-text message sent to support. Blank when the customer sent none (813 rows, 54.2%). |
| `churn_30d` | integer, 0/1 | Target. 1 means the customer does not order in the next 30 days. |

## How each column was simulated

Two hidden variables are drawn per customer from a standard normal distribution:
`frustration` and `loyalty`. They are not saved in the CSV. They create the realistic
correlations between columns.

- `orders_last_30d`: `1 + Poisson(exp(0.75 + 0.45 * loyalty - 0.25 * frustration))`, clipped to 1-30,
  so every customer has at least one order. Loyal customers order more; frustrated ones order less.
- `late_deliveries_last_30d`: Binomial over the customer's orders with late probability
  `sigmoid(-1.9 + 0.7 * frustration)`.
- `refunds_last_30d`: Binomial over the customer's orders with refund probability
  `sigmoid(-2.6 + 0.5 * frustration + 0.4 * (late > 0))`, so late deliveries raise refunds.
- `days_since_last_order`: the customer's order days are drawn without replacement from days 1 to 30
  (1 = yesterday) with weights `exp(0.9 * frustration * day / 30)`, so frustrated customers tend to have
  their orders earlier in the window. The value is the smallest drawn day, i.e. the most recent order.
- `avg_basket_value`: each order value is log-normal around a customer base of
  `80 * exp(0.10 * loyalty)` RM (sigma 0.30). The column is the mean of that customer's order values,
  clipped to 15-300 and rounded to 2 decimals. Customers with more orders therefore have less
  variable baskets.
- `support_message`: see below.
- `churn_30d`: see below.

## Churn definition

`churn_30d = 1` if the customer places no order in the 30 days after the snapshot. Here the
label is simulated, not observed. For each customer a linear score is computed:

```
score = 0.09 * days_since_last_order - 0.30 * orders_last_30d
      + 0.85 * late_deliveries_last_30d + 1.00 * refunds_last_30d
      - 0.004 * avg_basket_value + 0.70 * frustration + Normal(0, 0.9)
```

The label is a Bernoulli draw with probability `sigmoid(score + intercept)`. The intercept
is calibrated by bisection so the mean probability equals the 28% target. The realised
churn rate in the file is 29.5% (442 of 1,500). Churn therefore rises with
`days_since_last_order`, late deliveries, refunds and frustration, and falls with orders
and basket value. The label is never influenced by `support_message`, and an LLM never sees it.

## How messages link to hidden frustration

1. A customer sends a message with probability
   `sigmoid(-0.6 + 0.55 * frustration + 0.5 * (late > 0) + 0.7 * (refunds > 0))`.
   Frustrated customers, and those with late deliveries or refunds, write more often
   (34.8% of messaging customers churn against 25.0% of the others; 687 customers, 45.8%, sent a message).
2. The complaint category is chosen from the situation. Frustration below -0.7 gives
   positive feedback 60% of the time. Late deliveries boost `late_delivery`, refunds boost
   `refund_issue`, and higher frustration boosts `support_response`.
   Categories: `late_delivery`, `missing_or_wrong_items`, `damaged_or_spoiled`,
   `refund_issue`, `substitution`, `app_or_promo`, `support_response`, `positive_feedback`.
3. Tone follows frustration. With frustration above 0.8, a churn-intent phrase
   ("Not ordering again.", "Thinking of cancelling my account.", and so on) is appended
   60% of the time. With frustration below -0.3, "Thanks for sorting it out." is appended
   40% of the time. Neither applies to `positive_feedback` or `app_or_promo`.

The category and frustration level are not columns in the CSV. Downstream work is expected to
extract sentiment and complaint category from the text itself. With LLM messages, the same
category and a frustration level (low, moderate, high, using the thresholds above) form the
prompt, so the link to the hidden variables is the same.

## AI feature contract

Teammates who extract features from `support_message` should deliver them in this form so the Logistic Regression
comparison (section i of `notebooks/01_eda_logreg.ipynb`) can pick them up without changes:

| Column | Values |
| --- | --- |
| `customer_id` | Join key, as in `data/grocery_churn_data.csv`. One row per customer, all 1,500 customers. |
| `complaint_category` | One of the 8 categories listed above (`late_delivery`, `missing_or_wrong_items`, `damaged_or_spoiled`, `refund_issue`, `substitution`, `app_or_promo`, `support_response`, `positive_feedback`), or `no_message` for customers without a message. |
| `sentiment` | `positive`, `neutral` or `negative`. Customers without a message get `neutral`. |

The two columns are joined to the data on `customer_id` and must be derived from the message text only, never from
`churn_30d` or the numeric columns.

## Limitations of simulated data

- Relationships are built in by construction. Model performance reflects the simulator's
  formulas and will not match real customer behaviour.
- Template messages are repetitive: 131 distinct strings across 687 messages, with numbers
  and ordinals as the only variation. Text models can pick up the category and the
  churn-intent phrases easily, which likely overstates how much real messages help.
- The churn-intent phrases are tied to the simulator's frustration, which also drives
  churn, so text features may look more predictive than they would in practice.
- The data only covers customers who ordered in the last 30 days. Customers who had already lapsed
  are not in the population, so the model answers "will an active customer order again?", not
  "who has already left?". Recency is capped at 30 days by construction.
- Only one snapshot per customer exists, with no time dimension, seasonality, promotions
  or delivery-area effects.
- Message timing is not modelled. A message may be about an event the numeric columns do not
  reflect.
- LLM messages (when generated) are not reproducible by seed alone. Reproducibility comes
  from the committed cache `data/llm_messages.csv`.
