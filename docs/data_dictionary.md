# Data Dictionary

File: `data/grocery_churn_data.csv`. One row per customer, 1,500 rows, 8 columns.
Produced by `src/generate_data.py` (seed 42). All data is simulated.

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
| `orders_last_30d` | integer, 0-15 | Orders placed in the last 30 days. |
| `days_since_last_order` | integer, 1-90 | Days since the most recent order, capped at 90. |
| `avg_basket_value` | float, 15.00-300.00 | Average basket value per order, in RM. |
| `late_deliveries_last_30d` | integer, 0-4 | Orders delivered late in the last 30 days. Never exceeds `orders_last_30d`. |
| `refunds_last_30d` | integer, 0-3 | Refunds issued in the last 30 days. Never exceeds `orders_last_30d`. |
| `support_message` | string | Free-text message sent to support. Blank when the customer sent none (about 58% of rows). |
| `churn_30d` | integer, 0/1 | Target. 1 means the customer does not order in the next 30 days. |

## How each column was simulated

Two hidden variables are drawn per customer from a standard normal distribution:
`frustration` and `loyalty`. They are not saved in the CSV. They create the realistic
correlations between columns.

- `orders_last_30d`: Poisson with rate `exp(1.0 + 0.45 * loyalty - 0.25 * frustration)`, clipped to 0-15.
  Loyal customers order more; frustrated ones order less.
- `late_deliveries_last_30d`: Binomial over the customer's orders with late probability
  `sigmoid(-1.9 + 0.7 * frustration)`.
- `refunds_last_30d`: Binomial over the customer's orders with refund probability
  `sigmoid(-2.6 + 0.5 * frustration + 0.4 * (late > 0))`, so late deliveries raise refunds.
- `days_since_last_order`: `1 + Exponential(30 / (orders + 1))` for customers with orders,
  and `31 + Exponential(20)` for customers with none. Rounded and clipped to 1-90.
- `avg_basket_value`: Log-normal centred on RM 80 (sigma 0.35) plus `8 * loyalty`, clipped
  to 15-300 and rounded to 2 decimals.
- `support_message`: see below.
- `churn_30d`: see below.

## Churn definition

`churn_30d = 1` if the customer places no order in the 30 days after the snapshot. Here the
label is simulated, not observed. For each customer a linear score is computed:

```
score = 0.06 * days_since_last_order - 0.30 * orders_last_30d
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
   (34% of messaging customers churn against 26% of the others).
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

## Limitations of simulated data

- Relationships are built in by construction. Model performance reflects the simulator's
  formulas and will not match real customer behaviour.
- Template messages are repetitive: 132 distinct strings across 624 messages, with numbers
  and ordinals as the only variation. Text models can pick up the category and the
  churn-intent phrases easily, which likely overstates how much real messages help.
- The churn-intent phrases are tied to the simulator's frustration, which also drives
  churn, so text features may look more predictive than they would in practice.
- Columns are not fully consistent. 162 customers have zero orders but still have a basket
  value, and 61 customers have orders in the last 30 days but a last order more than 30
  days ago. Treat `avg_basket_value` for zero-order customers with care.
- Only one snapshot per customer exists, with no time dimension, seasonality, promotions
  or delivery-area effects.
- `days_since_last_order` is capped at 90, which creates a spike at 90 (17 customers).
- Message timing is not modelled. A message may be about an event the numeric columns do not
  reflect.
- LLM messages (when generated) are not reproducible by seed alone. Reproducibility comes
  from the committed cache `data/llm_messages.csv`.
