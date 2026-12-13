# AI Usage Disclosure

This file records how generative AI was used in the data simulation part of the project and
feeds the AI usage section of the final report.

## 1. LLM-written support messages (data generation)

- **Tool:** the Anthropic API through the `anthropic` Python package, model
  `claude-haiku-5-5`. The code is in `src/genai_messages.py`.
- **Purpose:** to write realistic, varied `support_message` text in place of the fixed
  template sentences.
- **Inputs to the LLM:** for each customer with a message, only the complaint category, the
  late delivery and refund counts, and a frustration level (low, moderate or high). Customers
  are sent in batches of 25 and the model returns a JSON array of messages.
- **What the LLM does not do:** it never sees or decides `churn_30d` or any numeric
  column. These come only from the seeded simulation in `src/generate_data.py`.
- **Controls:** the API key is read from the `ANTHROPIC_API_KEY` environment variable and is
  never stored or printed. Each message is validated (non-empty, under 300 characters).
  Results are cached in `data/llm_messages.csv`, so reruns are free and the dataset can be
  reproduced from the cache. If the key is missing or a call or its output is unusable,
  the affected customers keep their template message.
- **Status of the committed dataset:** it uses template messages. The LLM step was not run
  because no API key was available when the data was built. See the README for the command
  to regenerate it with LLM messages. If the dataset is regenerated with the LLM, update this
  section and the message source in `docs/data_dictionary.md`.

## 2. Claude Code (code assistance)

Claude Code (Anthropic's coding assistant) helped write and organise the repository
code: restructuring `generate_data.py`, writing `genai_messages.py` with its caching, validation
and fallback logic, and drafting the README and these documents. It tested the fallback and
caching behaviour with a mocked client, and confirmed that the template data reproduces
byte for byte across runs. The starting point was a template-based generator and its output
(seed 42, 1,500 rows) that was provided to the assistant. A later revision of the simulation
(one shared 30-day order history per customer) was supplied by the team and merged into the
refactored script by the assistant, which confirmed the output is byte-identical to the supplied file.

## 3. Human responsibility

The project member reviews and takes responsibility for all code, data and text committed
under their name. AI output is treated as a draft and checked before use.
