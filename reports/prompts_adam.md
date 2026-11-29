# AI Usage Log - LLM Feature Engineering (Adam Harith)

## 1 - Sentiment extraction
- **Date:** 28 Nov 2026
- **Tool / model:** cardiffnlp/twitter-roberta-base-sentiment-latest (Hugging Face, run locally)
- **Purpose:** Classify customer_feedback into negative / neutral / positive
- **Input:** customer_feedback text only (default column not used)

## 2 - Risk categorisation (zero-shot)
- **Date:** 29 Nov 2026
- **Tool / model:** facebook/bart-large-mnli (Hugging Face, run locally)
- **Purpose:** Assign Low / Medium / High risk from customer_feedback
- **Hypothesis template:** "This customer is {}."
- **Candidate labels:** "financially stable and comfortable" > Low,
  "somewhat stretched but still managing" > Medium,
  "struggling financially and having difficulty paying" > High