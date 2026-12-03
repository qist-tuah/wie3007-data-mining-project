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

## 3 - Customer segment naming
- **Date:** 29 Nov 2026
- **Tool / model:** Claude
- **Purpose:** Name K-Means clusters (k = 4) with business-friendly segment labels
- **Prompt:** You are a retail banking analyst in Malaysia. Below are 4 customer segments from
K-Means clustering of loan customers (medians per segment; amounts in RM).
For each segment, give (1) a short business-friendly name (2–4 words) and
(2) a one-sentence description. Base the names only on the profile values given.
- **Output:** Young Early-Career Homebuyers, Established Senior Homebuyers,
  Prudent Personal Borrowers, Debt-Free Car Buyers
- **Human review / edits:** Loan-purpose terms were removed because the top loan
  purpose covered only 28–37% of customers in three segments (54% in segment 2), so
  the names over-generalised. "Prudent" was replaced because segment 2 has the
  highest debt-to-income ratio and an average default rate.