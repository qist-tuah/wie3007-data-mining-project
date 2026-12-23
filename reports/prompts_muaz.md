# AI Usage Log – Dataset Simulation (Muaz Zikry)

## Prompt 1 – Loan dataset generation
- **Date:** 22-23 Nov 2026
- **Tool / model:** Claude Sonnet 5.5
- **Purpose:** Generate synthetic bank loan records (100 per batch)
- **Prompt:**

```
Generate 100 realistic synthetic bank loan customer records as CSV (no markdown, header row only once).
Columns: customer_id (start at C{START}), age (21-65), annual_income (RM, 24000-300000),
loan_amount (RM, 5000-500000), loan_term_months (12-360), credit_score (300-850),
existing_debts (RM, 0-200000), employment_years (0-40),
employment_type (Salaried/Self-employed/Contract/Unemployed),
region (Klang Valley/Penang/Johor/Sabah/Sarawak/Other),
loan_purpose (Home/Car/Education/Business/Personal),
customer_feedback (1-3 sentences in the customer's own voice about their finances or the loan, varied tone and wording),
default (0 or 1).
Rules: about 22% of rows have default=1. Default should be more likely with low credit_score,
high existing_debts relative to income, short employment_years, or unemployed/contract status,
but not perfectly predictable. Feedback tone should loosely (not strictly) match financial stress.
Values must be varied and realistic, with no repeated feedback sentences.
```

- **Notes:** - **Notes:** Used for all 12 batches (C0001–C1200). Only {START} changed, increasing by 100 each batch (0001, 0101, … 1101). Each response was saved as data/raw/batches/batch_NN.csv and merged in notebooks/01_dataset_simulation.ipynb. [Add one sentence on how the feedback text was produced, e.g. generated directly by the model, or by a script with sentence templates as in batch 1.]

## Prompt 2 – Decision Tree baseline notebook
- **Date:** 3 Dec 2026
- **Tool / model:** Claude Sonnet 5.5
- **Purpose:** Plan and scaffold `03_decision_tree.ipynb` using the team's shared preprocessing pipeline
- **Prompt (condensed):**

```
Member 2 has finished the shared preprocessing and train/test split. It is my turn to build
the mandatory Decision Tree baseline with evaluation metrics. [Pasted src/preprocessing.py
and the first rows of train.csv.] How do I load the shared split and build the model?
```

- **Notes:** Claude suggested the notebook structure (untuned baseline, GridSearchCV tuning, evaluation, interpretation, saving outputs) and code cells that use `load_train_test()` and `build_preprocessor()`. I ran the notebook myself, produced all results and figures, and checked the outputs. Claude then helped interpret my results and draft the conclusion paragraph.

## Prompt 3 – Report sections and metric explanations
- **Date:** 3 Dec and 22 Dec 2026
- **Tool / model:** Claude Sonnet 5.5
- **Purpose:** Understand the evaluation metrics and draft my report sections
- **Prompt (condensed):**

```
 I don't understand the metrics that well, explain. [Pasted my Decision Tree results.]


- **Notes:** Claude explained Accuracy, Precision, Recall, F1 and ROC-AUC using my results, and drafted the Objectives, Dataset Details, Decision Tree and disclosure text. I supplied the facts (dataset size, tool used, results), checked the numbers against my notebook outputs, and edited the wording before it went into the shared report.