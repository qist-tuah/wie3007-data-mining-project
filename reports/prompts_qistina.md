# AI Usage Log - Ensemble Models and Interpretation (Qistina)

## 1 - LLM-assisted interpretation of the results
- **Date:** 11 Dec 2026
- **Tool / model:** Claude (claude.ai), used in a separate new chat that contained only the prompt below
- **Purpose:** Summarise the model results and feature importance for a non-technical audience, and suggest business recommendations and limitations
- **Input:** The prompt is built automatically in notebook 05 (section 11.3) from the saved results, so it only contains numbers the models actually produced: the test-set comparison of the Decision Tree, Random Forest and XGBoost, the threshold analysis and the XGBoost SHAP feature importance
- **Prompt:**

```
You are a credit risk analyst at a Malaysian retail bank. Explain the results below
to a non-technical bank manager.

Context: three models predict whether a loan customer will default (1) or not (0). The data is
synthetic: 1,200 customers, about 22% defaulters, tested on 240 unseen customers (53 defaulters).
Features include financial variables (credit score, income, debts, debt-to-income ratio) and two
features extracted by an AI language model from each customer's written feedback: sentiment
(negative / neutral / positive) and risk_category (Low / Medium / High).

1. Test-set results at the default 0.5 decision threshold:
                          train_accuracy  accuracy  precision  recall     f1  roc_auc
Decision Tree (baseline)           0.729     0.708      0.416   0.792  0.546    0.782
Random Forest                      0.924     0.800      0.549   0.528  0.538    0.838
XGBoost                            0.855     0.821      0.750   0.283  0.411    0.855

2. Effect of a lower decision threshold (chosen on the training data):
                                  accuracy  precision  recall     f1 defaulters caught  false alarms
model         threshold                                                                             
Random Forest 0.50 (default)         0.800      0.549   0.528  0.538           28 / 53            23
              0.43 (tuned on CV)     0.800      0.536   0.698  0.607           37 / 53            32
XGBoost       0.50 (default)         0.821      0.750   0.283  0.411           15 / 53             5
              0.24 (tuned on CV)     0.812      0.556   0.755  0.640           40 / 53            32

3. XGBoost SHAP feature importance (higher = more influence on predictions):
                  Mean |SHAP|
sentiment               0.366
credit_score            0.251
debt_to_income          0.228
risk_category           0.177
existing_debts          0.087
annual_income           0.065
loan_to_income          0.053
age                     0.042
employment_years        0.037
region                  0.026
SHAP directions: negative sentiment, low credit score, high debt-to-income, a High risk category,
more existing debt, lower income and fewer years in employment all increase predicted default risk.

Please give:
(a) a 5-7 bullet summary of what the results mean,
(b) 3 practical business recommendations for the bank,
(c) 2-3 limitations the manager should be aware of.
Use only the numbers given above and do not invent any. Note that the feedback text was
generated to reflect financial stress, so the text-based features may look stronger here
than they would with real customer data.
```

- **Output:**

> (a) What the results mean
>
> * XGBoost is our strongest model overall. It's the best of the three at sorting customers from lower to higher risk, with an ROC-AUC of 0.855 against 0.838 for Random Forest and 0.782 for the Decision Tree.
> * Don't be fooled by high accuracy. Only about 22% of customers default, so a model that just said "everyone will pay" would still be right about 78% of the time. XGBoost hits 82.1% accuracy, which sounds great, but at its default setting it only catches 15 of the 53 people who actually defaulted. It's very careful (just 5 false alarms), but it lets most bad loans slip through.
> * The simple Decision Tree is the opposite. It catches a lot of defaulters (79%), but fewer than half the customers it flags actually default. It raises the alarm too often to be practical.
> * A small setting change makes a big difference. When we lower XGBoost's cut-off from 0.50 to 0.24, it goes from catching 15 defaulters to 40 out of 53. The trade-off is more false alarms (5 up to 32), but overall accuracy hardly changes. Random Forest improves too (28 to 37), just not as much.
> * With that adjustment, XGBoost gives the best balance. It catches the most defaulters for a reasonable number of false alarms.
> * Random Forest looks a bit too good on its training data. It scores 92.4% there but 80.0% on new customers. That usually means it has memorised some patterns that don't hold up in real life.
> * What drives the predictions? Customer sentiment comes first, then credit score, debt-to-income and the AI-assigned risk category. The patterns make sense: unhappy or stressed feedback, a weak credit score, heavy debt relative to income and a "High" risk label all point towards default.
>
> (b) What I'd recommend
>
> 1. Use the adjusted XGBoost model as an early-warning system, not an automatic "no". Let it flag customers for a credit officer to look at, or for closer monitoring or a restructuring conversation. That way a false alarm just costs some review time, not a good customer.
> 2. Set the cut-off based on what each mistake costs us. If missing a defaulter hurts far more than reviewing a customer who turns out fine, the lower cut-off makes sense. If the team can't handle many reviews, we can raise it a little.
> 3. Test it on real customers before going live. Run it quietly alongside our current process for a while and compare its flags with what actually happens. If we use customer feedback this way, we need proper consent and PDPA compliance.
>
> (c) What to keep in mind
>
> * This is practice data, not real data. The customer feedback was written to sound financially stressed, which is probably why sentiment looks like the strongest predictor. Real feedback is messier and often has nothing to do with money, so expect the results to be weaker on actual customers.
> * The test group is small. With only 53 defaulters, a difference of a few customers between models could simply be luck.
> * The model shows links, not causes, and we need a fairness check. Negative feedback goes along with default, but it doesn't cause it. The model also uses age and region, so we should check it treats customers fairly and that we can explain its decisions to regulators and customers.

- **Human review / edits:**
  - All numbers in the response were checked against notebook 05 and are correct; none were invented.
  - Corrected: "XGBoost catches the most defaulters" is only true among the threshold-tuned ensembles. The Decision Tree catches more (42 of 53) but with 59 false alarms; XGBoost's advantage is the best F1 (0.640).
  - Corrected: "Random Forest has memorised patterns" is overstated. Its train/test gap (0.924 vs 0.800) is typical for a Random Forest, was narrowed by tuning, and its test ROC-AUC of 0.838 shows it generalises well.
  - The recommendations and limitations were kept. The PDPA and fairness points go beyond the results but are relevant for deploying a credit model.
  - The corrected interpretation is used in the conclusion of notebook 05 and in the final report.

## 2 - Coding and writing assistance
- **Dates:** 3-11 Dec 2026
- **Tool / model:** Claude Opus 5.5
- **Purpose:** Write the draft code for notebook 05, help debug it, and draft the observation text
- **Human review / edits:** Claude wrote the draft code. I removed the parts I thought were not necessary, changed some of the code, ran every cell myself and checked the outputs. The observations were checked against the results from my own run.


## 3 - Report writing assistance
- **Dates:** 20-26 Dec 2026
- **Tool / model:** Claude Opus 5.5
- **Purpose:** Help draft and edit my report sections (5.4 Random Forest and XGBoost, 6.3 Feature Importance and Model Interpretation, 6.4 LLM-Supported Insights, 7.0 Business Insights, 8.0 Conclusion and 10.0 GitHub Contribution Summary), and draft the README and requirements.txt
- **Input:** The results from notebooks 05 and 07, the saved comparison tables in `models/`, and the commit and Pull Request history of the repository
- **Human review / edits:** I checked every number against notebooks 05 and 07 and edited the wording to match our results. I also checked the commit and PR counts in Table 7 against GitHub.
