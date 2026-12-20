# AI Usage Log - Evaluation Template, MLP and Model Comparison (Aliff)

## 1 - Coding and writing assistance
- **Date:** 3–18 Dec 2026
- **Tool / model:** Claude (claude.ai)
- **Purpose:** Help write the shared evaluation template (`src/evaluation.py`) and the comparison notebook (`notebooks/07_evaluation_comparison.ipynb`),
  including drafts of the written observations. Claude also found why `models/xgboost.joblib`
  could not be loaded on Windows (the pickled model stores its random number generator state in an
  operating-system-specific format) and created the portable copy `models/xgboost_model.json`
- **Input:** The project brief, the team's repository (shared preprocessing pipeline and the other
  members' notebooks and saved results)

## 2 - LLM-assisted summary of the model comparison
- **Date:** 18 Dec 2026
- **Tool / model:** Claude Opus 5.5 (claude.ai), in the same chat used for the coding work (entry 1), so the model had also seen the notebooks, not only the prompt
- **Purpose:** Summarise the comparison of all five models in plain language for the report, and
  recommend a model
- **Input:** The prompt is built automatically in notebook 07 (section 11) from the result tables,
  so it only contains numbers the models actually produced: results at the 0.5 threshold, results at
  each model's tuned threshold, ROC-AUC bootstrap confidence intervals and the top features of each
  model
- **Prompt:**

```
You are helping a university data mining group write up the results of a loan default
prediction project. Five models were trained on the same 960 customers and tested on the same
240 customers (53 defaulters, 22%). Summarise the results below in plain language for a report.

Rules: use only the numbers given; say clearly when a difference between models is within the
bootstrap confidence interval (not a real difference); explain the trade-off between catching
defaulters (recall) and false alarms (precision) in banking terms; recommend one model and justify it;
keep it under 250 words.

1) Test results at the default 0.5 threshold:
                     train_accuracy  accuracy  precision  recall     f1  roc_auc defaulters caught  false alarms
model                                                                                                           
MLP                           0.849     0.838      0.694   0.472  0.562    0.866           25 / 53            11
Logistic Regression           0.757     0.754      0.467   0.811  0.593    0.864           43 / 53            49
XGBoost                       0.855     0.821      0.750   0.283  0.411    0.855           15 / 53             5
Random Forest                 0.924     0.800      0.549   0.528  0.538    0.838           28 / 53            23
Decision Tree                 0.729     0.708      0.416   0.792  0.545    0.782           42 / 53            59

2) Test results at each model's threshold tuned on training-set cross-validation (best F1):
                     threshold  precision  recall     f1 defaulters caught  false alarms
model                                                                                   
Logistic Regression       0.61      0.594   0.717  0.650           38 / 53            26
MLP                       0.34      0.603   0.660  0.631           35 / 53            23
XGBoost                   0.26      0.565   0.660  0.609           35 / 53            27
Random Forest             0.43      0.536   0.698  0.607           37 / 53            32
Decision Tree             0.63      0.545   0.453  0.495           24 / 53            20

3) ROC-AUC with 95% bootstrap confidence intervals and paired difference from the best model:
                     ROC-AUC  95% CI low  95% CI high  diff vs MLP  diff CI low  diff CI high
MLP                    0.866       0.811        0.917        0.000        0.000         0.000
Logistic Regression    0.864       0.808        0.916       -0.002       -0.011         0.007
XGBoost                0.855       0.799        0.907       -0.012       -0.037         0.014
Random Forest          0.838       0.776        0.894       -0.029       -0.059         0.000
Decision Tree          0.782       0.710        0.848       -0.084       -0.134        -0.040

4) Top 3 features of each model by permutation importance (drop in ROC-AUC):
Decision Tree: sentiment, credit_score, annual_income
Logistic Regression: debt_to_income, credit_score, sentiment
Random Forest: credit_score, sentiment, risk_category
XGBoost: sentiment, credit_score, risk_category
MLP: debt_to_income, credit_score, sentiment
```

- **Output:**

```
All five models were tested on the same 240 customers, 53 of whom defaulted. Three of them rank customers by risk about equally well: the MLP (ROC-AUC 0.866), Logistic Regression (0.864) and XGBoost (0.855). The gaps between them sit inside the bootstrap confidence intervals, so this test set cannot really tell them apart. Random Forest (0.838) is a little behind, and the Decision Tree (0.782) is clearly the weakest: its difference from the MLP (-0.134 to -0.040) never reaches zero.

At the default 0.5 threshold the models behave very differently. XGBoost raises only 5 false alarms but lets 38 of the 53 defaulters through, while Logistic Regression catches 43 defaulters at the cost of 49 false alarms. For a bank, a missed defaulter is usually a real loss, whereas a false alarm only means a manual review or a declined application, so catching defaulters (recall) matters more than avoiding every false alarm (precision).

Once each model's threshold is tuned on the training data, the four stronger models end up close together, catching 35 to 38 defaulters with 23 to 32 false alarms. Logistic Regression has the best F1 (0.650: 38 caught, 26 false alarms).

My recommendation is Logistic Regression at a threshold of 0.61. It ranks customers as well as the best model, has the best tuned F1, barely overfits (train accuracy 0.757 vs test 0.754), and its coefficients make each decision easy to explain. Credit score and sentiment appear in every model's top three features.
```

- **Human review / edits:** All numbers checked against the tables in notebook 07 (sections 5, 8, 9);
  all correct. Output kept as written. Qualified three points in notebook 07 section 11.2: the F1 lead of
  Logistic Regression is within the bootstrap interval (the prompt did not include F1 intervals); the
  "missed defaulter costs more than a false alarm" argument is an assumption, not measured; and
  "easy to explain" was not tested in this project
