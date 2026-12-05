"""
Shared evaluation template

Every model uses these functions so all results are measured and saved in
the same way:
  - the same metrics: Accuracy, Precision, Recall, F1, ROC-AUC (+ train accuracy
    to check overfitting), with "default" (1) as the positive class
  - the same output files in models/ that notebook 07 reads for the final comparison:
        models/{tag}_metrics.csv           train_accuracy, accuracy, precision,
                                           recall, f1, roc_auc
        models/{tag}_test_predictions.csv  y_true, y_proba
  - the same figures in figures/: {tag}_confusion_matrix.png, {tag}_roc_curve.png

The metric names and file formats match the ones already saved for the Decision
Tree (dt), Random Forest (rf) and XGBoost (xgb).

Usage in a notebook (inside notebooks/):
    import sys; sys.path.append("..")
    from src.preprocessing import load_train_test, build_preprocessor
    from src.evaluation import evaluate, report, save_outputs

    X_train, X_test, y_train, y_test = load_train_test()
    model = Pipeline([("prep", build_preprocessor()),
                      ("clf", LogisticRegression())]).fit(X_train, y_train)

    metrics = evaluate(model, X_train, y_train, X_test, y_test)
    report(model, X_test, y_test, name="Logistic Regression", tag="lr")
    save_outputs(model, metrics, X_test, y_test, tag="lr", filename="logistic_regression")
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.preprocessing import RANDOM_STATE, ROOT

MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
LABELS = ["No default", "Default"]
METRIC_COLUMNS = ["train_accuracy", "accuracy", "precision", "recall", "f1", "roc_auc"]


def get_cv():
    """The 5-fold stratified CV used by every model for tuning (same as notebooks 03 and 05)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics_from_proba(y_true, y_proba, threshold=0.5) -> dict:
    """Accuracy, Precision, Recall, F1 and ROC-AUC from predicted probabilities.
    A customer is predicted as default when y_proba >= threshold.
    ROC-AUC uses the probabilities, so it does not depend on the threshold."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def evaluate(model, X_tr, y_tr, X_te, y_te, threshold=0.5) -> dict:
    """Evaluate a fitted model on the test set. Returns train_accuracy (to check
    overfitting) plus the five test metrics, in the column order of models/*_metrics.csv."""
    train_pred = (model.predict_proba(X_tr)[:, 1] >= threshold).astype(int)
    out = {"train_accuracy": accuracy_score(y_tr, train_pred)}
    out.update(metrics_from_proba(y_te, model.predict_proba(X_te)[:, 1], threshold))
    return out


def counts(y_true, y_proba, threshold=0.5) -> dict:
    """Defaulters caught and false alarms at a threshold, for the written observations."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(y_proba) >= threshold).astype(int)
    return {"defaulters caught": f"{int(((pred == 1) & (y_true == 1)).sum())} / {int(y_true.sum())}",
            "false alarms": int(((pred == 1) & (y_true == 0)).sum())}


# ---------------------------------------------------------------------------
# Threshold tuning (on the training set only, never on the test set)
# ---------------------------------------------------------------------------
def best_threshold(model, X_train, y_train, cv=None,
                   thresholds=np.round(np.arange(0.10, 0.71, 0.01), 2)):
    """Choose the decision threshold with the highest F1 using out-of-fold
    probabilities on the TRAINING set (same method as notebook 05).
    Returns (best_threshold, curve) where curve has Precision/Recall/F1 per threshold."""
    cv = cv or get_cv()
    oof = cross_val_predict(model, X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=-1)[:, 1]
    curve = pd.DataFrame([{
        "threshold": t,
        "Precision": precision_score(y_train, oof >= t, zero_division=0),
        "Recall": recall_score(y_train, oof >= t, zero_division=0),
        "F1": f1_score(y_train, oof >= t, zero_division=0),
    } for t in thresholds]).set_index("threshold")
    return float(curve["F1"].idxmax()), curve


# ---------------------------------------------------------------------------
# Report and figures
# ---------------------------------------------------------------------------
def report(model, X_te, y_te, name, tag, threshold=0.5, save=True):
    """Print the classification report and draw (and save) the confusion matrix
    and ROC curve: figures/{tag}_confusion_matrix.png and figures/{tag}_roc_curve.png."""
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    print(f"===== {name} (threshold {threshold}) =====")
    print(classification_report(y_te, pred, target_names=LABELS, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=LABELS)
    plt.title(f"{name} - Confusion Matrix")
    if save:
        plt.savefig(FIGURES_DIR / f"{tag}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()

    RocCurveDisplay.from_predictions(y_te, proba, name=name)
    plt.plot([0, 1], [0, 1], "k:", label="Chance (AUC = 0.5)")
    plt.legend(loc="lower right")
    plt.title(f"{name} - ROC Curve")
    if save:
        plt.savefig(FIGURES_DIR / f"{tag}_roc_curve.png", dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Save and load outputs for the final comparison (notebook 07)
# ---------------------------------------------------------------------------
def save_outputs(model, metrics, X_te, y_te, tag, filename):
    """Save the fitted model, its metrics (at the 0.5 threshold, so all models are
    comparable) and its test-set probabilities (so notebook 07 can apply any threshold)."""
    joblib.dump(model, MODELS_DIR / f"{filename}.joblib")
    pd.DataFrame([metrics])[METRIC_COLUMNS].round(4).to_csv(
        MODELS_DIR / f"{tag}_metrics.csv", index=False)
    pd.DataFrame({"y_true": np.asarray(y_te),
                  "y_proba": model.predict_proba(X_te)[:, 1]}).to_csv(
        MODELS_DIR / f"{tag}_test_predictions.csv", index=False)
    print(f"Saved models/{filename}.joblib, models/{tag}_metrics.csv "
          f"and models/{tag}_test_predictions.csv")


def load_predictions(tag) -> pd.DataFrame:
    """Load models/{tag}_test_predictions.csv (columns y_true, y_proba)."""
    return pd.read_csv(MODELS_DIR / f"{tag}_test_predictions.csv")
