"""
Shared preprocessing pipeline

Every model MUST use this file so that all results are comparable:
  - same input features
  - same train/test split (80/20, stratified, random_state=42)
  - same encoding and scaling (fitted on the training set only)

Usage in a notebook (inside notebooks/):
    import sys; sys.path.append("..")
    from src.preprocessing import load_train_test, build_preprocessor

    X_train, X_test, y_train, y_test = load_train_test()
    model = Pipeline([("prep", build_preprocessor()),
                      ("clf", LogisticRegression())])
    model.fit(X_train, y_train)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "loan_data_features.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

TARGET = "default"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
# Right-skewed numeric features: log-transformed, then scaled
SKEWED_NUM = ["annual_income", "loan_amount", "loan_term_months",
              "existing_debts", "employment_years",
              "debt_to_income", "loan_to_income"]
# Roughly symmetric numeric features: scaled only
OTHER_NUM = ["age", "credit_score"]
# Ordered categories from the LLM features: encoded as 0, 1, 2
ORDINAL = ["sentiment", "risk_category"]
ORDINAL_ORDER = [["negative", "neutral", "positive"],
                 ["Low", "Medium", "High"]]
# Unordered categories: one-hot encoded
NOMINAL = ["employment_type", "region", "loan_purpose", "customer_segment"]

FEATURES = SKEWED_NUM + OTHER_NUM + ORDINAL + NOMINAL
# Not used as model inputs: customer_id (identifier), customer_feedback (raw text,
# already summarised by the LLM features), feedback_words, segment_id (duplicate of
# customer_segment), sentiment_score / risk_confidence (model confidence values).


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered ratio features if they are not already present."""
    df = df.copy()
    df["debt_to_income"] = df["existing_debts"] / df["annual_income"]
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
    return df


def make_split(path=FEATURES_PATH) -> None:
    """Create the fixed train/test split ONCE and save it to CSV.
    Only Member 2 needs to run this. Everyone else uses load_train_test()."""
    df = add_ratio_features(pd.read_csv(path))
    train, test = train_test_split(df, test_size=TEST_SIZE,
                                   stratify=df[TARGET],
                                   random_state=RANDOM_STATE)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f"Saved train {train.shape} and test {test.shape}")
    print(f"Default rate - train: {train[TARGET].mean():.3f}, "
          f"test: {test[TARGET].mean():.3f}")


def load_train_test():
    """Load the shared train/test split. Returns X_train, X_test, y_train, y_test."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return (train[FEATURES], test[FEATURES], train[TARGET], test[TARGET])


def build_preprocessor() -> ColumnTransformer:
    """Return an UNFITTED preprocessor. Put it inside a Pipeline with your model
    so it is fitted on the training data only (prevents data leakage)."""
    skewed_pipe = Pipeline([("log", FunctionTransformer(np.log1p,
                                                        feature_names_out="one-to-one")),
                            ("scale", StandardScaler())])
    return ColumnTransformer([
        ("skewed", skewed_pipe, SKEWED_NUM),
        ("num", StandardScaler(), OTHER_NUM),
        ("ord", OrdinalEncoder(categories=ORDINAL_ORDER), ORDINAL),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                              sparse_output=False), NOMINAL),
    ])