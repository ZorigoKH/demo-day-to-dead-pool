"""Model-building code shared by the modeling notebook and the Streamlit app."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import features as F

SEED = 42

# Fixed settings for each model; the tuned settings are added on top.
LOGIT_BASE = dict(max_iter=3000)
FOREST_BASE = dict(n_estimators=300, random_state=SEED, n_jobs=-1)
XGB_BASE = dict(eval_metric="logloss", subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, n_jobs=-1)


def make_preprocessor(numeric=F.NUMERIC_FEATURES, flags=F.BINARY_FEATURES,
                      scale=True, text=False):
    """Turn the raw columns into numbers a model can use.

    Categories -> 0/1 columns. Numbers -> scaled (only if scale=True).
    Flags pass through. Pitch words -> 0/1 columns (only if text=True).
    """
    parts = [
        (OneHotEncoder(handle_unknown="ignore"), F.CATEGORICAL_FEATURES),
        (StandardScaler() if scale else "passthrough", numeric),
        ("passthrough", flags),
    ]
    if text:
        parts.append((CountVectorizer(binary=True, min_df=10, stop_words="english"),
                      F.TEXT_FEATURE))
    return make_column_transformer(*parts)


def make_pipeline(model, **preprocessor_args):
    """Preprocessing followed by a model."""
    return Pipeline([("prep", make_preprocessor(**preprocessor_args)), ("model", model)])


def clean_names(pipe):
    """Readable input names after preprocessing, e.g. 'industry_Consumer' or 'word_app'."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1] if not n.startswith("countvectorizer")
            else "word_" + n.split("__", 1)[1] for n in names]


def make_ensemble(tuned, numeric=F.NUMERIC_FEATURES, flags=F.BINARY_FEATURES):
    """Soft-voting ensemble: logistic regression with pitch words, random forest,
    and XGBoost with pitch words. `tuned` holds each model's tuned settings, e.g.
    {'logit': {'C': 0.1}, 'forest': {...}, 'xgb': {...}}.
    """
    return VotingClassifier([
        ("logit", make_pipeline(LogisticRegression(**LOGIT_BASE, **tuned["logit"]),
                                numeric=numeric, flags=flags, scale=True, text=True)),
        ("forest", make_pipeline(RandomForestClassifier(**FOREST_BASE, **tuned["forest"]),
                                 numeric=numeric, flags=flags, scale=False)),
        ("xgb", make_pipeline(XGBClassifier(**XGB_BASE, **tuned["xgb"]),
                              numeric=numeric, flags=flags, scale=False, text=True)),
    ], voting="soft")


def split(df):
    """The same 80/20 stratified split used in the modeling notebook."""
    X = df[F.MODEL_FEATURES + [F.TEXT_FEATURE]]
    y = df[F.TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def train_final_model(df, tuned):
    """Refit the final ensemble on the training split and return it with its
    20% cut-off (the predicted risk above which 20% of training startups fall)."""
    X_train, _, y_train, _ = split(df)
    model = make_ensemble(tuned).fit(X_train, y_train)
    threshold = float(np.quantile(model.predict_proba(X_train)[:, 1], 0.80))
    return model, threshold
