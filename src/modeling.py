"""Model-building code shared by the modeling notebook and the Streamlit app."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import features as F

SEED = 42
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Fixed settings for each model; the tuned settings are added on top.
LOGIT_BASE = dict(max_iter=3000)
FOREST_BASE = dict(n_estimators=300, random_state=SEED, n_jobs=-1)
# XGBoost's learning rate is fixed: the learning rate and the number of trees
# roughly trade off, so only the number of trees (and depth) is tuned.
XGB_BASE = dict(eval_metric="logloss", learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


def make_preprocessor(numeric=F.NUMERIC_FEATURES, flags=F.BINARY_FEATURES,
                      scale=True, text=False, categorical=F.CATEGORICAL_FEATURES):
    """Turn the raw columns into numbers a model can use.

    Categories -> 0/1 columns. Numbers -> scaled (only if scale=True).
    Flags pass through. Pitch words -> 0/1 columns (only if text=True).
    """
    parts = [
        (OneHotEncoder(handle_unknown="ignore"), categorical),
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


def make_model(kind, tuned, **prep):
    """Build one of the model types on the launch facts, with tuned settings.

    kind: 'Logistic regression', 'Random forest', 'XGBoost', or 'Ensemble'
    (for 'Ensemble', tuned holds the settings of the three single models).
    prep: optional preprocessing changes, e.g. categorical=[...] to drop a category column.
    """
    if kind == "Logistic regression":
        return make_pipeline(LogisticRegression(**LOGIT_BASE, **tuned), scale=True, **prep)
    if kind == "Random forest":
        return make_pipeline(RandomForestClassifier(**FOREST_BASE, **tuned), scale=False, **prep)
    if kind == "XGBoost":
        return make_pipeline(XGBClassifier(**XGB_BASE, **tuned), scale=False, **prep)
    if kind == "Ensemble":
        return VotingClassifier([
            ("logit", make_model("Logistic regression", tuned["Logistic regression"])),
            ("forest", make_model("Random forest", tuned["Random forest"])),
            ("xgb", make_model("XGBoost", tuned["XGBoost"])),
        ], voting="soft")
    raise ValueError(f"unknown model type: {kind}")


def split(df):
    """The same 80/20 stratified split used in the modeling notebook."""
    X = df[F.MODEL_FEATURES]
    y = df[F.TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_year_only_model():
    """A reference model that knows only the batch year.

    It shows how much of a pooled ranking comes from batch year alone: older
    batches have had more time to fail. Inside one batch year it cannot rank
    startups at all.
    """
    prep = make_column_transformer((StandardScaler(), ["batch_year"]))
    return Pipeline([("prep", prep), ("model", LogisticRegression(**LOGIT_BASE))])


def top_20_cutoffs_by_year(kind, tuned, X_train, y_train):
    """For each batch year, the predicted risk above which the riskiest 20% of
    that year's training startups fall.

    It uses cross-validated (out-of-fold) predictions, so each startup is scored
    by a model that did not see it. Predictions on the training rows themselves
    are overconfident and would flag fewer than 20% of new startups.
    """
    oof = cross_val_predict(make_model(kind, tuned), X_train, y_train,
                            cv=FOLDS, method="predict_proba")[:, 1]
    oof = pd.Series(oof, index=X_train.index)
    return {int(year): float(np.quantile(risk, 0.80))
            for year, risk in oof.groupby(X_train["batch_year"])}


def train_final_model(df, kind, tuned):
    """Refit the final model on the training split and return it with its
    riskiest-20% cut-off for each batch year."""
    X_train, _, y_train, _ = split(df)
    model = make_model(kind, tuned).fit(X_train, y_train)
    return model, top_20_cutoffs_by_year(kind, tuned, X_train, y_train)


def subindustries_by_industry(df):
    """For each industry, its subindustries ordered from most to least common."""
    return {industry: list(group.value_counts().index)
            for industry, group in df.groupby("industry")["subindustry"]}
