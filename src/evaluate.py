"""Evaluation helpers shared by the modeling notebook.

Gain and lift follow the definition used in the course's ensemble lesson:
sort startups from highest to lowest predicted risk, look at the top share
(for example 20%), and ask what share of all shut-downs are in that group
(gain) and how many times better that is than picking at random (lift).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score


def gain_lift_at_fraction(y_true, probability, fraction=0.20):
    """Gain and lift when we flag the riskiest `fraction` of startups.

    Startups with exactly the same predicted risk are treated as a group: if
    the 20% line falls inside a group, each member counts in proportion, so a
    model that gives everyone the same score gets a lift of exactly 1.
    """
    y_true = np.asarray(y_true, dtype=float)
    probability = np.round(np.asarray(probability, dtype=float), 6)
    n_flagged = fraction * len(y_true)
    caught, taken = 0.0, 0.0
    for p in np.sort(np.unique(probability))[::-1]:
        group = probability == p
        size = group.sum()
        share = min(1.0, (n_flagged - taken) / size)
        caught += share * y_true[group].sum()
        taken += share * size
        if taken >= n_flagged:
            break
    gain = caught / y_true.sum()
    return gain, gain / fraction


def score_model(name, model, X_train, y_train, X_test, y_test, threshold=0.5):
    """One row of the comparison table for a fitted model."""
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    gain_20, lift_20 = gain_lift_at_fraction(y_test, test_prob, 0.20)

    return {
        "model": name,
        "train_accuracy": accuracy_score(y_train, (train_prob >= threshold).astype(int)),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "log_loss": log_loss(y_test, test_prob),
        "gain_at_20": gain_20,
        "lift_at_20": lift_20,
    }


def gain_curve(y_true, probability):
    """Share of startups flagged (x) and share of shut-downs caught (y)."""
    order = np.argsort(-np.asarray(probability))
    actual = np.asarray(y_true, dtype=int)[order]
    flagged_share = np.arange(1, len(actual) + 1) / len(actual)
    caught_share = np.cumsum(actual) / actual.sum()
    return np.insert(flagged_share, 0, 0), np.insert(caught_share, 0, 0)


def plot_gain_and_lift(y_true, probabilities, ax_gain, ax_lift):
    """Draw cumulative gain and lift curves for several models.

    probabilities: dict of model name -> predicted shut-down probability.
    """
    for name, prob in probabilities.items():
        x, y = gain_curve(y_true, prob)
        ax_gain.plot(x * 100, y * 100, label=name)
        ax_lift.plot(x[1:] * 100, y[1:] / x[1:], label=name)

    ax_gain.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Random")
    ax_lift.axhline(1, color="gray", linestyle="--", label="Random")
    for ax in (ax_gain, ax_lift):
        ax.axvline(20, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("Riskiest startups flagged (%)")
        ax.legend()
    ax_gain.set_ylabel("Shut-downs caught (%)")
    ax_gain.set_title("Cumulative gain")
    ax_lift.set_ylabel("Lift (times better than random)")
    ax_lift.set_title("Lift")
    ax_lift.set_xlim(5, 100)
    ax_lift.set_ylim(0, 2.5)
    return ax_gain, ax_lift


def bootstrap_ci(y_true, probability, baseline_probability, n_boot=1000, seed=42):
    """95% bootstrap intervals for lift at 20% and for the log-loss improvement
    over the baseline, by resampling test startups with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability)
    baseline_probability = np.asarray(baseline_probability)
    lifts, gains = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        lifts.append(gain_lift_at_fraction(y_true[idx], probability[idx])[1])
        gains.append(log_loss(y_true[idx], baseline_probability[idx], labels=[0, 1])
                     - log_loss(y_true[idx], probability[idx], labels=[0, 1]))
    return {
        "lift_at_20": gain_lift_at_fraction(y_true, probability)[1],
        "lift_low": np.percentile(lifts, 2.5),
        "lift_high": np.percentile(lifts, 97.5),
        "log_loss_gain": log_loss(y_true, baseline_probability) - log_loss(y_true, probability),
        "gain_low": np.percentile(gains, 2.5),
        "gain_high": np.percentile(gains, 97.5),
    }
