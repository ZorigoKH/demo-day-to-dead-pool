"""Evaluation helpers shared by the modeling notebook.

Gain and lift follow the definition used in the course's ensemble lesson:
sort startups from highest to lowest predicted risk, look at the top share
(for example 20%), and ask what share of all shut-downs are in that group
(gain) and how many times better that is than picking at random (lift).

There are two versions of lift here:

- Pooled lift ranks all startups together, whatever their batch year.
- Within-year lift flags the riskiest 20% inside each batch year separately.
  That matches the real decision (ranking the startups of one batch), and it
  removes the easy part of the pooled lift: older batches have simply had
  more time to fail. A model that only knows the batch year gets a pooled
  lift above 1 but a within-year lift of exactly 1.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, log_loss, precision_score, recall_score,
                             roc_auc_score)


def expected_caught(y_true, probability, n_flagged):
    """Expected number of shut-downs among the `n_flagged` riskiest startups.

    Startups with exactly the same predicted risk are treated as a group: if
    the cut falls inside a group, each member counts in proportion, so a model
    that gives everyone the same score catches exactly the average share.
    """
    y_true = np.asarray(y_true, dtype=float)
    probability = np.round(np.asarray(probability, dtype=float), 6)
    caught, taken = 0.0, 0.0
    for p in np.sort(np.unique(probability))[::-1]:
        if taken >= n_flagged:
            break
        group = probability == p
        size = group.sum()
        share = min(1.0, (n_flagged - taken) / size)
        caught += share * y_true[group].sum()
        taken += share * size
    return caught


def gain_lift_at_fraction(y_true, probability, fraction=0.20):
    """Pooled gain and lift when we flag the riskiest `fraction` of all startups."""
    y_true = np.asarray(y_true, dtype=float)
    gain = expected_caught(y_true, probability, fraction * len(y_true)) / y_true.sum()
    return gain, gain / fraction


def gain_lift_within_groups(y_true, probability, groups, fraction=0.20):
    """Gain and lift when we flag the riskiest `fraction` inside each group
    (here, each batch year), then add up the shut-downs caught."""
    y_true = np.asarray(y_true, dtype=float)
    probability = np.asarray(probability, dtype=float)
    groups = np.asarray(groups)
    caught = 0.0
    for g in np.unique(groups):
        in_group = groups == g
        caught += expected_caught(y_true[in_group], probability[in_group],
                                  fraction * in_group.sum())
    gain = caught / y_true.sum()
    return gain, gain / fraction


def score_model(name, model, X_train, y_train, X_test, y_test, threshold=0.5):
    """One row of the comparison table for a fitted model."""
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    _, lift_pooled = gain_lift_at_fraction(y_test, test_prob, 0.20)
    gain_year, lift_year = gain_lift_within_groups(y_test, test_prob, X_test["batch_year"], 0.20)

    return {
        "model": name,
        "train_accuracy": accuracy_score(y_train, (train_prob >= threshold).astype(int)),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "train_log_loss": log_loss(y_train, train_prob),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "log_loss": log_loss(y_test, test_prob),
        "roc_auc": roc_auc_score(y_test, test_prob),
        "lift_pooled": lift_pooled,
        "gain_within_year": gain_year,
        "lift_within_year": lift_year,
    }


def within_year_curve(y_true, probability, groups):
    """Within-year gain and lift for every share flagged from 1% to 100%."""
    fractions = np.linspace(0.01, 1.0, 100)
    gains = np.array([gain_lift_within_groups(y_true, probability, groups, f)[0]
                      for f in fractions])
    return fractions, gains


def plot_gain_and_lift(y_true, probabilities, groups, ax_gain, ax_lift):
    """Draw within-year cumulative gain and lift curves for several models.

    probabilities: dict of model name -> predicted shut-down probability.
    groups: the batch year of each startup.
    """
    for name, prob in probabilities.items():
        x, gain = within_year_curve(y_true, prob, groups)
        ax_gain.plot(np.insert(x, 0, 0) * 100, np.insert(gain, 0, 0) * 100, label=name)
        ax_lift.plot(x * 100, gain / x, label=name)

    ax_gain.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Random")
    ax_lift.axhline(1, color="gray", linestyle="--", label="Random")
    for ax in (ax_gain, ax_lift):
        ax.axvline(20, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("Riskiest startups flagged in each batch year (%)")
        ax.legend()
    ax_gain.set_ylabel("Shut-downs caught (%)")
    ax_gain.set_title("Cumulative gain")
    ax_lift.set_ylabel("Lift (times better than random)")
    ax_lift.set_title("Lift")
    ax_lift.set_xlim(5, 100)
    ax_lift.set_ylim(0, 3.0)
    return ax_gain, ax_lift


def bootstrap_ci(y_true, probability, baseline_probability, groups, n_boot=1000, seed=42):
    """95% bootstrap intervals for within-year lift at 20% and for the log-loss
    improvement over the baseline, by resampling test startups with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability)
    baseline_probability = np.asarray(baseline_probability)
    groups = np.asarray(groups)
    lifts, gains = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        lifts.append(gain_lift_within_groups(y_true[idx], probability[idx], groups[idx])[1])
        gains.append(log_loss(y_true[idx], baseline_probability[idx], labels=[0, 1])
                     - log_loss(y_true[idx], probability[idx], labels=[0, 1]))
    return {
        "lift_within_year": gain_lift_within_groups(y_true, probability, groups)[1],
        "lift_low": np.percentile(lifts, 2.5),
        "lift_high": np.percentile(lifts, 97.5),
        "log_loss_gain": log_loss(y_true, baseline_probability) - log_loss(y_true, probability),
        "gain_low": np.percentile(gains, 2.5),
        "gain_high": np.percentile(gains, 97.5),
    }
