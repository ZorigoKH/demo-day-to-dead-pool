# Demo Day to Dead Pool

**Can we predict which Y Combinator startups will shut down, using only what is known on Demo Day?**

Data Bootcamp final project, Fall 2026 · Zorigtbaatar Khasbaatar

The full write-up is in [`notebooks/03_final_report.ipynb`](notebooks/03_final_report.ipynb).

## Summary

- **Data:** YC's public directory, 2,982 startups from the 2010-2021 batches. 25.9% are now inactive.
- **Inputs:** only facts that describe the startup at launch: batch year and season, industry and subindustry, headquarters location, nonprofit status.
- **Result:** the signal is real but modest. Accuracy barely moves from the 74.0% (on the test set) of always guessing "survives", but every model ranks startups better than chance. **Within a batch year, the final model's riskiest 20% shut down at about 1.4 to 1.5 times the average rate:** 1.48 in cross-validation, 1.43 on average over 20 random train/test splits, and 1.50 when tuned and trained on 2010-2017 and tested on 2018-2021.
- **Why "within a batch year":** the decision is to rank the startups of one batch. Ranking all years together looks better (1.66 in cross-validation), but older batches have simply had more time to fail, and a model that knows only the batch year already reaches 1.35 that way.
- **Riskiest:** consumer startups (2.1 times the odds of shutting down that a B2B startup has) and Bay Area startups (1.5 times the odds of other US startups). Fintech, healthcare and education are not clearly different from B2B. Location is the headquarters listed today, so moves after launch may affect the Bay Area result.
- **Leakage:** fields that describe the company today (team size, hiring, stage) are left out. So are startups with no usable location, and the **tags and one-line pitch**: companies that are still running keep their profiles up to date, so these fields partly reveal the outcome.

| Model (test set, 597 startups) | Accuracy | Log loss | ROC AUC | Within-year lift at 20% | Pooled lift at 20% |
|---|---|---|---|---|---|
| Baseline | 0.740 | 0.573 | 0.500 | 1.000 | 1.000 |
| Year only (reference) | 0.740 | 0.569 | 0.562 | 1.000 | 1.222 |
| Logistic regression | 0.745 | 0.545 | 0.644 | 1.635 | 1.658 |
| Decision tree | 0.740 | 0.550 | 0.620 | 1.543 | 1.648 |
| Random forest | 0.749 | 0.545 | 0.638 | 1.665 | 1.742 |
| **XGBoost (final)** | 0.742 | 0.546 | 0.643 | 1.694 | 1.677 |
| Ensemble | 0.747 | 0.545 | 0.643 | 1.613 | 1.710 |

The final model, **XGBoost**, was chosen by 5-fold cross-validation on the training set (log loss 0.546 against 0.572 for the baseline, within-year lift 1.48); an ensemble and logistic regression did almost as well. On this test split, bootstrap intervals show that both the ranking (within-year lift 1.35 to 1.96) and the log loss (gain 0.010 to 0.046) are reliably better than the baseline. But on within-year lift the split was the luckiest of 21: on 20 other random splits the within-year lift averages 1.43 (1.04 to 1.68). All 20 still rank better than random, and 19 of 20 beat the baseline's log loss. A check without acquired startups gives the same picture (within-year lift 1.44).

![Gain and lift](figures/gain_and_lift.png)

![Which inputs matter](figures/permutation_importance.png)

## Repository

```text
data/raw/                         dated snapshot of the YC directory (Dec 13, 2026)
data/processed/                   optional export of the cleaned table (python src/features.py)
src/get_data.py                   downloads a new snapshot
src/features.py                   cleaning, target and features (shared by all notebooks)
src/modeling.py                   preprocessing and model pipelines
src/evaluate.py                   scoring, gain and lift helpers
notebooks/01_eda.ipynb            exploratory data analysis, including the leakage checks
notebooks/02_modeling.ipynb       model training, comparison, interpretation, robustness checks
notebooks/03_final_report.ipynb   full write-up
figures/                          charts saved by the notebooks
models/                           final model, its settings, result tables, and the decision rule (for reference)
app/app.py                        Streamlit app
```

## Data

The data is Y Combinator's public [startup directory](https://www.ycombinator.com/companies), as published by the [yc-oss](https://github.com/yc-oss/api) project. Because the directory changes daily, the analysis uses a snapshot saved on December 13, 2026. The notebooks rebuild the cleaned table from that snapshot with `src/features.py`, so the cleaning is always the same.

## How to run

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_final_report.ipynb
```

The modeling notebook takes about 4 to 7 minutes, depending on the computer.

## Streamlit app

Describe a startup as it looked on Demo Day (batch, industry, location) and the app shows its estimated shut-down risk, whether it falls in the riskiest 20% of its batch year, and how the risk would change in other industries.

```bash
streamlit run app/app.py
```

The app loads `models/final_model.pkl`. If your library versions differ from the ones that saved it, the app refits the same model from `models/final_settings.json` instead, which takes a few seconds.

In Google Colab, clone the repo and install the packages first, then open a notebook from the `notebooks` folder:

```python
!git clone https://github.com/ZorigoKH/demo-day-to-dead-pool.git
%cd demo-day-to-dead-pool
!pip install -r requirements.txt
%cd notebooks
```
