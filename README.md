# Demo Day to Dead Pool

**Can we predict which Y Combinator startups will shut down, using only what is known on Demo Day?**

Data Bootcamp final project, Fall 2026 · Zorigtbaatar Khasbaatar

The full write-up is in [`notebooks/03_final_report.ipynb`](notebooks/03_final_report.ipynb).

## Summary

- **Data:** YC's public directory, 3,002 startups from the 2010-2021 batches. 25.9% are now inactive.
- **Inputs:** only facts fixed at launch: batch year and season, industry and subindustry, headquarters location, nonprofit status.
- **Result:** the signal is real but modest. No model beats the 74.1% accuracy of always guessing "survives", but every model ranks startups better than chance. The final model's riskiest 20% hold 1.65 times the share of shut-downs of a random 20% in cross-validation, and 1.596 when tuned and trained on 2010-2017 and tested on 2018-2021.
- **Riskiest:** consumer startups (2.4 times the odds of shutting down of a B2B startup) and Bay Area startups (1.5 times the odds of other US startups). Fintech, healthcare and education are not clearly different from B2B.
- **Leakage:** fields that describe the company today (team size, hiring) are left out. So are startups with no listed location, and the **tags and one-line pitch**: companies that are still running keep their profiles up to date, so these fields partly reveal the outcome.

| Model (test set, 601 startups) | Accuracy | Log loss | Lift at 20% |
|---|---|---|---|
| Baseline | 0.740 | 0.573 | 1.000 |
| Logistic regression | 0.732 | 0.570 | 1.314 |
| Decision tree | 0.740 | 0.570 | 1.352 |
| Random forest | 0.734 | 0.575 | 1.410 |
| XGBoost | 0.737 | 0.574 | 1.410 |
| **Ensemble (final)** | 0.737 | 0.572 | 1.346 |

The final model was chosen by 5-fold cross-validation on the training set (ensemble: log loss 0.542 against 0.572 for the baseline, lift 1.65). The test set is small. Bootstrap intervals show that every model's lift is reliably above 1 (ensemble: 1.07 to 1.66), but the test set is too small to confirm the better log loss. The later-batches test (1,794 startups: log loss 0.516 against 0.550, lift 1.596) and a check without acquired startups (lift 1.78) both confirm the signal.

![Gain and lift](figures/gain_and_lift.png)

![Which inputs matter](figures/permutation_importance.png)

## Repository

```text
data/raw/                         dated snapshot of the YC directory (Dec 13, 2026)
data/processed/                   cleaned table used by the models
src/get_data.py                   downloads a new snapshot
src/features.py                   cleaning, target and features (shared by all notebooks)
src/modeling.py                   preprocessing and model pipelines
src/evaluate.py                   scoring, gain and lift helpers
notebooks/01_eda.ipynb            exploratory data analysis, including the leakage checks
notebooks/02_modeling.ipynb       model training, comparison, interpretation, robustness checks
notebooks/03_final_report.ipynb   full write-up
figures/                          charts saved by the notebooks
models/                           final model, its settings, and result tables
app/app.py                        Streamlit app
```

## Data

The data is Y Combinator's public [startup directory](https://www.ycombinator.com/companies), as published by the [yc-oss](https://github.com/yc-oss/api) project. Because the directory changes daily, the analysis uses a snapshot saved on December 13, 2026.

## How to run

```bash
pip install -r requirements.txt
python src/features.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_final_report.ipynb
```

## Streamlit app

Describe a startup as it looked on Demo Day (batch, industry, location) and the app shows its estimated shut-down risk, whether it falls in the riskiest 20%, and how the risk would change in other industries.

```bash
streamlit run app/app.py
```

The app loads `models/final_model.pkl`. If your library versions differ from the ones that saved it, the app refits the same model from `models/final_settings.json` instead, which takes a few seconds.

In Google Colab, clone the repo first, then open a notebook from the `notebooks` folder:

```python
!git clone https://github.com/ZorigoKH/demo-day-to-dead-pool.git
%cd demo-day-to-dead-pool/notebooks
```
