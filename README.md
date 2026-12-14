# Demo Day to Dead Pool

**Can we predict which Y Combinator startups will shut down, using only what is known on Demo Day?**

Data Bootcamp final project, Fall 2026 · Zorigtbaatar Khasbaatar

The full write-up is in [`notebooks/03_final_report.ipynb`](notebooks/03_final_report.ipynb).

## Summary

- **Data:** YC's public directory, 3,054 startups from the 2010-2021 batches. 26.8% are now inactive.
- **Inputs:** only launch-time facts: batch, industry, location, business-model tags and the one-line pitch.
- **Result:** the signal is real but weak. No model beats the 73.2% accuracy of always guessing "survives", but the models rank startups well. The riskiest 20% they flag shut down at about **1.6 times the average rate**.
- **Riskiest:** consumer startups, especially social and mobile apps, and Bay Area startups. **Safest:** fintech, SaaS, B2B, AI and infrastructure startups.
- **Leakage:** fields that describe the company today (team size, hiring, tag count, "acquired by..." in the pitch) would inflate the results, so they are left out.

| Model (test set, 611 startups) | Accuracy | Log loss | Lift at 20% |
|---|---|---|---|
| Baseline (always "survives") | 0.732 | 9.675 | 1.000 |
| Logistic regression | 0.732 | 0.548 | 1.605 |
| Decision tree | 0.730 | 0.570 | 1.363 |
| Random forest | 0.722 | 0.553 | 1.575 |
| XGBoost | 0.733 | 0.559 | 1.484 |
| **Ensemble (final)** | 0.720 | 0.547 | 1.545 |

The final model was chosen by cross-validation on the training set. On a tougher test (train on 2010-2017, test on 2018-2021), its lift at 20% is 1.68.

![Gain and lift](figures/gain_and_lift.png)

![What drives the risk](figures/odds_ratios.png)

## Repository

```text
data/raw/                     dated snapshot of the YC directory (Dec 13, 2026)
data/processed/               cleaned table used by the models
src/get_data.py               downloads a new snapshot
src/features.py               cleaning, target and features (shared by all notebooks)
src/modeling.py               preprocessing, pipelines and the final ensemble
src/evaluate.py               scoring, gain and lift helpers
notebooks/01_eda.ipynb        exploratory data analysis
notebooks/02_modeling.ipynb   model training, comparison, interpretation, robustness checks
notebooks/03_final_report.ipynb   full write-up
figures/                      charts saved by the notebooks
models/                       final model, its settings, and result tables
app/app.py                    Streamlit app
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

Describe a startup as it looked on Demo Day (batch, industry, location, tags, one-line pitch) and the app shows its estimated shut-down risk, whether it falls in the riskiest 20%, and which pitch words push the risk up or down.

```bash
streamlit run app/app.py
```

The app loads `models/final_model.pkl`. If your library versions cannot open that file, it refits the same model from `models/final_settings.json`, which takes a few seconds.

In Google Colab, clone the repo first, then open a notebook from the `notebooks` folder:

```python
!git clone https://github.com/ZorigoKH/demo-day-to-dead-pool.git
%cd demo-day-to-dead-pool/notebooks
```
