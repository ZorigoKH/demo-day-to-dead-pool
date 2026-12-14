# Demo Day to Dead Pool

**Question:** Using only facts known when a startup leaves Y Combinator, can we predict which ones will shut down?

Data Bootcamp final project, Fall 2026.

> Work in progress. EDA and modeling are done. The final write-up (`03_final_report.ipynb`) is next.

## Data

The data is Y Combinator's public company directory, as published by the [yc-oss](https://github.com/yc-oss/api) project. A snapshot saved on December 13, 2026 is in `data/raw/`.

- 6,416 companies in the directory
- 3,054 startups from the 2010-2021 batches used in the analysis
- 818 of them (26.8%) are listed as Inactive, which is our target

## Repository

```text
data/raw/          dated snapshot of the YC directory
data/processed/    cleaned table used by the models
src/get_data.py    downloads a new snapshot
src/features.py    cleaning, target and features (shared by all notebooks)
src/evaluate.py    scoring, gain and lift helpers
notebooks/01_eda.ipynb        exploratory data analysis
notebooks/02_modeling.ipynb   baseline, logistic regression, tree, random forest, XGBoost
figures/           charts saved by the notebooks
models/            saved final model
```

## How to run

```bash
pip install -r requirements.txt
python src/features.py          # builds data/processed/yc_model_data.csv
jupyter notebook notebooks/01_eda.ipynb   # then 02_modeling.ipynb
```

In Google Colab, clone the repo first:

```python
!git clone https://github.com/ZorigoKH/demo-day-to-dead-pool.git
%cd demo-day-to-dead-pool/notebooks
```
