"""Demo Day to Dead Pool: Streamlit app.

Describe a Y Combinator startup as it looked on Demo Day, and the final model
estimates the chance that it later shut down.

Run from the repository root:
    streamlit run app/app.py
"""

import json
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import features as F  # noqa: E402
import modeling as M  # noqa: E402

st.set_page_config(page_title="Demo Day to Dead Pool", page_icon="🚀", layout="centered")


def saved_with_other_versions(caught):
    """True if loading the saved model warned that it was made with a different
    version of scikit-learn or XGBoost. Such a model may give wrong results."""
    for w in caught:
        if type(w.message).__name__ == "InconsistentVersionWarning":
            return True
        if "older version of XGBoost" in str(w.message):
            return True
    return False


@st.cache_resource
def load_model():
    """Load the saved model. If it was saved with different library versions
    than this computer has, refit the same model from its saved settings
    instead (a few seconds), so the predictions can be trusted."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with open(ROOT / "models" / "final_model.pkl", "rb") as f:
                bundle = pickle.load(f)
        if saved_with_other_versions(caught):
            raise RuntimeError("saved model comes from other library versions")
        bundle["model"].predict_proba(example_startup(bundle))  # check that it works
        bundle["source"] = "saved model"
        return bundle
    except Exception:
        settings = json.loads((ROOT / "models" / "final_settings.json").read_text())
        df = F.build_model_table()
        model, threshold = M.train_final_model(df, settings["tuned_settings"])
        return {
            "model": model,
            "model_name": settings["model_name"],
            "threshold": threshold,
            "base_rate": df[F.TARGET].mean(),
            "categories": {c: sorted(df[c].unique()) for c in F.CATEGORICAL_FEATURES},
            "industry_to_subindustry":
                df.groupby("industry")["subindustry"].unique().apply(sorted).to_dict(),
            "tags": F.TOP_TAGS,
            "source": "refit from saved settings",
        }


def example_startup(bundle):
    """A one-row table with valid values, used to test the loaded model."""
    industry = bundle["categories"]["industry"][0]
    return make_row(2021, "Summer", industry, bundle["industry_to_subindustry"][industry][0],
                    True, False, False, [], "Software for small businesses")


def make_row(batch_year, season, industry, subindustry, us_based, bay_area,
             nonprofit, tags, pitch):
    """Build the one-row input table in the same format the model was trained on."""
    pitch = F.clean_pitch(pitch)
    row = {
        "season": season,
        "industry": industry,
        "subindustry": subindustry,
        "batch_year": batch_year,
        "pitch_length": len(pitch),
        "us_based": int(us_based),
        "bay_area": int(bay_area and us_based),
        "nonprofit": int(nonprofit),
        F.TEXT_FEATURE: pitch,
    }
    for tag in F.TOP_TAGS:
        row[f"tag_{tag.lower()}"] = int(tag in tags)
    return pd.DataFrame([row])[F.MODEL_FEATURES + [F.TEXT_FEATURE]]


def pitch_word_effects(model, pitch):
    """Odds ratios, from the logistic regression inside the ensemble, for the
    words in the pitch that the model knows."""
    logit = model.named_estimators_["logit"]
    odds = pd.Series(np.exp(logit.named_steps["model"].coef_[0]), index=M.clean_names(logit))
    words = set(re.findall(r"[a-z0-9]+", pitch.lower()))
    known = [w for w in words if f"word_{w}" in odds.index]
    return odds[[f"word_{w}" for w in known]].rename(lambda n: n[5:]).sort_values()


bundle = load_model()
model = bundle["model"]
threshold = bundle["threshold"]
base_rate = bundle["base_rate"]

# ---------------------------------------------------------------- page text
st.title("Demo Day to Dead Pool")
st.write(
    "Describe a Y Combinator startup as it looked on Demo Day. "
    "The model estimates the chance that it later shut down, based on "
    "3,054 YC startups from the 2010-2021 batches."
)

with st.sidebar:
    st.header("About the model")
    st.metric("Average shut-down rate", f"{base_rate:.1%}")
    st.caption(f"Model: {bundle['model_name']} ({bundle['source']})")
    st.caption(
        "The model only knows facts from launch day. It ranks startups about "
        "1.5 to 1.7 times better than chance, but it cannot say which single "
        "company will fail."
    )

# ---------------------------------------------------------------- inputs
st.subheader("The startup")
left, right = st.columns(2)

with left:
    batch_year = st.slider("YC batch year", 2010, 2021, 2021)
    season = st.radio("Season", bundle["categories"]["season"], horizontal=True)
    industry = st.selectbox("Industry", bundle["categories"]["industry"],
                            index=bundle["categories"]["industry"].index("B2B")
                            if "B2B" in bundle["categories"]["industry"] else 0)
    subindustry = st.selectbox("Subindustry", bundle["industry_to_subindustry"][industry])

with right:
    location = st.radio("Headquarters", ["United States", "Outside the US"], horizontal=True)
    us_based = location == "United States"
    bay_area = st.checkbox("San Francisco Bay Area", value=us_based, disabled=not us_based)
    nonprofit = st.checkbox("Nonprofit")
    tags = st.multiselect("Tags", bundle["tags"])

pitch = st.text_input(
    "One-line pitch (YC allows up to 70 characters)",
    value="Payroll and HR software for small businesses",
    max_chars=70,
)

# ---------------------------------------------------------------- prediction
row = make_row(batch_year, season, industry, subindustry, us_based, bay_area,
               nonprofit, tags, pitch)
risk = model.predict_proba(row)[0, 1]

st.subheader("Estimated risk")
col1, col2 = st.columns(2)
col1.metric("Chance of shutting down", f"{risk:.1%}",
            delta=f"{(risk - base_rate) * 100:+.1f} points vs average",
            delta_color="inverse")
col2.metric("Riskiest-20% cut-off", f"{threshold:.1%}")
st.progress(min(float(risk), 1.0))

if risk >= threshold:
    st.warning("In the riskiest 20% of YC startups. "
               "In testing, about 43% of startups flagged this way shut down.")
else:
    st.success("Below the riskiest-20% cut-off. "
               f"The average YC startup in this data has a {base_rate:.0%} chance of shutting down.")

effects = pitch_word_effects(model, pitch)
if len(effects):
    st.markdown("**Words in the pitch the model knows**")
    st.dataframe(
        pd.DataFrame({
            "word": effects.index,
            "odds ratio": effects.round(2).values,
            "effect": ["raises risk" if v > 1 else "lowers risk" for v in effects.values],
        }),
        hide_index=True,
    )
    st.caption("From the logistic regression inside the ensemble. "
               "Odds ratio 1.5 = odds of shutting down 1.5 times higher.")

with st.expander("How this works"):
    st.write(
        "The model averages three models: a logistic regression that also reads "
        "the words of the pitch, a random forest, and XGBoost. It was trained on "
        "YC's public directory (snapshot of December 13, 2026). A startup counts "
        "as shut down if YC lists it as Inactive."
    )
    st.write(
        "Inputs are only facts known at launch. Fields that describe the company "
        "today, such as team size or hiring, were left out because they give the "
        "answer away. Batch years are limited to 2010-2021, the years the model "
        "was trained on."
    )
    st.write(
        "This is a screening tool for deciding where to look first, not a verdict. "
        "Funding, founders and traction matter more than anything in this data."
    )
