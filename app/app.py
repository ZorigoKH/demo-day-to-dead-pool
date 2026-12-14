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

st.set_page_config(page_title="Demo Day to Dead Pool", page_icon="🚀", layout="wide")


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
industries = bundle["categories"]["industry"]
seasons = bundle["categories"]["season"]

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1180px;}
    .subtitle {color: #9aa0a6; font-size: 1.05rem; margin-top: -0.6rem;}
    .risk-number {font-size: 4.2rem; font-weight: 700; line-height: 1; margin: 0.2rem 0 0.4rem 0;}
    .badge {display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px;
            font-weight: 600; font-size: 0.9rem;}
    .scale {position: relative; height: 14px; border-radius: 7px; margin: 2.4rem 0 4.4rem 0;
            background: linear-gradient(90deg, #2e7d32 0%, #f9a825 45%, #c62828 100%);}
    .marker {position: absolute; top: -8px; width: 2px; height: 30px; background: #e8eaed;}
    .marker-label {position: absolute; top: 26px; transform: translateX(-50%);
                   font-size: 0.75rem; color: #9aa0a6; white-space: nowrap;}
    .dot {position: absolute; top: -7px; width: 28px; height: 28px; border-radius: 50%;
          transform: translateX(-50%); background: #ffffff; border: 4px solid #111;
          box-shadow: 0 0 0 2px #ffffff;}
    .dot-label {position: absolute; top: -30px; transform: translateX(-50%);
                font-size: 0.8rem; font-weight: 700; white-space: nowrap;}
    .chip {display: inline-block; padding: 0.2rem 0.65rem; margin: 0 0.35rem 0.4rem 0;
           border-radius: 999px; font-size: 0.85rem; font-weight: 600;}
    .chip-up {background: rgba(198, 40, 40, 0.18); color: #ef9a9a;}
    .chip-down {background: rgba(46, 125, 50, 0.20); color: #a5d6a7;}
    .muted {color: #9aa0a6; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- examples
EXAMPLES = {
    "B2B software": dict(year=2021, season="Summer", industry="B2B",
                         subindustry="B2B -> Human Resources", us=True, bay=True,
                         nonprofit=False, tags=["B2B", "SaaS"],
                         pitch="Payroll and HR software for small businesses"),
    "Consumer social app": dict(year=2014, season="Winter", industry="Consumer",
                                subindustry="Consumer -> Social", us=True,
                                bay=True, nonprofit=False, tags=[],
                                pitch="A mobile app to share photos with friends"),
    "Fintech abroad": dict(year=2020, season="Summer", industry="Fintech",
                           subindustry="Fintech -> Credit and Lending", us=False,
                           bay=False, nonprofit=False, tags=["Fintech"],
                           pitch="Credit cards for small businesses in Latin America"),
}


def apply_example(name):
    """Fill every input with one of the example startups."""
    ex = EXAMPLES[name]
    st.session_state.update({
        "year": ex["year"], "season": ex["season"], "industry": ex["industry"],
        "subindustry": ex["subindustry"],
        "location": "United States" if ex["us"] else "Outside the US",
        "bay": ex["bay"], "nonprofit": ex["nonprofit"], "tags": ex["tags"], "pitch": ex["pitch"],
    })


if "year" not in st.session_state:
    apply_example("B2B software")

# ---------------------------------------------------------------- header
st.title("Demo Day to Dead Pool")
st.markdown(
    '<p class="subtitle">How likely is a Y Combinator startup to shut down, '
    "judging only by what was known on Demo Day?</p>",
    unsafe_allow_html=True,
)

ex_cols = st.columns([1.1, 1.2, 1.5, 1.2, 2.6])
ex_cols[0].markdown('<p class="muted" style="margin-top:0.55rem">Try an example:</p>',
                    unsafe_allow_html=True)
for col, name in zip(ex_cols[1:4], EXAMPLES):
    col.button(name, on_click=apply_example, args=(name,), use_container_width=True)

with st.sidebar:
    st.header("About")
    st.write(
        "Trained on **3,054 YC startups** from the 2010-2021 batches, using YC's "
        "public directory (snapshot of Dec 13, 2026)."
    )
    st.metric("Average shut-down rate", f"{base_rate:.1%}")
    st.write(
        "The model averages a logistic regression that reads the pitch, a random "
        "forest and XGBoost. It ranks startups about **1.5-1.7x better than chance**, "
        "but it cannot say which single company will fail."
    )
    st.caption(f"Model: {bundle['model_name']} ({bundle['source']})")

left, right = st.columns([1.15, 1], gap="large")

# ---------------------------------------------------------------- inputs
with left:
    with st.container(border=True):
        st.subheader("The startup")
        pitch = st.text_input("One-line pitch (up to 70 characters)", key="pitch", max_chars=70)

        c1, c2 = st.columns(2)
        industry = c1.selectbox("Industry", industries, key="industry")
        subindustries = bundle["industry_to_subindustry"][industry]
        if st.session_state.get("subindustry") not in subindustries:
            st.session_state["subindustry"] = subindustries[0]
        subindustry = c2.selectbox("Subindustry", subindustries, key="subindustry",
                                   format_func=lambda s: s.split("-> ")[-1])

        c3, c4 = st.columns(2)
        batch_year = c3.slider("YC batch year", 2010, 2021, key="year")
        season = c4.radio("Season", seasons, key="season", horizontal=True)

        c5, c6 = st.columns(2)
        location = c5.radio("Headquarters", ["United States", "Outside the US"],
                            key="location", horizontal=True)
        us_based = location == "United States"
        bay_area = c6.checkbox("San Francisco Bay Area", key="bay", disabled=not us_based)
        nonprofit = c6.checkbox("Nonprofit", key="nonprofit")

        tags = st.multiselect("Tags", bundle["tags"], key="tags")

# ---------------------------------------------------------------- prediction
row = make_row(batch_year, season, industry, subindustry, us_based, bay_area,
               nonprofit, tags, pitch)
risk = float(model.predict_proba(row)[0, 1])

if risk >= threshold:
    color, badge = "#ef5350", "In the riskiest 20%"
    verdict = ("This profile is in the riskiest 20% of YC startups. In testing, "
               "about 43% of startups flagged this way shut down.")
elif risk > base_rate:
    color, badge = "#ffb300", "Above average"
    verdict = "Riskier than the average YC startup, but below the riskiest-20% cut-off."
else:
    color, badge = "#66bb6a", "Below average"
    verdict = "Safer than the average YC startup in this data."


def position(p):
    """Place a probability on the 0-80% scale (capped at the ends)."""
    return min(max(p / 0.8, 0.0), 1.0) * 100


with right:
    with st.container(border=True):
        st.subheader("Estimated risk")
        st.markdown(f'<div class="risk-number" style="color:{color}">{risk:.0%}</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<span class="badge" style="background:{color}22; color:{color}">{badge}</span>'
            f'&nbsp;&nbsp;<span class="muted">chance of shutting down</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="scale">
              <div class="marker" style="left:{position(base_rate)}%"></div>
              <div class="marker-label" style="left:{position(base_rate)}%">average {base_rate:.0%}</div>
              <div class="marker" style="left:{position(threshold)}%"></div>
              <div class="marker-label" style="left:{position(threshold)}%; top:44px">riskiest 20% from {threshold:.0%}</div>
              <div class="dot" style="left:{position(risk)}%"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write(verdict)

        effects = pitch_word_effects(model, pitch)
        if len(effects):
            st.markdown("**Pitch words the model knows**")
            chips = "".join(
                f'<span class="chip {"chip-up" if v > 1 else "chip-down"}">'
                f'{w} {"↑" if v > 1 else "↓"} {v:.2f}</span>'
                for w, v in effects.sort_values(ascending=False).items()
            )
            st.markdown(chips, unsafe_allow_html=True)
            st.markdown('<p class="muted">↑ raises risk, ↓ lowers it. The number is the odds '
                        "ratio from the logistic regression inside the model.</p>",
                        unsafe_allow_html=True)
        else:
            st.markdown('<p class="muted">None of the pitch words are in the model\'s '
                        "vocabulary, so only the other inputs count.</p>",
                        unsafe_allow_html=True)

    with st.expander("How this works"):
        st.write(
            "A startup counts as shut down if YC lists it as Inactive. Inputs are only "
            "facts known at launch. Fields that describe the company today, such as team "
            "size or hiring, were left out because they give the answer away. Batch years "
            "are limited to 2010-2021, the years the model was trained on."
        )
        st.write(
            "This is a screening tool for deciding where to look first, not a verdict. "
            "Funding, founders and traction matter more than anything in this data."
        )
