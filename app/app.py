"""Demo Day to Dead Pool: Streamlit app.

Describe a Y Combinator startup as it looked on Demo Day, and the final model
estimates the chance that it later shut down.

Run from the repository root:
    streamlit run app/app.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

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
        model, cutoffs = M.train_final_model(df, settings["model_name"],
                                             settings["tuned_settings"])
        return {
            "model": model,
            "model_name": settings["model_name"],
            "cutoffs_by_year": cutoffs,
            "year_rates": df.groupby("batch_year")[F.TARGET].mean().to_dict(),
            "base_rate": float(df[F.TARGET].mean()),
            "n_train": len(M.split(df)[0]),
            "categories": {c: sorted(df[c].unique()) for c in F.CATEGORICAL_FEATURES},
            "industry_to_subindustry": M.subindustries_by_industry(df),
            "source": "refit from saved settings",
        }


def example_startup(bundle):
    """A one-row table with valid values, used to test the loaded model."""
    industry = bundle["categories"]["industry"][0]
    return make_row(2021, "Summer", industry, bundle["industry_to_subindustry"][industry][0],
                    True, False, False)


def make_row(batch_year, season, industry, subindustry, us_based, bay_area, nonprofit):
    """Build the one-row input table in the same format the model was trained on."""
    row = {
        "season": season,
        "industry": industry,
        "subindustry": subindustry,
        "batch_year": batch_year,
        "us_based": int(us_based),
        "bay_area": int(bay_area and us_based),
        "nonprofit": int(nonprofit),
    }
    return pd.DataFrame([row])[F.MODEL_FEATURES]


def risk_by_industry(model, bundle, row):
    """Predicted risk for the same startup placed in each industry."""
    rows = []
    for industry in bundle["categories"]["industry"]:
        if industry == "Unspecified":
            continue
        other = row.copy()
        if industry != row["industry"].iloc[0]:
            # other industries use their most common subindustry
            other["industry"] = industry
            other["subindustry"] = bundle["industry_to_subindustry"][industry][0]
        rows.append((industry, float(model.predict_proba(other)[0, 1])))
    return sorted(rows, key=lambda r: r[1], reverse=True)


bundle = load_model()
model = bundle["model"]
base_rate = bundle["base_rate"]
# "Unspecified" is left out: in the data it holds only 17 nonprofits
industries = [i for i in bundle["categories"]["industry"] if i != "Unspecified"]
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
    .muted {color: #9aa0a6; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- examples
EXAMPLES = {
    "Fintech startup": dict(year=2019, season="Winter", industry="Fintech",
                            subindustry="Fintech -> Payments", us=True, bay=False,
                            nonprofit=False),
    "Bay Area social app": dict(year=2014, season="Summer", industry="Consumer",
                                subindustry="Consumer -> Social", us=True, bay=True,
                                nonprofit=False),
    "Healthcare abroad": dict(year=2020, season="Summer", industry="Healthcare",
                              subindustry="Healthcare -> Healthcare IT", us=False, bay=False,
                              nonprofit=False),
}


def apply_example(name):
    """Fill every input with one of the example startups."""
    ex = EXAMPLES[name]
    st.session_state.update({
        "year": ex["year"], "season": ex["season"], "industry": ex["industry"],
        "subindustry": ex["subindustry"],
        "location": "United States" if ex["us"] else "Outside the US",
        "bay": ex["bay"], "nonprofit": ex["nonprofit"],
    })


def clear_bay_area():
    """A startup outside the US cannot be in the Bay Area."""
    if st.session_state["location"] == "Outside the US":
        st.session_state["bay"] = False


if "year" not in st.session_state:
    apply_example("Fintech startup")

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
        f"Trained on **{bundle['n_train']:,} YC startups** (the 80% training split) from "
        "the 2010-2021 batches, using YC's public directory (snapshot of Dec 13, 2026)."
    )
    st.metric("Average shut-down rate, 2010-2021", f"{base_rate:.1%}")
    st.write(
        f"The model ({bundle['model_name']}) uses only launch facts: its batch, "
        "and the industry and location listed for it. Within a batch year, its riskiest 20% shut down at about "
        "**about 1.5 times the average rate** in cross-validation. It cannot say which single company will fail."
    )
    st.caption(f"Model: {bundle['model_name']} ({bundle['source']})")

left, right = st.columns([1.15, 1], gap="large")

# ---------------------------------------------------------------- inputs
with left:
    with st.container(border=True):
        st.subheader("The startup")
        c1, c2 = st.columns(2)
        industry = c1.selectbox("Industry", industries, key="industry")
        subindustries = bundle["industry_to_subindustry"][industry]
        if st.session_state.get("subindustry") not in subindustries:
            st.session_state["subindustry"] = subindustries[0]
        subindustry = c2.selectbox("Subindustry", subindustries, key="subindustry",
                                   format_func=lambda s: s.split("-> ")[-1])

        c3, c4 = st.columns(2)
        batch_year = c3.slider("YC batch year", 2010, 2021, key="year",
                               help="For a batch after 2021, choose 2021 and use the "
                                    "ranking, not the exact risk: newer batches have not "
                                    "had time to fail yet.")
        season = c4.radio("Season", seasons, key="season", horizontal=True)

        c5, c6 = st.columns(2)
        location = c5.radio("Headquarters", ["United States", "Outside the US"],
                            key="location", on_change=clear_bay_area)
        us_based = location == "United States"
        bay_area = c6.checkbox("San Francisco Bay Area", key="bay", disabled=not us_based)
        nonprofit = c6.checkbox("Nonprofit", key="nonprofit")

        st.markdown(
            '<p class="muted">Tags and the one-line pitch are not inputs: founders keep '
            "editing them after launch, so they partly reveal whether the company "
            "survived.</p>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- prediction
row = make_row(batch_year, season, industry, subindustry, us_based, bay_area, nonprofit)
risk = float(model.predict_proba(row)[0, 1])

# Each batch year has its own riskiest-20% cut-off and average, because older
# batches have had more time to fail. Keys may be strings after JSON.
cutoffs = {int(k): v for k, v in bundle["cutoffs_by_year"].items()}
year_rates = {int(k): v for k, v in bundle["year_rates"].items()}
threshold = cutoffs[batch_year]
year_rate = year_rates[batch_year]

if risk >= threshold:
    color, badge = "#ef5350", f"In the riskiest 20% of {batch_year}"
    verdict = (f"This profile is in the riskiest 20% of the {batch_year} startups. In "
               "cross-validation, startups flagged this way shut down at about 1.5 times "
               "the average rate.")
elif risk > year_rate:
    color, badge = "#ffb300", f"Above the {batch_year} average"
    verdict = (f"Riskier than the average {batch_year} startup, but below that year's "
               "riskiest-20% cut-off.")
else:
    color, badge = "#66bb6a", f"Below the {batch_year} average"
    verdict = f"Safer than the average {batch_year} startup in this data."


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
              <div class="marker" style="left:{position(year_rate)}%"></div>
              <div class="marker-label" style="left:{position(year_rate)}%">{batch_year} average {year_rate:.0%}</div>
              <div class="marker" style="left:{position(threshold)}%"></div>
              <div class="marker-label" style="left:{position(threshold)}%; top:44px">riskiest 20% from {threshold:.0%}</div>
              <div class="dot" style="left:{position(risk)}%"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write(verdict)

        st.markdown("**The same startup in other industries**")
        bars = ""
        for name, p in risk_by_industry(model, bundle, row):
            bold = "font-weight:700;" if name == industry else ""
            bars += (
                f'<div style="display:flex; align-items:center; margin:0.15rem 0; {bold}">'
                f'<div style="width:9.5rem; font-size:0.85rem">{name}</div>'
                f'<div style="flex:1; background:#2a2e37; border-radius:4px; height:10px">'
                f'<div style="width:{min(p / 0.8, 1) * 100:.0f}%; height:10px; border-radius:4px; '
                f'background:{"#ef5350" if p >= threshold else "#ffb300" if p > year_rate else "#66bb6a"}"></div></div>'
                f'<div style="width:3rem; text-align:right; font-size:0.85rem">{p:.0%}</div></div>'
            )
        st.markdown(bars, unsafe_allow_html=True)
        st.markdown('<p class="muted">Same batch, season and location. Your industry keeps its '
                    "subindustry; the others use their most common one. Industry is the "
                    "input the model relies on most.</p>",
                    unsafe_allow_html=True)

    with st.expander("How this works"):
        st.write(
            "A startup counts as shut down if YC lists it as Inactive. Inputs are only "
            "launch facts. Fields that describe the company today, such as team "
            "size, hiring, tags or the pitch, were left out because they partly give the "
            "answer away. Batch years are limited to 2010-2021, the years the model was "
            "trained on; newer batches look safer partly because they have had less time "
            "to fail."
        )
        st.write(
            "Each batch year has its own riskiest-20% cut-off and average, because older "
            "batches have had more time to fail. Location is the headquarters listed "
            "today, so it may have changed for some companies."
        )
        st.write(
            "This is a screening tool for deciding where to look first, not a verdict. "
            "Funding, founders and traction are not in this data at all."
        )
