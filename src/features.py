"""Cleaning, target and feature code shared by every notebook.

One row = one Y Combinator startup.
Target: shut_down = 1 if the YC directory lists the company as Inactive,
        0 if it is Active, Acquired or Public.

The model only uses facts about the startup at launch: its batch, and the
industry and location listed for it (today's labels, treated as launch facts). Fields that describe the company today, such as team
size or whether it is hiring, would give the answer away, so they are listed
in LEAKY_COLUMNS and never used. Tags and the one-line pitch are also left out
of the model, because companies that are still running keep editing them.
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = ROOT / "data" / "raw" / "yc_companies_2026-12-13.json"
SNAPSHOT_URL = (
    "https://raw.githubusercontent.com/ZorigoKH/demo-day-to-dead-pool/main/"
    "data/raw/yc_companies_2026-12-13.json"
)
PROCESSED_PATH = ROOT / "data" / "processed" / "yc_model_data.csv"

# Batches with at least five years of follow-up by December 2026.
FIRST_YEAR = 2010
LAST_YEAR = 2021

# Fields left out of the model, and why. Shown in the write-up.
LEAKY_COLUMNS = {
    "isHiring": "No inactive company is hiring, so it reveals the answer.",
    "team_size": "Today's head count, not the size at launch.",
    "stage": "Today's stage (Early or Growth), set after launch.",
    "top_company": "YC's current list of top companies.",
    "former_names": "A rename usually happens after launch.",
    "tags and pitch": "Edited after launch by companies that are still running.",
}

# Common tags that describe the business model. Trend words such as "AI" are left
# out on purpose: they say more about when a profile was last edited.
TOP_TAGS = ["B2B", "SaaS", "Fintech", "Marketplace", "Hardware", "Consumer", "Healthcare"]

BAY_AREA_CITIES = [
    "San Francisco", "Palo Alto", "Mountain View", "Menlo Park", "Redwood City",
    "San Mateo", "Burlingame", "South San Francisco", "Oakland", "Berkeley",
    "Emeryville", "San Jose", "Sunnyvale", "Santa Clara", "Cupertino", "Los Altos",
    "Milpitas", "Los Gatos", "Livermore", "Brisbane", "Fremont", "Foster City",
    "San Carlos", "Belmont", "Saratoga", "Campbell", "Alameda", "Pleasanton",
    "Walnut Creek", "San Rafael", "Sausalito", "Mill Valley", "Daly City",
]

# Subindustries with fewer startups than this are grouped as "Other".
MIN_SUBINDUSTRY_SIZE = 20

# Model inputs: launch facts (batch, plus today's industry and location labels).
CATEGORICAL_FEATURES = ["season", "industry", "subindustry"]
NUMERIC_FEATURES = ["batch_year"]
BINARY_FEATURES = ["us_based", "bay_area", "nonprofit"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES

# Profile fields that founders keep editing after launch. Companies that are
# still running update their tags and pitch (for example, adding "AI"), while
# dead companies never do, so these fields partly reflect survival itself.
# They are explored in the EDA and tested in the modeling notebook, but they
# are not inputs to the final model.
TAG_FEATURES = [f"tag_{tag.lower()}" for tag in TOP_TAGS]
TEXT_FEATURE = "pitch"
PROFILE_FEATURES = TAG_FEATURES + ["n_tags", "pitch_length", TEXT_FEATURE]

TARGET = "shut_down"


def load_raw(path=SNAPSHOT_PATH):
    """Read the saved snapshot; fall back to the copy on GitHub (for Colab)."""
    path = Path(path)
    if path.exists():
        with open(path) as f:
            return pd.DataFrame(json.load(f))
    return pd.read_json(SNAPSHOT_URL)


# Some pitches were edited after launch to report an outcome, for example
# "Acquired by Apple in 2013". That text gives the answer away, so we cut
# the pitch at the first outcome phrase.
OUTCOME_PHRASES = re.compile(
    r"[\s(\[\-;.,]*\b(acquired|acquisition by|exited|sold to|now part of|shut down|formerly)\b.*$",
    flags=re.IGNORECASE | re.DOTALL,
)


def clean_pitch(text):
    """Return the one-line pitch with any outcome phrase removed."""
    if not isinstance(text, str):
        return ""
    return OUTCOME_PHRASES.sub("", text).strip()


def first_location(locations):
    """Return the first listed location, which is the company's headquarters."""
    if not isinstance(locations, str) or not locations.strip():
        return ""
    return locations.split(";")[0].strip()


def add_columns(raw):
    """Add batch, target and launch-time feature columns to the raw table."""
    df = raw.copy()

    # "Summer 2015" -> season "Summer", batch_year 2015
    df["season"] = df["batch"].str.split().str[0]
    df["batch_year"] = pd.to_numeric(df["batch"].str.split().str[-1], errors="coerce")

    df[TARGET] = (df["status"] == "Inactive").astype(int)

    # location of the headquarters
    hq = df["all_locations"].apply(first_location)
    df["us_based"] = hq.str.endswith("USA").astype(int)
    # a Bay Area city in California (so "Brisbane, Australia" does not count)
    in_california = hq.str.endswith("CA, USA")
    df["bay_area"] = (in_california & hq.str.contains("|".join(BAY_AREA_CITIES))).astype(int)

    df["nonprofit"] = df["nonprofit"].astype(int)

    # tags: how many, and flags for the common ones
    tags = df["tags"].apply(lambda t: t if isinstance(t, list) else [])
    df["n_tags"] = tags.apply(len)
    for tag in TOP_TAGS:
        df[f"tag_{tag.lower()}"] = tags.apply(lambda t, tag=tag: int(tag in t))

    # the one-line pitch and its length, in characters
    df[TEXT_FEATURE] = df["one_liner"].apply(clean_pitch)
    df["pitch_length"] = df[TEXT_FEATURE].str.len()
    return df


def filter_batches(df, first_year=FIRST_YEAR, last_year=LAST_YEAR):
    """Keep startups from batches that have had time to fail or survive."""
    keep = df["batch_year"].between(first_year, last_year)
    df = df[keep].copy()
    df["batch_year"] = df["batch_year"].astype(int)
    return df


def group_rare_subindustries(df, min_size=MIN_SUBINDUSTRY_SIZE):
    """Replace small subindustries with 'Other' so each category has enough data."""
    df = df.copy()
    counts = df["subindustry"].value_counts()
    rare = counts[counts < min_size].index
    df.loc[df["subindustry"].isin(rare), "subindustry"] = "Other"
    return df


def location_unknown(all_locations):
    """True where the headquarters is unknown: no location at all, or only
    "Remote" with no city or country."""
    hq = all_locations.apply(first_location)
    return (hq == "") | (hq.str.lower() == "remote")


def drop_unknown_location(df):
    """Remove startups whose headquarters is unknown.

    A missing location is a sign of a stale profile: it is far more common
    among inactive companies, so coding it as "outside the US" would leak the
    answer. A location of only "Remote" names no country, so it cannot be
    coded either. These rows (about 2% of the sample) are left out instead.
    """
    return df[~location_unknown(df["all_locations"])].copy()


def build_model_table(raw=None):
    """Return the cleaned table: one row per startup, features plus target."""
    if raw is None:
        raw = load_raw()
    df = filter_batches(add_columns(raw))
    df = group_rare_subindustries(drop_unknown_location(df))
    columns = (
        ["id", "name", "batch", "status"]
        + MODEL_FEATURES + PROFILE_FEATURES + [TARGET]
    )
    return df[columns].reset_index(drop=True)


if __name__ == "__main__":
    table = build_model_table()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {PROCESSED_PATH}: {len(table)} startups, "
          f"{table[TARGET].mean():.1%} shut down")
