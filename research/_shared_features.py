"""Canonical feature engineering for S6E10 — VERIFIED against the real data.

Every notebook embeds this logic (Kaggle notebooks must be self-contained).
This file is the single source of truth; notebooks must match it exactly so
that OOF vectors from different models stay comparable for the ensemble.
"""
import numpy as np
import pandas as pd

RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness",
]
# The 4 pre-flight digital touchpoints. These are the only columns where the
# invalid 0 appears in any concentration (99.7% / 92.5% / 69.7% / 61.5%).
DIGITAL_COLS = [
    "Ease of Online booking", "Inflight wifi service",
    "Departure/Arrival time convenient", "Online boarding",
]
PHYSICAL_COLS = [c for c in RATING_COLS if c not in DIGITAL_COLS]
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = ["Age", "Flight Distance", "Departure Delay in Minutes",
        "Arrival Delay in Minutes"]
NUMERIC = NUMS + RATING_COLS
ID_COL = "id"
TARGET = "satisfaction"

AGE_BINS = [0, 18, 26, 36, 46, 56, 66, 200]
AGE_LABELS = ["a_18", "a18_26", "a26_36", "a36_46", "a46_56", "a56_66", "a66p"]
DIST_BINS = [0, 500, 900, 1200, 1500, 2500, 6000]
DIST_LABELS = ["d0_500", "d500_900", "d900_1200", "d1200_1500",
               "d1500_2500", "d2500p"]


def normalise_target(s):
    if s.dtype == bool:
        return s.astype("int8")
    return (s.astype(str).str.strip().str.lower()
             .map({"true": 1, "false": 0}).astype("int8"))


def add_features(df, zero_mode="nan"):
    """Build the engineered frame.

    zero_mode:
      'nan'   -> rating 0 becomes NaN, forcing trees to treat it as
                 'not a real rating' rather than 'worst possible rating'.
                 Used by LightGBM / CatBoost / XGBoost.
      'keep'  -> leave 0 as a genuine level. Used by ExtraTrees, which
                 handles NaN poorly and whose random splits already find
                 threshold structure.
      'onehot'-> handled separately in build_mlp_features().
    """
    df = df.copy()

    # --- Group A: the digital-zeros artifact -------------------------
    # computed BEFORE any 0 is nulled out
    zero_mask = (df[RATING_COLS] == 0)
    df["n_zero_digital"] = (df[DIGITAL_COLS] == 0).sum(axis=1).astype("int8")
    df["n_zero_total"] = zero_mask.sum(axis=1).astype("int8")
    df["no_digital"] = (df["n_zero_digital"] == 4).astype("int8")
    for c in DIGITAL_COLS:
        df["absent_" + c.split()[0].lower()] = (df[c] == 0).astype("int8")

    if zero_mode == "nan":
        df[RATING_COLS] = df[RATING_COLS].mask(zero_mask)

    # --- Group B: service aggregates ---------------------------------
    # computed on the 0-as-missing view regardless of zero_mode, so the
    # aggregates mean the same thing for every model
    r = df[RATING_COLS].mask(zero_mask)
    df["mean_rating"] = r.mean(axis=1)
    df["n_low"] = (r <= 2).sum(axis=1).astype("int8")
    df["n_high"] = (r >= 4).sum(axis=1).astype("int8")
    df["min_rating"] = r.min(axis=1)
    df["max_rating"] = r.max(axis=1)
    df["mean_digital"] = df[DIGITAL_COLS].mask(
        df[DIGITAL_COLS] == 0).mean(axis=1)
    df["mean_physical"] = df[PHYSICAL_COLS].mean(axis=1)

    # --- Group C: distance / delay / interaction ----------------------
    df["is_long_haul"] = (df["Flight Distance"] > 1200).astype("int8")
    df["is_business_travel"] = (df["Type of Travel"] == "Business travel").astype("int8")
    df["is_business_class"] = (df["Class"] == "Business").astype("int8")
    # the decisive interaction: personal travel is flat at ~0.10 across ALL
    # distances, business travel climbs 0.449 -> 0.780
    df["dist_x_business"] = df["Flight Distance"] * df["is_business_travel"]
    df["age_sq"] = df["Age"] ** 2
    df["age_65p"] = (df["Age"] > 65).astype("int8")

    df["total_delay"] = (df["Departure Delay in Minutes"]
                         + df["Arrival Delay in Minutes"])
    # 90.8% / 91.5% of delays are exactly 0; a true 0 is a distinct state
    df["dep_delay_free"] = (df["Departure Delay in Minutes"] == 0).astype("int8")
    df["arr_delay_free"] = (df["Arrival Delay in Minutes"] == 0).astype("int8")
    df["delay_x_class"] = df["total_delay"] * df["is_business_class"]

    return df


def add_bucket_columns(df):
    """One-hot style integer codes. Only used by models that cannot split
    categoricals natively AND benefit from explicit bins (MLP, XGBoost).

    NOTE: pd.cut(...) returns a Categorical, and Categorical.astype("int8")
    tries to cast the *category labels* ('a_18', 'd0_500', ...) to int and raises
    on pandas >= 2. `.cat.codes` is the correct way to get the integer bin index.
    """
    df = df.copy()
    df["age_bucket"] = pd.cut(df["Age"], bins=AGE_BINS,
                              labels=AGE_LABELS).cat.codes.astype("int8")
    df["dist_bucket"] = pd.cut(df["Flight Distance"], bins=DIST_BINS,
                               labels=DIST_LABELS).cat.codes.astype("int8")
    # cat.codes is -1 for values outside the bins. Age is 7-85 and Flight Distance
    # 67-4983, both fully inside the bin edges, so this should never fire — but a
    # -1 fed to a tree is a silent corruption, so clamp and let the caller assert.
    assert (df["age_bucket"] >= 0).all(), "Age outside AGE_BINS"
    assert (df["dist_bucket"] >= 0).all(), "Flight Distance outside DIST_BINS"
    df["n_zero_digital_cat"] = df["n_zero_digital"].astype("int8")
    return df


def build_mlp_features(df):
    """Heavy preprocessing for the neural net — see
    research/model_4_mlp_preprocessing_plan.md for the reasoning.

    One-hot EVERY rating over levels [0..5] so that 0 becomes its own state
    instead of the bottom of a monotone axis. This is the single most
    important step in the whole repo: fed raw numbers, an MLP learns the
    highest-signal feature backwards.

    New columns are accumulated in a dict and concatenated once — inserting
    120+ columns one at a time leaves the frame badly fragmented and is
    several times slower.
    """
    df = df.copy()

    nzd = (df[DIGITAL_COLS] == 0).sum(axis=1).astype("int8")
    new = {}
    new["n_zero_digital"] = nzd
    new["no_digital"] = (nzd == 4).astype("int8")

    # one-hot the 13 ratings, level 0 included
    for c in RATING_COLS:
        for lvl in range(6):
            new[f"{c}__{lvl}"] = (df[c] == lvl).astype("float32")

    # aggregates over the 0-as-missing view
    r = df[RATING_COLS].mask(df[RATING_COLS] == 0)
    new["mean_rating"] = r.mean(axis=1).astype("float32")
    new["n_low"] = (r <= 2).sum(axis=1).astype("float32")
    new["n_high"] = (r >= 4).sum(axis=1).astype("float32")
    new["min_rating"] = r.min(axis=1).astype("float32")
    new["max_rating"] = r.max(axis=1).astype("float32")
    new["mean_digital"] = df[DIGITAL_COLS].mask(
        df[DIGITAL_COLS] == 0).mean(axis=1).astype("float32")
    new["mean_physical"] = df[PHYSICAL_COLS].mean(axis=1).astype("float32")

    # one-hot the categoricals (Gender must not be ordinal — the ordering
    # would be fabricated)
    for c in CATS:
        for lvl in sorted(df[c].dropna().unique()):
            new[f"{c}__{lvl}"] = (df[c] == lvl).astype("float32")

    # explicit cross: Class x Type of Travel. Measured cell spread is
    # 0.095 -> 0.732, the largest categorical effect in the dataset.
    for cl in sorted(df["Class"].dropna().unique()):
        for tv in sorted(df["Type of Travel"].dropna().unique()):
            new[f"xt_{cl}_{tv}"] = ((df["Class"] == cl)
                                    & (df["Type of Travel"] == tv)).astype("float32")

    # the three cliffs, one-hot so each level gets a free weight
    for lvl in range(5):
        new[f"nzd__{lvl}"] = (nzd == lvl).astype("float32")
    age_b = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    for lab in AGE_LABELS:
        new[f"age__{lab}"] = (age_b == lab).astype("float32")
    dist_b = pd.cut(df["Flight Distance"], bins=DIST_BINS, labels=DIST_LABELS)
    for lab in DIST_LABELS:
        new[f"dist__{lab}"] = (dist_b == lab).astype("float32")

    is_bt = (df["Type of Travel"] == "Business travel")
    new["is_long_haul"] = (df["Flight Distance"] > 1200).astype("float32")
    new["is_business_travel"] = is_bt.astype("float32")
    new["dist_x_business"] = (df["Flight Distance"] * is_bt).astype("float32")
    new["age_sq"] = (df["Age"] ** 2).astype("float32")
    new["total_delay"] = (df["Departure Delay in Minutes"]
                          + df["Arrival Delay in Minutes"]).astype("float32")
    new["dep_delay_free"] = (df["Departure Delay in Minutes"] == 0).astype("float32")
    new["arr_delay_free"] = (df["Arrival Delay in Minutes"] == 0).astype("float32")
    new["arr_delay_missing"] = df["Arrival Delay in Minutes"].isna().astype("float32")

    out = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    # Two columns can still be NaN and MUST be filled before scaling:
    #   mean_digital  - NaN for the 2,811 all-zero-digital rows (mean of
    #                   an empty set); those rows carry no_digital=1
    #   total_delay   - NaN for the 292 rows missing Arrival Delay
    # Fill with 0 and let arr_delay_missing tell the net it was imputed.
    out["mean_digital"] = out["mean_digital"].fillna(0.0)
    out["total_delay"] = out["total_delay"].fillna(0.0)
    return out


MLP_DROP = [ID_COL, TARGET] + CATS + NUMS + RATING_COLS


def mlp_matrix(df):
    """Drop the raw columns the MLP must not see, returning the model matrix.

    Uses errors='ignore' because test.csv has no TARGET column — a plain
    drop() raises KeyError there and crashes the notebook on Kaggle.
    """
    return df.drop(columns=MLP_DROP, errors="ignore")
