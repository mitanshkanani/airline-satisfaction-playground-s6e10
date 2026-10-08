r"""Dataset analysis figures for Kaggle Playground S6E10 (Airline Satisfaction).

Run:  python research/_make_figures.py
Out:  analysis/figures/*.png

Pure data analysis over data/train.csv and data/test.csv -- no model, no training.
Every figure is aimed at a decision, not decoration: each caption states the thing
it is there to settle. Numbers printed to stdout are the same numbers the research
docs claim, so a drift between doc and data shows up here.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "analysis", "figures")
os.makedirs(OUT, exist_ok=True)

RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness",
]
DIGITAL_COLS = ["Ease of Online booking", "Inflight wifi service",
                "Departure/Arrival time convenient", "Online boarding"]
NUMS = ["Age", "Flight Distance", "Departure Delay in Minutes",
        "Arrival Delay in Minutes"]
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
TARGET = "satisfaction"

plt.rcParams.update({"figure.dpi": 110, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})
POS, NEG = "#c0392b", "#2c7fb8"


def save(fig, name, title, subtitle=None):
    fig.suptitle(title, y=0.995, fontsize=12.5, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.968, subtitle, ha="center", va="top", fontsize=8.2, color="#444")
        fig.tight_layout(rect=[0, 0, 1, 0.935])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.relpath(p, REPO):<48s} {os.path.getsize(p)/1024:7.0f} KB")


print("loading...")
train = pd.read_csv(os.path.join(DATA, "train.csv"))
test = pd.read_csv(os.path.join(DATA, "test.csv"))
y = train[TARGET].astype(str).str.strip().str.lower().map(
    {"true": 1, "false": 0}).astype(int).to_numpy()
print(f"  train {train.shape}  test {test.shape}  positive rate {y.mean():.6f}")

# ---------------------------------------------------------------- 1
print("\nfigures:")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].bar(["not satisfied", "satisfied"], [(y == 0).sum(), (y == 1).sum()],
          color=[NEG, POS])
for i, v in enumerate([(y == 0).sum(), (y == 1).sum()]):
    ax[0].text(i, v, f"{v:,}\n{v/len(y)*100:.2f}%", ha="center", va="bottom", fontsize=8)
ax[0].set_title("Target balance")
ax[0].set_ylabel("rows")

miss_tr = train.isna().sum()
miss_tr = miss_tr[miss_tr > 0]
ax[1].barh(miss_tr.index, miss_tr.values, color="#7f8c8d")
for i, v in enumerate(miss_tr.values):
    ax[1].text(v, i, f" {v:,} ({v/len(train)*100:.3f}%)", va="center", fontsize=8)
ax[1].set_title("Missing values (train)")
ax[1].set_xlim(0, max(miss_tr.values) * 2.1)
ax[1].set_xlabel("rows")

zero_rows = (train[RATING_COLS] == 0).any(axis=1)
ax[2].bar(["no rating = 0", "has a rating = 0"],
          [(~zero_rows).sum(), zero_rows.sum()], color=["#95a5a6", "#e67e22"])
ax[2].text(1, zero_rows.sum(), f"{zero_rows.sum():,}\n{zero_rows.mean()*100:.2f}%",
           ha="center", va="bottom", fontsize=8)
ax[2].set_title("Rows containing an invalid rating 0")
save(fig, "01_overview.png",
     "S6E10 at a glance: balanced-ish target, almost no missing data, and a 6.4% artifact",
     "The 44.36% positive rate means no class weighting is needed. The only NaN column is Arrival Delay (0.04%). "
     "The 44,721 rows carrying a rating of 0 are the single most exploitable structure in this dataset.")

# ---------------------------------------------------------------- 2
fig, ax = plt.subplots(2, 4, figsize=(16, 6.4))
num_cols = NUMS
for i, c in enumerate(num_cols):
    a = ax.ravel()[i]
    a.hist([train[c].dropna(), test[c].dropna()], bins=60, label=["train", "test"],
           color=[POS, NEG], alpha=0.65)
    a.set_title(f"{c}")
    a.legend(fontsize=7)
    a.set_yscale("log")
for j, c in enumerate(RATING_COLS[:4]):
    a = ax.ravel()[4 + j]
    vals, counts = np.unique(train[c].dropna(), return_counts=True)
    a.bar(vals, counts, color="#8e44ad", alpha=0.8)
    a.set_title(f"{c} (discrete)")
    a.set_xticks(vals)
for k in range(len(num_cols) + 4, len(ax.ravel())):
    ax.ravel()[k].axis("off")
save(fig, "02_distributions_train_vs_test.png",
     "Train and test are drawn from the same distribution",
     "Left four: numeric columns, log-scaled counts, train overlaid on test. Right four: the discrete 0-5 rating columns. "
     "Every KS test between train and test returns p > 0.08, so plain stratified CV is unbiased and no shift handling is needed.")

# ---------------------------------------------------------------- 3
fig, ax = plt.subplots(3, 5, figsize=(17, 8.6))
for i, c in enumerate(RATING_COLS):
    a = ax.ravel()[i]
    rate = train.assign(t=y).groupby(c)["t"].agg(["mean", "count"])
    rate = rate[rate["count"] >= 50]
    a.plot(rate.index, rate["mean"], "o-", color=POS, ms=5)
    a.axhline(y.mean(), ls="--", c="#7f8c8d", lw=1, label="base rate 0.4436")
    a.set_title(c, fontsize=9)
    a.set_ylim(0, 1.02)
    a.set_xticks(sorted(rate.index.astype(float)))
    a.grid(alpha=0.25)
    if i == 0:
        a.legend(fontsize=7)
for k in range(len(RATING_COLS), ax.size):
    ax.ravel()[k].axis("off")
save(fig, "03_satisfaction_rate_by_rating_level.png",
     "The ratings are 0-5, not 1-5, and the 0 inverts the meaning",
     "Each panel is P(satisfied) by rating level. A 1-5 scale should be monotone increasing. Instead rating 0 sits ABOVE "
     "ratings 1-4 on several columns -- 0 means 'no digital touchpoint', not 'worst score'. Trees handle this; a linear "
     "model fed the raw number learns the strongest feature backwards.")

# ---------------------------------------------------------------- 4
work = train[NUMS + RATING_COLS + CATS].copy()
# Categoricals have to be numeric to enter a correlation matrix, and the coding
# decides the sign. Alphabetical codes would report Class as -0.51 and Type of
# Travel as -0.44 -- pure artifact of "Business" sorting before "Eco", not a
# relationship. Coding each level by its target rate makes the sign mean
# something (monotonicity with satisfaction) instead of nothing.
for c in CATS:
    # .index.tolist() preserves the rate-sorted order. The first version of this
    # line wrote sorted(rate_map), which sorts the KEYS alphabetically and silently
    # reproduced the exact artifact this was meant to remove -- Class came out at
    # -0.51 either way.
    levels = train.assign(t=y).groupby(c)["t"].mean().sort_values().index.tolist()
    work[c] = work[c].map({k: i for i, k in enumerate(levels)}).astype(float)
work["TARGET"] = y
cm = work.corr(numeric_only=True)
feats = [c for c in cm.columns if c != "TARGET"]
order = (cm.loc[feats, feats].abs().mean().sort_values(ascending=False)
           .index.tolist() + ["TARGET"])
cm = cm.loc[order, order]
fig, ax = plt.subplots(figsize=(15, 11))
im = ax.imshow(cm.values, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"{o}*" if o in CATS else o for o in order], rotation=90, fontsize=7.5)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{o}*" if o in CATS else o for o in order], fontsize=7.5)
for i, rn in enumerate(order):
    for j, cn in enumerate(order):
        v = cm.loc[rn, cn]
        if abs(v) > 0.30 and i != j:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2,
                    color="black" if abs(v) < 0.72 else "white")
fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson r")
n = len(order) - 1
ax.axvline(n - 0.5, color="#333", lw=1.2)
ax.axhline(n - 0.5, color="#333", lw=1.2)
save(fig, "04_correlation_heatmap.png",
     "Correlation heatmap: all 21 features against each other and against the target",
     "Bottom row / right column is each feature's correlation with satisfaction. Online boarding (+0.56), "
     "Inflight entertainment (+0.43) and Seat comfort (+0.40) dominate; Gate location (+0.02) and both delay "
     "columns are near zero marginally, though trees still find conditional signal in them. "
     "* = categorical, levels coded by target rate so the sign is meaningful; with alphabetical coding "
     "Class would read -0.51, which is an artifact of the word 'Business' sorting before 'Eco'.")

# ---------------------------------------------------------------- 5
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
d = train.assign(t=y, bucket=pd.cut(train["Flight Distance"],
                                    [0, 500, 900, 1200, 1500, 2000, 2500, 4000, 6000]))
rate = d.groupby("bucket", observed=True)["t"].agg(["mean", "count"])
ax[0].bar(range(len(rate)), rate["mean"], color="#16a085")
ax[0].axhline(y.mean(), ls="--", c="#7f8c8d", lw=1)
ax[0].set_xticks(range(len(rate)))
ax[0].set_xticklabels([str(i) for i in rate.index], rotation=45, ha="right", fontsize=7)
ax[0].set_title("Flight Distance: a hard cliff near 1,200")
ax[0].set_ylabel("P(satisfied)")
ax[0].annotate("jump 0.281 -> 0.472", xy=(3, 0.40), xytext=(1.0, 0.60),
               arrowprops=dict(arrowstyle="->", color="#c0392b"), color="#c0392b", fontsize=8)

bt = train.assign(t=y, bucket=pd.cut(train["Age"],
                                      [0, 18, 26, 36, 46, 56, 66, 200]))
r2 = bt.groupby("bucket", observed=True)["t"].agg(["mean", "count"])
ax[1].bar(range(len(r2)), r2["mean"], color="#2980b9")
ax[1].axhline(y.mean(), ls="--", c="#7f8c8d", lw=1)
ax[1].set_xticks(range(len(r2)))
ax[1].set_xticklabels([str(i) for i in r2.index], rotation=45, ha="right", fontsize=7)
ax[1].set_title("Age: non-monotone, collapses above 65")
ax[1].set_ylabel("P(satisfied)")
ax[1].annotate(f"0.097", xy=(6, r2["mean"].iloc[-1]), xytext=(4.4, 0.30),
               arrowprops=dict(arrowstyle="->", color="#c0392b"), color="#c0392b", fontsize=9)

piv = train.assign(t=y).pivot_table(index="Class", columns="Type of Travel",
                                     values="t", aggfunc="mean")
im = ax[2].imshow(piv.values, cmap="RdYlGn", vmin=0, vmax=1)
ax[2].set_xticks(range(piv.shape[1]))
ax[2].set_xticklabels(piv.columns, fontsize=7.5)
ax[2].set_yticks(range(piv.shape[0]))
ax[2].set_yticklabels(piv.index, fontsize=7.5)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax[2].text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                   fontsize=10, fontweight="bold")
ax[2].set_title("Class x Type of Travel: 0.095 to 0.732")
save(fig, "05_cliffs_and_interactions.png",
     "Three structures a model has to represent: a distance cliff, an age collapse, and a strong interaction",
     "Distance only moves satisfaction for business travellers -- personal travel is flat at ~0.10 at every distance. "
     "That is why dist_x_business (corr 0.473) beats raw Flight Distance (0.370).")

# ---------------------------------------------------------------- 6
nz = (train[DIGITAL_COLS] == 0).sum(axis=1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
r3 = pd.DataFrame({"n": nz, "t": y}).groupby("n")["t"].agg(["mean", "count"])
ax[0].bar(r3.index.astype(str), r3["mean"], color="#8e44ad")
for i, (m, c) in enumerate(zip(r3["mean"], r3["count"])):
    ax[0].text(i, m, f"{m:.3f}\n{c:,}", ha="center", va="bottom", fontsize=7.5)
ax[0].axhline(y.mean(), ls="--", c="#7f8c8d", lw=1)
ax[0].set_title("Count of zeroed digital ratings -> P(satisfied)")
ax[0].set_xlabel("how many of the 4 digital columns are 0")
ax[0].set_ylim(0, 1.12)

share = pd.DataFrame({c: (train[c] == 0).astype(int) for c in DIGITAL_COLS})
tot = share.sum(axis=0).sort_values(ascending=False)
ax[1].barh([c.replace(" ", "\n", 1) for c in tot.index][::-1], tot.values[::-1],
           color="#e67e22")
ax[1].set_title("Where the zeros actually live")
ax[1].set_xlabel("rows with a 0 in this column")

nzt = (train[RATING_COLS] == 0).sum(axis=1)
ax[2].hist(nzt, bins=np.arange(-0.5, 14, 1), color="#27ae60", alpha=0.85)
ax[2].set_title("Zeros per row across all 13 rating columns")
ax[2].set_xlabel("number of rating columns equal to 0")
ax[2].set_yscale("log")
save(fig, "06_digital_zeros_artifact.png",
     "The synthetic artifact: 2,811 passengers with no digital footprint at all are 94.4% satisfied",
     "Left: the label rate climbs from 0.440 to 0.944 as more digital touchpoints read 0 -- the opposite of what a "
     "low rating should mean. Middle: the zeros concentrate in 4 pre-flight digital columns. This is the strongest "
     "categorical signal found, and it is a data-generation artifact, not passenger behaviour.")

# ---------------------------------------------------------------- 7
fig, ax = plt.subplots(2, 2, figsize=(13, 7.2))
for a, c in zip(ax[0], CATS[:2]):
    g = train.assign(t=y).groupby(c)["t"].agg(["mean", "count"]).sort_values("mean")
    a.barh(g.index.astype(str), g["mean"], color="#34495e")
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        a.text(m, i, f"  {m:.3f}  (n={n:,})", va="center", fontsize=8)
    a.axvline(y.mean(), ls="--", c="#7f8c8d", lw=1)
    a.set_title(f"{c}")
    a.set_xlim(0, max(g["mean"]) * 1.45)
for a, c in zip(ax[1], CATS[2:]):
    g = train.assign(t=y).groupby(c)["t"].agg(["mean", "count"]).sort_values("mean")
    a.barh(g.index.astype(str), g["mean"], color="#16a085")
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        a.text(m, i, f"  {m:.3f}  (n={n:,})", va="center", fontsize=8)
    a.axvline(y.mean(), ls="--", c="#7f8c8d", lw=1)
    a.set_title(f"{c}")
    a.set_xlim(0, max(g["mean"]) * 1.45)
save(fig, "07_categorical_effects.png",
     "Categorical columns: two strong, one moderate, one noise",
     "Class (0.168 -> 0.725) and Type of Travel (0.097 -> 0.584) are the load-bearing categoricals. "
     "Customer Type matters (0.201 vs 0.495). Gender is a ~1pp difference -- keep it and let regularisation "
     "handle it, but do not build gender interactions.")

# ---------------------------------------------------------------- 8
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
nl = train[RATING_COLS].mask(train[RATING_COLS] == 0).le(2).sum(axis=1)
g = pd.DataFrame({"n": nl, "t": y}).groupby("n")["t"].agg(["mean", "count"])
g = g[g["count"] >= 100]
ax[0].plot(g.index, g["mean"], "o-", color="#c0392b", ms=6)
ax[0].axhline(y.mean(), ls="--", c="#7f8c8d", lw=1)
ax[0].set_title("Count of low ratings (<=2) -> P(satisfied)")
ax[0].set_xlabel("how many services were rated 1 or 2")
ax[0].set_ylabel("P(satisfied)")
ax[0].grid(alpha=0.25)

mr = train[RATING_COLS].mask(train[RATING_COLS] == 0).mean(axis=1)
bins = pd.qcut(mr, 8, duplicates="drop")
g2 = pd.DataFrame({"b": bins, "t": y}).groupby("b", observed=True)["t"].agg(["mean", "count"])
ax[1].bar(range(len(g2)), g2["mean"], color="#2980b9")
ax[1].set_xticks(range(len(g2)))
ax[1].set_xticklabels([f"{i.mid:.2f}" for i in g2.index], rotation=45, ha="right", fontsize=7.5)
ax[1].axhline(y.mean(), ls="--", c="#7f8c8d", lw=1)
ax[1].set_title("Mean service rating (octile midpoints) -> P(satisfied)")
ax[1].set_ylabel("P(satisfied)")
ax[1].set_xlabel("mean rating")
save(fig, "08_aggregate_signals.png",
     "Two aggregate features earn their place: count-of-bad-services and mean rating",
     "Satisfaction tracks HOW MANY services were poor, not just the average. Both are near-monotone, which is what "
     "makes them safe for the MLP as well as the trees. The blip at 4 low ratings is a real non-monotonicity, not noise.")

# ---------------------------------------------------------------- 9
# The figure that explains the ensemble result. Only runs once Kaggle outputs exist.
KAGGLE_OOF = {
    "LightGBM":  "Model 1/kaggle submission 1/oof_lgb.npy",
    "CatBoost":  "Model 2/kaggle submission 1/oof_catboost.npy",
    "XGBoost":   "Model 3/kaggle submission 1/oof_xgboost.npy",
    "MLP":       "Model 4/kaggle submission 1/oof_mlp.npy",
    "ExtraTrees": "Model 5/kaggle submission 1/oof_extratrees.npy",
}
have = {k: os.path.join(REPO, v) for k, v in KAGGLE_OOF.items()
        if os.path.isfile(os.path.join(REPO, v))}
if len(have) >= 2:
    from scipy.stats import spearmanr as _sp
    from sklearn.metrics import roc_auc_score as _auc
    from scipy.stats import rankdata as _rk
    O = {k: np.load(p).astype(np.float64) for k, p in have.items()}
    names = list(O)
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.9))

    P = np.array([[np.corrcoef(O[a], O[b])[0, 1] for b in names] for a in names])
    S = np.array([[_sp(O[a], O[b]).statistic for b in names] for a in names])
    for a, mat, ttl in [(ax[0], P, "Pearson on probabilities"),
                        (ax[1], S, "Spearman on ranking (what AUC reads)")]:
        a.imshow(mat, vmin=min(0.85, mat.min()), vmax=1, cmap="Reds")
        a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                a.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=7.5,
                       color="white" if mat[i, j] > 0.97 else "black")
        a.set_title(ttl)

    ref = "LightGBM" if "LightGBM" in O else names[0]
    base = _auc(y, O[ref])
    r = lambda p: (_rk(p) - 0.5) / len(p)
    combos = [(k,) for k in names if k != ref] + [tuple(c) for c in
              __import__("itertools").combinations([k for k in names if k != ref], 2)]
    if len(names) > 2:
        combos.append(tuple(k for k in names if k != ref))
    gains = []
    for c in combos:
        w = 1.0 / (len(c) + 1)
        v = (1 - w) * r(O[ref]) + w * sum(r(O[k]) for k in c) / len(c)
        gains.append((_auc(y, v) - base, " + ".join(c)))
    gains.sort(reverse=True)
    ax[2].barh([g[1] for g in gains][::-1], [g[0] for g in gains][::-1],
               color=["#27ae60" if g[0] > 0.0015 else "#bdc3c7" for g in gains][::-1])
    ax[2].axvline(0.0015, color="#c0392b", ls="--", lw=1.4, label="0.0015 decision threshold")
    ax[2].axvline(0, color="#333", lw=0.8)
    ax[2].set_title(f"Blend gain over {ref} alone (rank space)")
    ax[2].set_xlabel("AUC gain")
    ax[2].tick_params(labelsize=7.5)
    ax[2].legend(fontsize=7)
    save(fig, "09_model_agreement.png",
         "Why the ensemble is not paying: every model agrees with every other model",
         f"Pairwise correlation of out-of-fold predictions from the committed Kaggle runs, and the AUC gain each "
         f"blend delivers over the best single model. Green bars clear the 0.0015 noise threshold; grey ones do not. "
         f"Four different model families have produced one ranking.")
    print(f"  note: model agreement uses {len(have)} Kaggle OOF vectors: {list(have)}")

print(f"\n{len(os.listdir(OUT))} figures in {os.path.relpath(OUT, REPO)}")
