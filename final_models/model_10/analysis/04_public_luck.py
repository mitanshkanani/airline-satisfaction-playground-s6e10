"""Model 10 analysis 4: how much can public-LB luck explain #1's lead (0.96200 vs a cluster at 0.96177-0.96185)?
Proxy: our own stacks of different families stand in for 'other teams'. Draw random 20% subsets of train
(public-sized, ~140k of 700k; the real public is ~60k of 300k, so we also draw 60k) and measure how far the public-subset AUC
difference between two stacks strays from their full difference. Then: best-of-N entries for a team with N diverse variants."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/final_models/"
y = pd.read_csv(ROOT + "../data/train.csv")["satisfaction"].astype(int).values
S = {"7a_lr": np.load(ROOT + "model_7/stage_a/outputs/oof_stack7a_lr.npy"),
     "8b_ctx": np.load(ROOT + "model_8/stage_b/outputs/oof_stack8b_xgb_meta_ctx.npy"),
     "9_lr": np.load(ROOT + "model_9/outputs/oof_stack9_lr.npy"),
     "m4": np.load(ROOT + "model_4/outputs/stack_oof_best.npy"),
     "m5a": np.load(ROOT + "model_5/stage_a/outputs/oof_best_A.npy")}
rk = {k: pd.Series(v).rank().values for k, v in S.items()}
full = {k: roc_auc_score(y, v) for k, v in S.items()}
rng = np.random.default_rng(0)
NPUB, DRAWS = 60000, 300
subs = [rng.choice(len(y), NPUB, replace=False) for _ in range(DRAWS)]
pub = {k: np.array([roc_auc_score(y[s], v[s]) for s in subs]) for k, v in S.items()}
print(f"public-sized subsets: {NPUB} rows, {DRAWS} draws")
ref = "7a_lr"
for k in S:
    c = np.corrcoef(rk[ref], rk[k])[0, 1]
    d = (pub[k] - pub[ref]) - (full[k] - full[ref])
    print(f"  {k:7s} full AUC {full[k]:.6f}  rank corr with 7a_lr {c:.5f}  sd of public diff vs 7a_lr {d.std():.6f}  max |dev| {np.abs(d).max():.6f}")
# best-of-N: a team submitting N variants of similar true quality keeps its best public score
pool = np.stack([pub[k] - full[k] for k in S])        # each row: a variant's public deviation per draw
sd_var = np.std(pool[:, :, None] - pool[:, None, :]) if False else None
d_team = (pub["m4"] - full["m4"]) - (pub["7a_lr"] - full["7a_lr"])
s = d_team.std()
for N in [1, 5, 16, 40]:
    sim = rng.normal(0, s, (20000, N)).max(1)
    print(f"  best of {N:2d} diverse entries: expected public lift {sim.mean():+.6f}, 95th pct {np.quantile(sim, .95):+.6f} (sd per entry {s:.6f})")
