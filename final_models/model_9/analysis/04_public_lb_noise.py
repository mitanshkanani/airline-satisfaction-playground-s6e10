"""Model 9 analysis 4: how noisy is a 20% public split for the difference between two
strong stacks? Uses 7A pure LR vs 8B blend OOF (true CV gap ~0.000008)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
y = pd.read_csv(ROOT + "data/train.csv", usecols=["satisfaction"])["satisfaction"].astype(int).values
a = np.load(ROOT + "final_models/model_7/stage_a/outputs/oof_stack7a_lr.npy")
o = ROOT + "final_models/model_8/stage_b/outputs/"
b = 0.8 * np.load(o + "oof_stack8b_lr.npy") + 0.2 * np.load(o + "oof_stack8b_xgb_meta_ctx.npy")
print(f"full OOF: 7A-LR {roc_auc_score(y,a):.6f}  8B-blend {roc_auc_score(y,b):.6f}  corr {np.corrcoef(a,b)[0,1]:.5f}")
rng = np.random.default_rng(0); n = 60000  # ~20% of the ~300k test rows
d, lvl = [], []
for _ in range(300):
    i = rng.choice(len(y), n, replace=False)
    d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])); lvl.append(roc_auc_score(y[i], a[i]))
d = np.array(d)
print(f"public-sized diff 7A-8B: mean {d.mean():+.6f} sd {d.std():.6f}; P(7A shows ahead) {np.mean(d>0):.2f}")
print(f"absolute public AUC of one model: sd {np.std(lvl):.6f}")
