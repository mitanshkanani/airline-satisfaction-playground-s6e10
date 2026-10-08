import warnings, time; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
import _shared_features as sf

tr = pd.read_csv('../data/train.csv')
y = sf.normalise_target(tr.satisfaction).values
F = sf.add_features(tr, 'nan')
X = F.drop(columns=[sf.ID_COL, sf.TARGET]).copy()
for c in sf.CATS:
    X[c] = X[c].astype('category')
cv = StratifiedKFold(5, shuffle=True, random_state=42)
FOLDS = list(cv.split(X, y))

def report(name, oof, t0):
    print(f'{name}: auc={roc_auc_score(y,oof):.6f} logloss={log_loss(y,oof):.6f} '
          f'acc={((oof>0.5)==y).mean():.6f} [{time.time()-t0:.0f}s]', flush=True)

# ---- XGBoost (GPU/CPU portable, 1 fold timing check first) ----
from xgboost import XGBClassifier
oof = np.zeros(len(y)); t0 = time.time()
for k, (tr_i, va_i) in enumerate(FOLDS):
    m = XGBClassifier(n_estimators=3000, learning_rate=0.05, max_depth=8,
                      subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                      min_child_weight=20, tree_method='hist', eval_metric='logloss',
                      early_stopping_rounds=200, n_jobs=-1, verbosity=0)
    m.fit(X.iloc[tr_i], y[tr_i], eval_set=[(X.iloc[va_i], y[va_i])], verbose=False)
    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
    print(f'  xgb fold{k} best_iter={m.best_iteration}', flush=True)
report('XGB', oof, t0)
np.save('_oof_xgb.npy', oof.astype(np.float32))
