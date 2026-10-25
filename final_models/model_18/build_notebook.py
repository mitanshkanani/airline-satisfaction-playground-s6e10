"""Builds Final_Model_18A_GreatSurrogate.ipynb.

Idea (from the S6E9 2nd-place write-up): the competition rows look LLM-generated (every value is copied from the
original survey, arrival delay == departure delay on 87% of rows, delays collapsed to 0). If an LLM fine-tuned on the
original 129,880 rows wrote the synthetic rows, then a small GPT-2 fine-tuned ONLY on the original rows (GReaT style,
"column is value", random column order, label last) approximates the generator's own P(label | row) without seeing
a single competition label. Its log-odds is a label-free feature for train and test.

Stage 1 (GPU): fine-tune distilgpt2 on the original rows (time-capped), score train+test in K column orders.
Stage 2 (GPU): honest gate on the seed-42 folds: XGBoost base features vs base + surrogate log-odds.
Outputs: oof_extra_great_llr.npy / test_extra_great_llr.npy (raw log-odds), oof_extra_xgb_llr.npy / test_extra_xgb_llr.npy.
Run: python build_notebook.py
"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 18A - GPT-2 generator surrogate (GReaT style), trained on the ORIGINAL data only
distilgpt2 is fine-tuned on the 129,880 original survey rows written as text (`Age is 25, Class is Eco, ...,
satisfaction is satisfied`), random column order, label last. For every competition row we read
log P(" satisfied") - log P(" neutral") at the label position, averaged over K column orders.
No competition label is used, so the same value is valid for train (as an out-of-fold feature) and test.
""")

code(r'''
import os, glob, json, time, math, random, traceback, threading, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")
TRAIN_BUDGET_S = 60 * 60          # hard cap for fine-tuning
SCORE_DEADLINE_S = 2.6 * 3600     # skip extra column orders after this
def tick(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
def err(name):
    (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc()[-2000:])
RES = {}
def save_res(): json.dump(RES, open(OUT / "results_m18a.json", "w"), indent=1, default=str)

COMP = str(Path(sorted(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True))[0]).parent)
tr = pd.read_csv(f"{COMP}/train.csv", dtype=str); te = pd.read_csv(f"{COMP}/test.csv", dtype=str)
y = tr["satisfaction"].astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "satisfied"]).astype(int).values
NTR, NTE = len(tr), len(te)
assert 0.3 < y.mean() < 0.6, y.mean()
FEATS = [c for c in tr.columns if c not in ("id", "satisfaction")]
og = []
for p in glob.glob("/kaggle/input/**/*.csv", recursive=True):
    if p.startswith(COMP): continue
    try:
        h = pd.read_csv(p, nrows=2)
        if "Inflight service" in h.columns and "satisfaction" in h.columns: og.append(pd.read_csv(p, dtype=str)); tick(f"original file {p}")
    except Exception: pass
og = pd.concat(og, ignore_index=True)
assert 120000 < len(og) < 140000, len(og)
assert all(c in og.columns for c in FEATS)
og_y = (og["satisfaction"].str.strip() == "satisfied").astype(int).values
tick(f"train {NTR} test {NTE} original {len(og)} (sat rate {og_y.mean():.3f}); {len(FEATS)} feature columns")
# folds: seed-42 StratifiedKFold, checked against Model 1's saved fold ids when attached
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fid = np.zeros(NTR, int)
for k, (a, b) in enumerate(FOLDS): fid[b] = k
fp = glob.glob("/kaggle/input/**/fold_ids_m1.npy", recursive=True)
if fp: assert (np.load(fp[0]) == fid).all(), "fold mismatch"; tick("folds == fold_ids_m1.npy")
import torch
NGPU = torch.cuda.device_count(); tick(f"GPUs: {NGPU} {[torch.cuda.get_device_name(i) for i in range(NGPU)]}")
''')

md("## 1. Text rows and tokenizer")
code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM
MID = None
for cand in ["distilbert/distilgpt2", "distilgpt2"]:
    try:
        tok = AutoTokenizer.from_pretrained(cand); MID = cand; break
    except Exception: err("tokenizer_" + cand.replace("/", "_"))
assert MID is not None
EOS = tok.eos_token_id
TOK_SAT = tok(" satisfied", add_special_tokens=False)["input_ids"]
TOK_NEU = tok(" neutral or dissatisfied", add_special_tokens=False)["input_ids"]
tick(f"model {MID}; ' satisfied' -> {TOK_SAT}, ' neutral or dissatisfied' -> {TOK_NEU}")
assert TOK_SAT[0] != TOK_NEU[0]
LAB = {1: " satisfied", 0: " neutral or dissatisfied"}

def vals(df):   # exact CSV strings, NaN written as 'nan' (both datasets use the same convention)
    return {c: df[c].fillna("nan").astype(str).str.strip().values.astype(object) for c in FEATS}
OGV, TRV, TEV = vals(og), vals(tr), vals(te)

def texts_fixed(V, cols, n):
    acc = np.full(n, "", dtype=object)
    for c in cols: acc = acc + (c + " is ") + V[c] + ", "
    return list(acc + "satisfaction is")

def texts_random(V, idx, rng):
    out = []
    cols = np.array(FEATS, dtype=object)
    for i in idx:
        perm = rng.permutation(len(FEATS))
        out.append(", ".join(f"{cols[j]} is {V[cols[j]][i]}" for j in perm) + ", satisfaction is")
    return out
ex = texts_fixed(TRV, FEATS, NTR)[:1][0]
L0 = len(tok(ex)["input_ids"]); tick(f"example ({L0} tokens): {ex[:300]}")
RES.update(model=MID, tokens_per_row=L0); save_res()
''')

md("## 2. Fine-tune on the original rows (5,000 held out to watch the fit)")
code(r'''
rng = np.random.default_rng(0)
perm_og = rng.permutation(len(og)); HO = perm_og[:5000]; FIT = perm_og[5000:]
dev0 = torch.device("cuda:0")
model = AutoModelForCausalLM.from_pretrained(MID).to(dev0)
model.config.pad_token_id = EOS
BS, LR, EPOCHS = 64, 5e-5, 4
steps_per_epoch = math.ceil(len(FIT) / BS); total_steps = EPOCHS * steps_per_epoch
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
warm = int(0.02 * total_steps)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, 1 - s / total_steps))
scaler = torch.cuda.amp.GradScaler()

def pad(batch, dev):
    L = max(len(b) for b in batch)
    ids = torch.full((len(batch), L), EOS, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch): ids[i, :len(b)] = torch.tensor(b); att[i, :len(b)] = 1
    return ids.to(dev, non_blocking=True), att.to(dev, non_blocking=True)

@torch.no_grad()
def score_ids(mdl, enc, dev, bsz=384):
    """log P(first token of ' satisfied') - log P(first token of ' neutral ...') at the label position."""
    mdl.eval(); n = len(enc); out = np.zeros(n, np.float32)
    order = np.argsort([len(e) for e in enc], kind="stable")
    for s in range(0, n, bsz):
        ix = order[s:s + bsz]; ids, att = pad([enc[i] for i in ix], dev)
        with torch.autocast("cuda", dtype=torch.float16):
            h = mdl.transformer(input_ids=ids, attention_mask=att).last_hidden_state
        last = att.sum(1) - 1
        hl = h[torch.arange(len(ix), device=dev), last]
        lp = torch.log_softmax(mdl.lm_head(hl).float(), -1)
        out[ix] = (lp[:, TOK_SAT[0]] - lp[:, TOK_NEU[0]]).cpu().numpy()
    return out

def holdout_auc(mdl):
    enc = tok(texts_fixed({c: OGV[c][HO] for c in FEATS}, FEATS, len(HO)), add_special_tokens=False)["input_ids"]
    return float(roc_auc_score(og_y[HO], score_ids(mdl, enc, dev0)))

t_train = time.time(); step = 0; stop = False; HIST = []
try:
    for ep in range(EPOCHS):
        model.train()
        txt = texts_random(OGV, FIT, rng)
        txt = [t + LAB[int(og_y[i])] for t, i in zip(txt, FIT)]
        enc = tok(txt, add_special_tokens=False)["input_ids"]
        order = rng.permutation(len(enc)); run = 0.0
        for s in range(0, len(enc), BS):
            batch = [enc[i] + [EOS] for i in order[s:s + BS]]
            ids, att = pad(batch, dev0)
            labels = ids.masked_fill(att == 0, -100)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item(); step += 1
            if step % 500 == 0: tick(f"ep {ep} step {step}/{total_steps} loss {run:.4f} ({(time.time() - t_train) / step:.3f}s/step)")
            if time.time() - t_train > TRAIN_BUDGET_S: stop = True; break
        a = holdout_auc(model); HIST.append(dict(epoch=ep, step=step, loss=run, holdout_auc=a))
        tick(f"epoch {ep} done: loss {run:.4f}, original hold-out AUC {a:.6f}")
        RES["train_hist"] = HIST; save_res()
        if stop: tick("training time cap reached"); break
except Exception:
    err("train")
RES["train_minutes"] = round((time.time() - t_train) / 60, 1); save_res()
''')

md("## 3. Score every competition row in K column orders (both GPUs)")
code(r'''
models = [model]
if NGPU > 1:
    m1 = copy.deepcopy(model).to(torch.device("cuda:1")); models.append(m1)
ORDERS = [list(FEATS)] + [list(np.array(FEATS)[np.random.default_rng(100 + k).permutation(len(FEATS))]) for k in range(2)]
LLR_TR, LLR_TE = [], []
def score_all(texts, chunk=100000):
    """Tokenize and score in chunks (keeps RAM low); each chunk is split across the GPUs."""
    out = np.zeros(len(texts), np.float32)
    for c0 in range(0, len(texts), chunk):
        enc = tok(texts[c0:c0 + chunk], add_special_tokens=False)["input_ids"]
        n = len(enc); parts = np.array_split(np.arange(n), len(models)); res = [None] * len(models)
        def run(j):
            dev = next(models[j].parameters()).device
            res[j] = score_ids(models[j], [enc[i] for i in parts[j]], dev)
        th = [threading.Thread(target=run, args=(j,)) for j in range(len(models))]
        [t.start() for t in th]; [t.join() for t in th]
        for j, p in enumerate(parts): out[c0 + p] = res[j]
        del enc
    return out
for k, cols in enumerate(ORDERS):
    if k > 0 and time.time() - T0 > SCORE_DEADLINE_S: tick(f"deadline: skipping order {k}"); break
    try:
        ts = time.time()
        a = score_all(texts_fixed(TRV, cols, NTR))
        b = score_all(texts_fixed(TEV, cols, NTE))
        LLR_TR.append(a); LLR_TE.append(b)
        auc = float(roc_auc_score(y, a)); RES[f"order{k}_auc"] = auc
        tick(f"order {k}: train AUC {auc:.6f}  ({(time.time() - ts) / 60:.1f} min)")
        np.save(OUT / f"llr_order{k}_train.npy", a); np.save(OUT / f"llr_order{k}_test.npy", b); save_res()
    except Exception:
        err(f"score_order{k}")
LLR_TR = np.mean(LLR_TR, 0); LLR_TE = np.mean(LLR_TE, 0)
RES["llr_mean_auc"] = float(roc_auc_score(y, LLR_TR)); RES["n_orders"] = len(ORDERS)
tick(f"surrogate log-odds (mean of orders): train AUC {RES['llr_mean_auc']:.6f}")
np.save(OUT / "oof_extra_great_llr.npy", LLR_TR.astype(np.float32)); np.save(OUT / "test_extra_great_llr.npy", LLR_TE.astype(np.float32))
save_res()
del models
if NGPU > 1: del m1
torch.cuda.empty_cache()
''')

md("""
## 4. Honest gate: does the surrogate add information to a strong tree model?
Same seed-42 folds, same XGBoost settings. Base = raw columns + value counts + original-data teacher
(LightGBM fit on the original rows only) + fold-safe target encoding of Flight Distance (the route id).
Variant = base + surrogate log-odds. Only the difference matters.
""")
code(r'''
import xgboost as xgb, lightgbm as lgb
from sklearn.preprocessing import TargetEncoder
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = [c for c in FEATS if c not in CATS]
allc = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
cats_map = {c: {v: i for i, v in enumerate(sorted(allc[c].dropna().unique()))} for c in CATS}
def enc_frame(df):
    X = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in NUMS})
    for c in CATS: X[c] = df[c].map(cats_map[c]).astype(float)
    return X
XTR, XTE, XOG = enc_frame(tr), enc_frame(te), enc_frame(og)
for c in ["Flight Distance", "Age", "Departure Delay in Minutes", "Arrival Delay in Minutes"]:
    vc = pd.concat([XTR[c], XTE[c]]).value_counts()
    XTR[c + "_cnt"] = XTR[c].map(vc).astype(float); XTE[c + "_cnt"] = XTE[c].map(vc).astype(float)
try:
    teach = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1).fit(XOG[NUMS + CATS], og_y)
    XTR["og_teacher"] = teach.predict_proba(XTR[NUMS + CATS])[:, 1]; XTE["og_teacher"] = teach.predict_proba(XTE[NUMS + CATS])[:, 1]
    RES["og_teacher_auc"] = float(roc_auc_score(y, XTR["og_teacher"])); RES["corr_llr_teacher"] = float(np.corrcoef(LLR_TR, np.log(XTR["og_teacher"] / (1 - XTR["og_teacher"])))[0, 1])
    tick(f"original teacher AUC {RES['og_teacher_auc']:.6f}; corr(llr, teacher logit) {RES['corr_llr_teacher']:.4f}")
except Exception: err("teacher")
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=8, learning_rate=0.04,
         subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0, max_bin=1024)
def run_xgb(extra, tag):
    oof = np.zeros(NTR); pt = np.zeros(NTE); fa = []
    for k, (a, b) in enumerate(FOLDS):
        Xa, Xb, Xt = XTR.iloc[a].copy(), XTR.iloc[b].copy(), XTE.copy()
        te_ = TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=0)
        Xa["fd_te"] = te_.fit_transform(Xa[["Flight Distance"]], y[a]).ravel()
        Xb["fd_te"] = te_.transform(Xb[["Flight Distance"]]).ravel(); Xt["fd_te"] = te_.transform(Xt[["Flight Distance"]]).ravel()
        for nm, (vtr, vte) in extra.items():
            Xa[nm] = vtr[a]; Xb[nm] = vtr[b]; Xt[nm] = vte
        da = xgb.DMatrix(Xa, label=y[a]); db = xgb.DMatrix(Xb, label=y[b])
        bst = xgb.train(P, da, 6000, evals=[(db, "v")], early_stopping_rounds=200, verbose_eval=False)
        oof[b] = bst.predict(db, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
        pt += bst.predict(xgb.DMatrix(Xt), iteration_range=(0, bst.best_iteration + 1), output_margin=True) / 5
        fa.append(float(roc_auc_score(y[b], oof[b])))
    auc = float(roc_auc_score(y, oof)); RES[tag] = dict(auc=auc, folds=fa); tick(f"{tag}: OOF AUC {auc:.6f} folds {np.round(fa, 6).tolist()}"); save_res()
    return oof, pt, fa
try:
    o0, t0, f0 = run_xgb({}, "xgb_base")
    o1, t1, f1 = run_xgb({"llr": (LLR_TR, LLR_TE)}, "xgb_base_plus_llr")
    RES["xgb_delta"] = RES["xgb_base_plus_llr"]["auc"] - RES["xgb_base"]["auc"]
    RES["xgb_folds_up"] = int(sum(b > a for a, b in zip(f0, f1)))
    tick(f"DELTA from surrogate: {RES['xgb_delta']:+.6f} ({RES['xgb_folds_up']}/5 folds up)")
    np.save(OUT / "oof_extra_xgb_llr.npy", o1.astype(np.float32)); np.save(OUT / "test_extra_xgb_llr.npy", t1.astype(np.float32))
    np.save(OUT / "oof_xgb_base_m18.npy", o0.astype(np.float32)); np.save(OUT / "test_xgb_base_m18.npy", t0.astype(np.float32))
except Exception: err("xgb_gate")
RES["total_minutes"] = round((time.time() - T0) / 60, 1); save_res()
print(json.dumps(RES, indent=1, default=str)[:3000])
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push_18a").mkdir(exist_ok=True)
nbf.write(nb, HERE / "kaggle_push_18a" / "Final_Model_18A_GreatSurrogate.ipynb"); nbf.write(nb, HERE / "Final_Model_18A_GreatSurrogate.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-18a-greatsurrogate", "title": "S6E10 Final Model 18A GreatSurrogate",
        "code_file": "Final_Model_18A_GreatSurrogate.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "competition_sources": ["playground-series-s6e10"],
        "dataset_sources": ["teejmahal20/airline-passenger-satisfaction", "mitanshkanani/s6e10-final-model-outputs"],
        "kernel_sources": []}
(HERE / "kaggle_push_18a" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
