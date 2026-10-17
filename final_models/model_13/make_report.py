"""Builds Final_Model_13_Report.pdf (10A TabPFN route-local + 13A route-token Transformer + 13B stacks).
Run: python make_report.py <LB 13 rank-avg> <LB 13 LR all C=0.3>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "report_figures"
FIG.mkdir(exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
LB_RA, LB_C3 = (float(a) for a in sys.argv[1:3])


def save(fig, name):
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    pth = FIG / name
    fig.savefig(pth, dpi=170)
    plt.close(fig)
    return pth


ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bullets = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths=None, hl_rows=()):
    data = [[Paragraph(str(c), ParagraphStyle("t", parent=P, fontSize=8.1, leading=10.3, spaceAfter=0)) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(C1)),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f5")]),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdeee6")) for r in hl_rows]
    t.setStyle(TableStyle(st))
    return t


# ---------- data ----------
y = pd.read_csv(ROOT / "data/train.csv", usecols=["satisfaction"])["satisfaction"].astype(int).values
A10 = json.load(open(HERE.parent / "model_10/stage_a/outputs/results_m10a.json"))
A13 = json.load(open(HERE / "outputs_13a/results_m13a.json"))
R12 = json.load(open(HERE.parent / "model_12/outputs/results_m12.json"))
V1 = json.load(open(HERE / "outputs_13b_v1/results_m13b.json"))
V2 = json.load(open(HERE / "outputs_13b_v2/results_m13b.json"))
lg = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
o10 = np.mean([lg(np.load(HERE.parent / f"model_10/stage_a/outputs/oof_pfnloc_s{s}.npy").astype(float)) for s in (100, 101)], 0)
o13 = np.load(HERE / "outputs_13a/oof_extra_ftt_avg.npy").astype(float)
if o13.min() >= 0 and o13.max() <= 1:
    o13 = lg(o13)
corr = float(np.corrcoef(pd.Series(o10).rank(), pd.Series(o13).rank())[0, 1])
blend = float(roc_auc_score(y, pd.Series(o10).rank() + pd.Series(o13).rank()))

# fig 1: single members
singles = [("Model 1 XGB (FE)", 0.961107), ("10A TabPFN seed 100", A10["seed_auc"]["100"]), ("10A TabPFN seed 101", A10["seed_auc"]["101"]),
           ("10A TabPFN 2-seed avg", A10["avg_auc"])] + [(f"13A Transformer seed {s}", A13[f"auc_s{s}"]) for s in A13["seeds_done"]] + \
          [("13A 6-seed avg", A13["auc_avg"]), ("10A + 13A rank blend", blend)]
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh([a for a, _ in singles], [b for _, b in singles], color=[MUTED] + [C1] * 3 + [C3] * (len(singles) - 4))
ax.set_xlim(0.958, 0.9618)
ax.set_xlabel("OOF AUC (single model, 5-fold seed 42)")
f1 = save(fig, "m13_singles.png")

# fig 2: stack CV per variant, M12 vs 13B v1 vs 13B v2
keys = [k for k in R12 if isinstance(R12[k], dict) and "mean" in R12[k] and k.startswith("lr_") and "greedy" not in k]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
xs = np.arange(len(keys))
for i, (lab, R, c) in enumerate([("Model 12 (272 members)", R12, MUTED), ("13B v1 (+10A)", V1, C1), ("13B v2 (+10A +13A)", V2, C2)]):
    ax.bar(xs + (i - 1) * 0.27, [(R[k]["mean"] - 0.96215) * 1e5 if k in R else 0 for k in keys], 0.27, color=c, label=lab)
ax.set_xticks(xs)
ax.set_xticklabels([k.replace("lr_", "").replace("_C", "\nC=") for k in keys], fontsize=7)
ax.set_ylabel("mean nested CV (3 meta splits) - 0.96215 (x1e-5)")
ax.legend(fontsize=8)
f2 = save(fig, "m13_stack_variants.png")

# fig 3: screen
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(["random 250k context", "route-local 250k context"], [A10["screen"]["random"], A10["screen"]["local"]], color=[MUTED, C1])
ax.set_xlim(0.958, 0.9612)
ax.set_xlabel("TabPFN fold-0 AUC")
f3 = save(fig, "m13_screen.png")

subs = [("Model 11 (best so far)", "0.962337 (honest ~0.96219)", "0.96187"),
        ("Model 12 rank-avg top3", "0.962231", "0.96185"),
        ("10A TabPFN alone (2 seeds)", f"{A10['avg_auc']:.6f}", "0.96072"),
        ("13B v1 rank-avg (+10A)", "0.962237", "0.96185"),
        ("13B v1 LR nostack C=0.003 (+10A)", "0.962222", "0.96186"),
        ("13 rank-avg (+10A +13A)", "0.962322 (seed-7 OOF)", f"{LB_RA:.5f}"),
        ("13 LR all C=0.3 (+10A +13A)", "0.962249", f"{LB_C3:.5f}")]
best = max(LB_RA, LB_C3)
verdict = ("<b>new best public score</b>" if best > 0.96187 else
           "<b>tied with</b> Model 11's 0.96187" if best == 0.96187 else "<b>below</b> Model 11's 0.96187 (best unchanged)")
plus = V2["lr_greedy_plusnew_C0.3"]["mean"] - V2["lr_greedy_nonew_C0.3"]["mean"]
plus1 = V1["lr_greedy_plusnew_C0.1"]["mean"] - V1["lr_greedy_nonew_C0.1"]["mean"]

doc = SimpleDocTemplate(str(HERE / "Final_Model_13_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.5 * cm)
S = [p("Final Model 13 - two new model families (TabPFN route-local, route-token Transformer) + re-stack", H1),
     p(f"<b>Result:</b> Model 13 best public LB {best:.5f}, {verdict}. 10A alone scored 0.96072; the stack with 10A only scored 0.96185/0.96186. "
       f"Rank after submissions: ~#175/2145 (top 10 needs 0.96193, #3 is 0.96234)."),
     p("Why this model", H1),
     p("Stacking every public library caps at honest CV ~0.96222 (Models 11-12). The only things that moved the stack before were new model "
       "families that see the data differently (abdullah's route-categorical TabPFN, Deotte's TFMs). So Model 13 trained two new families ourselves:"),
     *bullets(["<b>10A</b>: TabPFN-3.5 with Flight Distance (the route ID) as a categorical, and a <b>route-local</b> context: train rows were split "
               "into 3 distance chunks of ~233k rows so each prediction only looks at rows from similar routes. 2 T4 GPUs, 6 h budget.",
               "<b>13A</b>: a small FT-Transformer trained from scratch on the 21 raw columns, with a learned token per route value "
               "(3,697-word vocabulary), periodic numeric embeddings, 6 layers, d=192, fp16. 6 seeds on 2 GPUs in 118 min.",
               "<b>13B</b>: the robust Model 12 re-stack (3 meta splits per choice) over Model 11's 272 members + the new members."]),
     Image(str(f3), width=12 * cm, height=5.2 * cm),
     p(f"The fold-0 screen confirmed the route-local idea: +{A10['screen']['diff']:.5f} AUC over a random context (about 6 standard errors)."),
     p("Single-model results", H1),
     Image(str(f1), width=16 * cm, height=10.5 * cm),
     *bullets([f"10A: TabPFN is slow, only 2 of the planned seeds finished in 6 h (253 min): {A10['avg_auc']:.6f}, the strongest single model "
               f"we have ever trained (+0.0002 over our XGB with route features).",
               f"13A: every seed ~0.9593, 6-seed average {A13['auc_avg']:.6f}. Seeds barely disagree, so more seeds would not help.",
               f"10A and 13A are {corr:.3f} rank-correlated; their blend is {blend:.6f}. Both learn the same thing the stack already knows."]),
     p("Stack results", H1),
     Image(str(f2), width=16 * cm, height=9.8 * cm),
     *bullets([f"Adding the new members to the best greedy subset: {plus1 * 1e6:+.1f}e-6 (10A only) and {plus * 1e6:+.1f}e-6 (10A+13A). "
               "That is zero: the noise between meta splits is ~5e-6.",
               "The C=0.1/0.3 'all members' rows jump by 0.00004 in v2 while the same C in other subsets does not move: the same kind of "
               "fluke that made Model 11's C=0.1 look good. Greedy selection (which judges on held-out splits) did not even pick 10A or 13A.",
               f"Greedy sources in v2: {', '.join(V2['greedy_sources'])}."]),
     p("Submissions", H1),
     table([["Submission", "CV", "Public LB"]] + [list(r) for r in subs], widths=[7.2 * cm, 4.6 * cm, 3 * cm], hl_rows=(6, 7)),
     p("What went wrong", H1),
     p("Nothing broke; the idea simply did not add information. Both new models are strong alone, but each is ~0.99 correlated with the "
       "272-member stack, because 20+ public libraries already contain TabPFN, TabICL, Transformers and route-aware GBDTs. A new family "
       "only helps a stack if its mistakes are different, and with ~4% of labels behaving like random flips (Model 9 analysis) every good "
       "model makes the same mistakes. Public-board differences of 0.00001-0.00002 between these submissions are inside the noise (sd ~0.00008)."),
     p("GPU used today: 10A ~6.2 h (2 seeds), 13A ~2 h, 13B 2 x 0.35 h, Models 11/12 ~1.1 h: ~10 h of the 29h40m."),
     p("Next", H1),
     p("Stacking and new single models are both saturated at honest CV ~0.96222 (public ~0.96185). Final-2 should be chosen by honest "
       "multi-split CV: Model 12 rank-average (0.962231) and the 13B v1 LR nostack C=0.003 (0.962222, public 0.96186), unless Model 13's public score "
       "is clearly better. Only a new public OOF library with a genuinely different signal can still move the stack."),
     ]
doc.build(S)
print("PDF written")
