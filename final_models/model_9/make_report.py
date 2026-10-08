"""Builds Final_Model_9_Report.pdf. Run: python make_report.py <public LB of the Model 9 submission>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTD = HERE / "outputs"
FIG = HERE / "report_figures"
FIG.mkdir(exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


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
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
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


def img(path, width=17):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width * cm, height=width * cm * h / w)


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor(INK2))
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 9 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


# ================= data =================
R9J = json.load(open(OUTD / "results_m9.json"))
R9 = R9J["results"]
FMR = json.load(open(OUTD / "results_m9fm.json"))
MEM = pd.read_csv(OUTD / "members_m9.csv")
R8J = json.load(open(HERE.parent / "model_8/stage_b/outputs/results_m8b.json"))
R8 = R8J["results"]
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
snaps = sorted((LBD / "snapshots").glob("*.csv"))
LBS = pd.read_csv(snaps[-1], encoding="utf-8-sig")
S_NOW = LBS["Score"].sort_values(ascending=False).values
rk = lambda s: int((LBS["Score"] > s).sum()) + 1
LB9 = float(sys.argv[1]) if len(sys.argv) > 1 else float("nan")
LB7_LR, LB8 = 0.96182, 0.96179
CV7_LR = 0.962174
CV8_LR, CV8_BLEND = R8["choice"]["lr_cv"], R8["choice"]["best_cv"]
CV9_LR, CV9_BEST, BEST9 = R9["choice"]["lr_cv"], R9["choice"]["best_cv"], R9["choice"]["best"]
LOSO_FM, LOSO_NJ = R9J["loso"]["m9 fm"], R9J["loso"]["najiama new"]
LOSO_DP8 = R8J["loso"]["denpugovkin"]
NOISE = 0.0000043   # same 220 members stacked twice on the GPU (Model 8 report)
rank_now, teams_now = int(HIST["our_rank"].iloc[-1]), len(LBS)
FMN = {"fm_k16": "FM (k=16)", "ffm_k6": "Field-aware FM (k=6)", "deepfm_k16": "DeepFM (k=16 + MLP)"}

# local OOF diagnostics (light numpy, no training)
tr = pd.read_csv(ROOT / "data/train.csv")
y = tr["satisfaction"].astype(int).values
o8 = HERE.parent / "model_8/stage_b/outputs/"
z8 = 0.8 * np.load(o8 / "oof_stack8b_lr.npy") + 0.2 * np.load(o8 / "oof_stack8b_xgb_meta_ctx.npy")
p8 = 1 / (1 + np.exp(-z8))
DIAG = {}
for k in FMN:
    zf = np.load(OUTD / f"oof_{k}.npy").astype(np.float64)
    cf = np.polyfit(z8, zf, 1)
    DIAG[k] = dict(auc=FMR[k]["oof_auc"], corr=float(np.corrcoef(z8, zf)[0, 1]), res=roc_auc_score(y, zf - np.polyval(cf, z8)),
                   b05=roc_auc_score(y, z8 + 0.05 * zf) - roc_auc_score(y, z8),
                   eps=[r[3] for r in FMR[k]["runs"]])
BASE8 = roc_auc_score(y, z8)
SH = pd.read_csv(HERE / "analysis/01_residual_shifts.csv")
TY = pd.read_csv(HERE / "analysis/05_typicality_platt.csv")

# confident-error blocks (8B OOF)
BLK = []
for lo, hi in [(0, .02), (.02, .1), (.1, .3), (.3, .7), (.7, .9), (.9, .98), (.98, 1.0001)]:
    m = (p8 >= lo) & (p8 < hi)
    BLK.append((f"{lo:.2f}-{min(hi, 1):.2f}", int(m.sum()), float(y[m].mean()), float(p8[m].mean())))

# typicality: confident-error rate by support of the rating+segment pattern in the original data
og = pd.concat([pd.read_csv(ROOT / "data/original/train.csv"), pd.read_csv(ROOT / "data/original/test.csv")])
RT = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking", "Gate location", "Food and drink",
      "Online boarding", "Seat comfort", "Inflight entertainment", "On-board service", "Leg room service", "Baggage handling",
      "Checkin service", "Cleanliness", "Customer Type", "Type of Travel", "Class"]
kt = tr[RT].astype(str).agg("|".join, axis=1)
sup = kt.map(og[RT].astype(str).agg("|".join, axis=1).value_counts()).fillna(0).values
tb = pd.qcut(pd.Series(sup).rank(method="first"), 8, labels=False).values
conf = (p8 < 0.1) | (p8 > 0.9)
err = np.where(z8 > 0, 1 - y, y)
TYP_ERR = [float(err[conf & (tb == b)].mean()) for b in range(8)]

# ================= figures =================
def fig_shift():
    d = SH[SH["k"] == 100].sort_values("dAUC")
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.barh(range(len(d)), d["dAUC"] * 1e5, color=C1, height=0.6, edgecolor=SURFACE, lw=2)
    ax.set_yticks(range(len(d)), [f"{k} ({g:,} groups)" for k, g in zip(d["key"], d["groups"])], fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel("change in OOF AUC from a fold-nested per-group correction (x 1e-5)")
    ax.set_title("Every per-group correction of the 8B stack makes it worse", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "shift.png")


def fig_typ():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a1.bar(range(8), [e * 100 for e in TYP_ERR], color=C1, width=0.65)
    a1.set_xticks(range(8), [f"{b + 1}" for b in range(8)]); a1.set_ylim(0, 6)
    a1.set_xlabel("support in the original data (1 = rarest, 8 = commonest)"); a1.set_ylabel("confident-error rate, %")
    a1.set_title("Label flips are equally likely everywhere", loc="left", fontsize=9.5)
    d = TY.groupby("typicality")["dAUC"].min().sort_values()
    a2.barh(range(len(d)), d.values * 1e5, color=C2, height=0.6)
    a2.set_yticks(range(len(d)), d.index, fontsize=7); a2.axvline(0, color=INK2, lw=0.8)
    a2.set_xlabel("best per-group Platt dAUC (x 1e-5)"); a2.set_title("Typicality recalibration never helps", loc="left", fontsize=9.5)
    a2.grid(axis="y", visible=False)
    return save(fig, "typicality.png")


def fig_grid():
    Cs = sorted(float(k[4:]) for k in R9 if k.startswith("lr_C"))
    key = lambda c, R: R[f"lr_C{c:g}"]["cv"] if f"lr_C{c:g}" in R else R[f"lr_C{c}"]["cv"]
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    ax.plot(Cs, [key(c, R8) for c in Cs], "-o", color=MUTED, lw=2, ms=5, label=f"8B: {R8J['n_members']} members")
    ax.plot(Cs, [key(c, R9) for c in Cs], "-o", color=C1, lw=2, ms=5, label=f"9: {R9J['n_members']} members (+3 FM, +nj_04, -dp_catctr)")
    ax.set_xscale("log"); ax.set_xlabel("C (inverse L2 strength, log scale)"); ax.set_ylabel("nested CV AUC")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.6f"))
    ax.set_title("Model 9's stack curve sits at or slightly below 8B's", loc="left", fontsize=10.5); ax.legend(frameon=False, fontsize=8, loc="lower right")
    return save(fig, "cgrid.png")


def fig_loso():
    L = sorted(R9J["loso"].items(), key=lambda kv: kv[1])
    cnt = MEM["source"].value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.barh(range(len(L)), [v * 1e5 for _, v in L], color=[C2 if k == "m9 fm" else (C1 if v < 0 else MUTED) for k, v in L], height=0.6, edgecolor=SURFACE, lw=2)
    ax.set_yticks(range(len(L)), [f"{k} ({cnt.get(k, 0)})" for k, _ in L], fontsize=8); ax.axvline(0, color=INK2, lw=0.8)
    ax.axvspan(-NOISE * 1e5, NOISE * 1e5, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.set_xlabel("change in nested CV when the source is removed (x 1e-5); grey band = run-to-run noise")
    ax.set_title("What each source is worth in Model 9 (orange = our FM members)", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "loso.png")


figs = dict(s=fig_shift(), t=fig_typ(), g=fig_grid(), l=fig_loso())

# ================= story =================
story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 9: Edge Hunt for the Top 3 + Factorization-Machine Members", ParagraphStyle("T", parent=H1, fontSize=18, leading=23)),
         p("Model report · 2026-10-08 · team Mitansh kanani · Kaggle kernel s6e10-final-model-9-fmstack (GPU, 16 min)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "7A pure LR (our best)", "8B blend", "Model 9 (submitted)"],
                ["Members", "220", f"{R8J['n_members']}", f"{R9J['n_members']} (+3 FM, +1 najiama, -1 lost)"],
                ["Nested CV", f"{CV7_LR:.6f}", f"{CV8_BLEND:.6f}", f"{CV9_BEST:.6f} ({CV9_BEST - CV8_BLEND:+.6f})"],
                ["Public LB", f"<b>{LB7_LR:.5f}</b>", f"{LB8:.5f}", f"{LB9:.5f} ({LB9 - LB7_LR:+.5f} vs best)"],
                ["Rank of this score now", f"#{rk(LB7_LR)}", f"#{rk(LB8)}", f"#{rk(LB9)}"]],
               widths=[4.0 * cm, 3.8 * cm, 3.2 * cm, 5.6 * cm], hl_rows=(3,)), Spacer(1, 6),
         p(f"<b>Plain result: Model 9 did not improve us.</b> The goal was to pass #1 (0.96185, ahead of us by 0.00003). A full search for a data edge found none: "
           "the stack has no correctable errors by segment, and its remaining mistakes behave like random label flips. "
           f"As a last try we added a new model family (Factorization Machines on an all-categorical view). They are worth {LOSO_FM:+.7f} in the stack, inside the run noise ({NOISE:.7f}). "
           f"The submission scored <b>{LB9:.5f}</b>, the same as 8B. Team rank is <b>#{rank_now} of {teams_now}</b> with our best 0.96182 (#1 {S_NOW[0]:.5f}, #10 {S_NOW[9]:.5f}). "
           "The rank fell from #4 to #6 because two teams submitted overnight, not because anything got worse.")]

story += [PageBreak(), p("2. The edge search (no training, leak-free 8B OOF)", H1),
          p("Every check below uses the out-of-fold predictions of the 8B stack (nested CV 0.962182), so nothing here can leak. Scripts: model_9/analysis/01-05."),
          p("<b>2.1 Does the stack make systematic mistakes we could fix?</b> For 16 groupings (route, route x class, age, age x segment, delays, the 13-rating pattern, "
            "rating sum, score bin, score bin x route, ...) we fitted a per-group logit correction on 4 folds and applied it to the 5th."),
          img(figs["s"], 15.5),
          p("All corrections lower AUC. The average predicted probability matches the real rate within 0.0004 in every large segment. There is nothing left to correct by group."),
          p("<b>2.2 Where the remaining errors are.</b> The stack is perfectly calibrated, and most of its errors sit in two huge confident blocks:"),
          table([["8B probability", "rows", "real satisfied rate", "mean prediction"]] +
                [[b, f"{n:,}", f"{ym:.4f}", f"{pm:.4f}"] for b, n, ym, pm in BLK], widths=[3.4 * cm, 3 * cm, 4 * cm, 4 * cm]), Spacer(1, 4),
          p("About 25,000 rows are confidently wrong (for example 4% of the 303k rows at p≈0.04 are actually satisfied). Inside those blocks the stack still ranks at "
            "0.62-0.63 AUC, and no single raw column beats 0.53. These errors look like random label flips made by the synthetic-data generator.")]

story += [PageBreak(), p("2.3 Are unusual rows noisier? (the last real idea)", H1),
          p("If the generator mislabelled rare, unusual rows more often, a model could gain by being less confident on them. We measured how unusual each row is "
            "in 13 ways (support of its rating pattern, pattern + segment, route + segment, age + route in the original data and in train+test, over-production ratio, rating spread) "
            "and fitted a fold-nested per-group slope + shift (Platt) correction."),
          img(figs["t"], 15.5),
          p("The confident-error rate is 4.0-4.7% in every bin (left), and all 26 recalibrations lower AUC (right). The noise is uniform, so there is nothing to learn about which rows are noisy."),
          p("<b>2.4 Other checks.</b>"),
          table([["Check", "Result"],
                 ["Duplicate feature rows in train / test rows equal to a train row", "0 / 0"],
                 ["Original column Inflight service (dropped from the competition)", "correlates 0.63 with Baggage handling and 0.55 with On-board service: mostly already in the data; the original-data teacher carries the rest"],
                 ["Top 3 teams' public kernels / datasets", "none (isthereanycode, arif Arda, lucataco have nothing public for S6E10)"],
                 ["New public OOF since 7A", "najiama's 4 blends only (their CV 0.96192); Kratosyan and Deotte posts confirm public members are saturated"],
                 ["Public-LB noise (60k-row split simulated on our OOF)", "two near-identical stacks (corr 0.99995) differ by sd 0.00002 on public; the better-CV one shows behind 38% of the time"]],
                widths=[6.8 * cm, 9.8 * cm]), Spacer(1, 4),
          p("<b>Conclusion of the search:</b> the 0.00003 gap to #1 is about one standard deviation of public noise. Ranks 1-6 on the public board are a coin flip, and the private 80% will be decided by CV.")]

fm_rows = [["Member", "OOF AUC", "corr. with 8B stack", "leftover AUC", "blend 8B + 0.05 x member", "early-stop epochs"]]
for k, n in FMN.items():
    d = DIAG[k]
    fm_rows.append([n, f"{d['auc']:.6f}", f"{d['corr']:.4f}", f"{d['res']:.4f}", f"{d['b05']:+.1e}", f"{min(d['eps'])}-{max(d['eps'])}"])
story += [PageBreak(), p("3. Model 9: Factorization Machines on an all-categorical view", H1),
          p("<b>Why.</b> The only thing that ever moved the saturated stack was a new <i>view</i> of the data (foundation models on raw columns, the in-route kNN member). "
            "No public library treats every column as a category with learned pairwise interactions, so that was the one untried view."),
          table([["Setting", "Value"],
                 ["Fields (22, all categorical)", "13 ratings (0-5), Age (75 values), route = Flight Distance (pooled if seen < 5 times), departure / arrival delay bins (16 edges), "
                                                 "arrival minus departure bin, Gender, Customer Type, Type of Travel, Class: 3,365 category values in total"],
                 ["Models (PyTorch)", "FM: linear + all pairwise dot products of 16-dim embeddings. FFM: a separate 6-dim embedding per (value, other field). DeepFM: FM + MLP 352-256-128-1 on the embeddings"],
                 ["Training", "Adam lr 2e-3, batch 2048, L2 1e-5 on used embeddings, early stopping (patience 3) on 10% of the fold-training part; validation fold never seen"],
                 ["Folds / seeds", "StratifiedKFold(5, shuffle, 42), asserted equal to fold_ids_m1.npy; 2 seeds per fold averaged; about 4 GPU-minutes in total"]],
                widths=[3.8 * cm, 12.8 * cm]), Spacer(1, 4),
          table(fm_rows, widths=[3.6 * cm, 2 * cm, 2.6 * cm, 2.2 * cm, 3.6 * cm, 2.6 * cm]), Spacer(1, 4),
          p(f"Alone they are reasonable (DeepFM {DIAG['deepfm_k16']['auc']:.5f}, about as good as a plain GBDT). But they are 0.97-0.99 correlated with the stack, and the part the stack "
            "does not already explain carries almost no ranking information (leftover AUC close to 0.5). FFM overfits within 2 epochs, because it has 22 embeddings per value."),
          p("4. The stack", H1),
          img(figs["g"], 15.5),
          table([["Stacker", "8B", "Model 9", "change"],
                 ["LR, C = 0.003", f"{R8['lr_C0.003']['cv']:.6f}", f"{R9['lr_C0.003']['cv']:.6f}", f"{R9['lr_C0.003']['cv'] - R8['lr_C0.003']['cv']:+.7f}"],
                 [f"LR, best C ({R8['lr_best']['C']} / {R9['lr_best']['C']})", f"{CV8_LR:.6f}", f"{CV9_LR:.6f}", f"{CV9_LR - CV8_LR:+.7f}"],
                 [f"best blend ({R8['choice']['best']} / {BEST9})", f"{CV8_BLEND:.6f}", f"{CV9_BEST:.6f}", f"{CV9_BEST - CV8_BLEND:+.7f}"]],
                widths=[7.2 * cm, 3 * cm, 3 * cm, 3.4 * cm])]

story += [PageBreak(), img(figs["l"], 15.5),
          p("<b>Why the whole stack is 0.00001 lower than 8B (what went wrong):</b>"), ] + bullets([
              f"<b>A member disappeared from the public board.</b> denpugovkin re-ran his kernel on 2026-10-07 13:32 and its output no longer contains the CatBoost-CTR predictions. "
              f"Our loader failed (error_load_denpugovkin.txt), so `dp_catctr` was missing. In 8B it was worth {LOSO_DP8:+.7f}. Kaggle cannot pin an old kernel version, so it cannot be recovered.",
              f"<b>najiama's new blend `nj_04` slightly hurts</b> ({LOSO_NJ:+.7f} when removed). Its 3 sister blends failed the test-alignment check (test correlation 0.87) and were dropped.",
              f"<b>The FM members help a tiny bit</b> ({LOSO_FM:+.7f} when removed), but that is inside the run noise of {NOISE:.7f}.",
              "<b>The rest is cuML run-to-run noise.</b> The LR optimum moved from C=0.003 to C=0.001, a sign that the curve is flat and the difference is noise."]) + [
          p("5. Submission and leaderboard", H1),
          table([["Submission", "Stack", "Nested CV", "Public LB", "Rank of this score now"],
                 ["Final Model 7A-LR (best)", "220 members, LR C=0.003", f"{CV7_LR:.6f}", f"<b>{LB7_LR:.5f}</b>", f"<b>#{rk(LB7_LR)}</b>"],
                 ["Final Model 8B", f"{R8J['n_members']}, LR + 0.2 XGB-ctx", f"{CV8_BLEND:.6f}", f"{LB8:.5f}", f"#{rk(LB8)}"],
                 ["Final Model 9", f"{R9J['n_members']}, {BEST9}", f"{CV9_BEST:.6f}", f"{LB9:.5f}", f"#{rk(LB9)}"]],
                widths=[3.6 * cm, 5 * cm, 2.4 * cm, 2.2 * cm, 3.4 * cm], hl_rows=(3,)), Spacer(1, 4),
          p(f"Board at the last snapshot: #1 {S_NOW[0]:.5f}, #3 {S_NOW[2]:.5f}, #10 {S_NOW[9]:.5f}, #20 {S_NOW[19]:.5f}; {teams_now} teams. "
            f"LB - CV for Model 9 is {LB9 - CV9_BEST:+.5f}, the usual gap, so nothing leaked. 1 of 10 submissions used on 2026-10-08."),
          img(LBD / "rank_over_time.png", 16), ]

story += [PageBreak(), img(LBD / "submissions_scores.png", 16), p("6. Lessons and what to do now", H1)] + bullets([
    "<b>The data has no edge left.</b> The stack is calibrated in every segment, and its remaining errors are uniform random label flips. Our nested CV of 0.96217-0.96218 is at the noise ceiling, and so is every top team.",
    "<b>A new view is not automatically new information.</b> The all-categorical FMs see the data differently, but the 13 ratings + route + segment already carry everything, so they reach the same ranking as the stack (correlation 0.97-0.99).",
    "<b>Public libraries can vanish.</b> A kernel author re-running a notebook removed a member. If we re-run a stack later, save the inputs we depend on first (download kernel outputs into our own dataset).",
    f"<b>Final 2 submissions by nested CV:</b> 8B blend (CV {CV8_BLEND:.6f}) and 7A pure LR (CV {CV7_LR:.6f}, best public). Model 9 (CV {CV9_BEST:.6f}) is lower and should not be picked.",
    "<b>Top 3 on private is decided by luck between equal stacks.</b> We are at the ceiling with the top teams. Do not spend submissions chasing public ±0.00002; only re-run 8B if a genuinely new model family appears as a public OOF library."]) + [
    p("Appendix: files", H1),
    p("final_models/model_9/: FINDINGS.md, IMPLEMENTATION_PLAN.md, analysis/01-05 (edge search scripts and CSVs), build_notebook.py (patches the 7A builder like 8B, adds the FM cell), "
      "kaggle_push/, outputs/ (results_m9.json, results_m9fm.json, members_m9.csv, oof/test FM members, submission_best.csv, error_load_denpugovkin.txt), make_report.py. "
      "Kernel: mitanshkanani/s6e10-final-model-9-fmstack. Credits: all public library authors listed in the Model 7 report; FM (Rendle 2010), FFM (Juan et al. 2016), DeepFM (Guo et al. 2017).")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_9_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 9 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written", {k: (round(v["corr"], 4), round(v["res"], 4), f"{v['b05']:+.1e}") for k, v in DIAG.items()}, [round(e, 4) for e in TYP_ERR])
