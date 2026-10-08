"""Builds Final_Model_8_Report.pdf. Run: python make_report.py <public LB of the 8B submission>"""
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
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 8 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


# ================= data =================
RA = json.load(open(HERE / "stage_a/outputs/results_m8a.json"))["results"]
RB = json.load(open(HERE / "stage_b/outputs/results_m8b.json"))
R = RB["results"]
MEM = pd.read_csv(HERE / "stage_b/outputs/members_m8b.csv")
R7 = json.load(open(HERE.parent / "model_7/stage_a/outputs/results_m7a.json"))
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
snaps = sorted((LBD / "snapshots").glob("*.csv"))
LBS = pd.read_csv(snaps[-1], encoding="utf-8-sig")
S_NOW = LBS["Score"].sort_values(ascending=False).values
rk = lambda s: int((LBS["Score"] > s).sum()) + 1
LB8 = float(sys.argv[1]) if len(sys.argv) > 1 else float("nan")
LB7_LR, LB7_BLEND = 0.96182, 0.96180
CV7_LR, CV7_BLEND = R7["results"]["choice"]["lr_cv"], R7["results"]["choice"]["best_cv"]
CV8_LR, CV8_BLEND = R["choice"]["lr_cv"], R["choice"]["best_cv"]
LOSO8 = RB["loso"]["m8a tabicl"]
rank_now, teams_now = int(HIST["our_rank"].iloc[-1]), len(LBS)
icl = MEM[MEM["source"] == "m8a tabicl"].set_index("member")
pub_icl = MEM[MEM["member"].isin(["tfm_tabicl2", "c124_gp_tabicl_full_raw"])].set_index("member")

# local OOF diagnostics (light numpy, no training)
y = pd.read_csv(ROOT / "data/train.csv", usecols=["satisfaction"])["satisfaction"].astype(int).values
lg = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
zi = (lg(np.load(HERE / "stage_a/outputs/oof_icl_fe.npy")) + lg(np.load(HERE / "stage_a/outputs/oof_icl_fe_s1.npy"))) / 2
z7 = np.load(HERE.parent / "model_7/stage_a/outputs/oof_stack7a_lr.npy").astype(np.float64)   # already a logit
CORR = float(np.corrcoef(z7, zi)[0, 1])
coef = np.polyfit(z7, zi, 1)
RES_AUC = roc_auc_score(y, zi - np.polyval(coef, z7))
BLEND = {w: roc_auc_score(y, z7 + w * zi) for w in (0.0, 0.02, 0.05, 0.1, 0.2)}
NOISE = abs(CV7_LR - R["loso_m8a tabicl"]["cv"])   # same 220 members, two GPU runs

# ================= figures =================
def fig_single():
    rows = [("our TabICL seed 0 (8A)", icl.loc["m8a_icl_fe", "oof_auc"], C2), ("our TabICL seed 1 (8A)", icl.loc["m8a_icl_fe_s1", "oof_auc"], C2),
            ("Deotte TabICL-2 (raw columns)", pub_icl.loc["tfm_tabicl2", "oof_auc"], C3),
            ("goodpjw2008 TabICL (raw columns)", pub_icl.loc["c124_gp_tabicl_full_raw", "oof_auc"], C3),
            ("best member in the stack", MEM["oof_auc"].max(), MUTED)]
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    ax.barh(range(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows], height=0.6, edgecolor=SURFACE, lw=2)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.00005, i, f"{r[1]:.5f}", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0.957, MEM["oof_auc"].max() + 0.0012); ax.set_xlabel("single-model OOF AUC (5 folds, seed 42)")
    ax.set_title("Our TabICL is +0.0019 stronger alone than the public TabICL members", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "single.png")


def fig_hex():
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.hexbin(z7, zi, gridsize=70, bins="log", cmap="Blues", mincnt=1)
    xs = np.linspace(z7.min(), z7.max(), 10); ax.plot(xs, np.polyval(coef, xs), color=C2, lw=1.3)
    ax.set_xlabel("Model 7A stack (logit, out-of-fold)"); ax.set_ylabel("our TabICL (logit, 2-seed mean)")
    ax.set_title(f"TabICL almost repeats the stack: correlation {CORR:.3f}, leftover part AUC {RES_AUC:.3f}", loc="left", fontsize=10.5)
    return save(fig, "hex.png")


def fig_grid():
    Cs = sorted(float(k[4:]) for k in R if k.startswith("lr_C"))
    key = lambda c: f"lr_C{c:g}" if f"lr_C{c:g}" in R else f"lr_C{c}"
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    ax.plot(Cs, [R7["results"][key(c)]["cv"] for c in Cs], "-o", color=MUTED, lw=2, ms=5, label="7A: 220 members")
    ax.plot(Cs, [R[key(c)]["cv"] for c in Cs], "-o", color=C1, lw=2, ms=5, label=f"8B: {RB['n_members']} members (+2 TabICL)")
    ax.set_xscale("log"); ax.set_xlabel("C (inverse L2 strength, log scale)"); ax.set_ylabel("nested CV AUC")
    ax.set_title("Adding TabICL leaves the stack curve where it was", loc="left", fontsize=10.5); ax.legend(frameon=False, fontsize=8, loc="lower right")
    return save(fig, "cgrid.png")


def fig_loso():
    L = sorted(RB["loso"].items(), key=lambda kv: kv[1])
    cnt = MEM["source"].value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.barh(range(len(L)), [v * 1e5 for _, v in L], color=[C2 if k == "m8a tabicl" else (C1 if v < 0 else MUTED) for k, v in L], height=0.6, edgecolor=SURFACE, lw=2)
    ax.set_yticks(range(len(L)), [f"{k} ({cnt.get(k, 0)})" for k, _ in L], fontsize=8); ax.axvline(0, color=INK2, lw=0.8)
    ax.axvspan(-NOISE * 1e5, NOISE * 1e5, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.set_xlabel("change in nested CV when the source is removed (x 1e-5); grey band = run-to-run noise")
    ax.set_title("What each source is worth in 8B (orange = our TabICL)", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "loso.png")


figs = dict(s=fig_single(), h=fig_hex(), g=fig_grid(), l=fig_loso())
f8 = RA["icl_fe"]["folds"]; f8s = RA["icl_fe_s1"]["folds"]

# ================= story =================
story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 8 — Our Own Foundation-Model Member (TabICL v2) + Refreshed Whole-Board Stack", ParagraphStyle("T", parent=H1, fontSize=18, leading=23)),
         p("Model report · 2026-10-07 · team Mitansh kanani · Kaggle kernels s6e10-final-model-8a-tabicl (GPU) and -8b-stack (GPU)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "7A pure LR (our best)", "7A blend", "8B blend (submitted)"],
                ["Members", "220", "220", f"{RB['n_members']} (+2 TabICL)"],
                ["Nested CV", f"{CV7_LR:.6f}", f"{CV7_BLEND:.6f}", f"{CV8_BLEND:.6f} ({CV8_BLEND - CV7_BLEND:+.6f})"],
                ["Public LB", f"<b>{LB7_LR:.5f}</b>", f"{LB7_BLEND:.5f}", f"{LB8:.5f} ({LB8 - LB7_LR:+.5f} vs best)"],
                ["Rank of this score now", f"#{rk(LB7_LR)}", f"#{rk(LB7_BLEND)}", f"#{rk(LB8)}"]],
               widths=[4.2 * cm, 4 * cm, 3.6 * cm, 4.8 * cm], hl_rows=(3,)), Spacer(1, 6),
         p(f"<b>Plain result: Model 8 did not improve us.</b> The TabICL members are strong on their own (OOF {icl['oof_auc'].mean():.5f}, the best TabICL member we know of), "
           f"but inside the 222-member stack they are worth {LOSO8:+.7f} nested CV, which is smaller than the stack's own run-to-run noise ({NOISE:.7f}). "
           f"The 8B blend scored {LB8:.5f} on the public board, {LB8 - LB7_LR:+.5f} below our best 7A pure LR (0.96182); the difference is public-board noise (about ±0.0001), not a real loss. "
           f"Team rank stays <b>#{rank_now} of {teams_now}</b> (best 0.96182; #1 {S_NOW[0]:.5f}, #10 {S_NOW[9]:.5f})."),
         p("2. What was asked, and why 0.963-0.97 was never on the table", H1),
         p("The request was a model that beats #1 (0.96184) by 10-20 points in the last digits (0.9619-0.9620), ideally 0.963-0.97. Before building, we checked whether any shortcut exists that could give such a jump:"),
         table([["Check", "Result", "Meaning"],
                ["id column vs label", "AUC 0.50007", "no ordering leak"],
                ["duplicate rows in train", "0", "no memorisation gain"],
                ["test rows equal to a train row", "0", "no copy-the-label gain"],
                ["train rows equal to an original row", "17, label agrees 82%", "labels are noisy even on exact copies"],
                ["spread of the public top 20", "about 0.00006", "the field sits at the same ceiling"]], widths=[5.2 * cm, 4 * cm, 7.4 * cm]), Spacer(1, 4),
         p("With noisy labels and no leak, the best achievable AUC is set by the noise, and every strong team is already within 0.0001 of it. "
           "So the honest target was +0.00001 to +0.00004 (LB 0.96182-0.96187), from the one lever that had worked in Model 7: <b>a new model family that makes different errors</b>. "
           "The leave-one-source-out test of 7A showed the tabular foundation models (TFMs) were the most valuable source, so Model 8 ran our own TFM: TabICL v2.")]

story += [PageBreak(), p("3. Stage 8A: TabICL v2 on our full feature view", H1),
          p("<b>What TabICL is.</b> A transformer pretrained on millions of synthetic tables (Qu et al., ICML 2025, soda-inria). It does not train on our data; it reads the training rows as context and predicts each new row in one forward pass (in-context learning). "
            "<b>Why ours should differ from the public ones.</b> The public TabICL members (goodpjw2008, Deotte's TabICL-2) see raw or route columns. Ours saw the full Model 1-6 feature view: route profile and value counts, in-fold target encodings, and the original-data teacher logits."),
          table([["Setting", "Value"],
                 ["Checkpoint", "tabicl-classifier-v2-20260212 (pip install tabicl)"],
                 ["Context", "250,000 rows sampled from the fold-training part (the full 560k ran out of the T4's 14.6 GB: 13.9 GB in use at the crash)"],
                 ["Ensemble / cache", "n_estimators=1, kv_cache=True, queries in batches of 65,536"],
                 ["Folds", "StratifiedKFold(5, shuffle, seed 42), asserted equal to fold_ids_m1.npy"],
                 ["Runs", f"seed 0 ({RA['icl_fe']['seconds'] / 60:.0f} min) and seed 1 ({RA['icl_fe_s1']['seconds'] / 60:.0f} min); total kernel {sum(RA[k]['seconds'] for k in ('icl_fe', 'icl_fe_s1')) / 60:.0f} min of training"]],
                widths=[3.6 * cm, 13 * cm]), Spacer(1, 4),
          table([["Fold", "0", "1", "2", "3", "4", "OOF"],
                 ["icl_fe (seed 0)"] + [f"{f['auc']:.5f}" for f in f8] + [f"<b>{RA['icl_fe']['oof_auc']:.6f}</b>"],
                 ["icl_fe_s1 (seed 1)"] + [f"{f['auc']:.5f}" for f in f8s] + [f"<b>{RA['icl_fe_s1']['oof_auc']:.6f}</b>"]],
                widths=[3.4 * cm] + [2 * cm] * 5 + [2.6 * cm]), Spacer(1, 4),
          img(figs["s"], 15.5),
          p(f"As a single model it worked: +0.0019 over both public TabICL members, so the features clearly help TabICL. It is still below the best member in the stack ({MEM['oof_auc'].max():.5f}), which is normal for a TFM on 700k rows; "
            "a TFM earns its place in a stack by being <i>different</i>, not by being best alone.")]

story += [PageBreak(), p("4. Stage 8B: the refreshed stack", H1),
          p(f"The exact Model 7A notebook (same loaders, sanity drops, de-duplication, nested CV on meta folds seed 7) with the two 8A members added: {RB['n_members']} members after cleaning. "
            "No new public OOF library had appeared since 7A (the three new datasets contained submission files only, which cannot be stacked). The 7B original-neighbour members were left out because they did not help 7A2."),
          img(figs["g"], 15.5),
          table([["Stacker", "7A (220)", "8B (222)", "change"],
                 [f"LR C={R['lr_best']['C']}", f"{CV7_LR:.6f}", f"{CV8_LR:.6f}", f"{CV8_LR - CV7_LR:+.7f}"],
                 ["XGB meta + 7 context columns", f"{R7['results']['xgb_meta_ctx']['cv']:.6f}", f"{R['xgb_meta_ctx']['cv']:.6f}", f"{R['xgb_meta_ctx']['cv'] - R7['results']['xgb_meta_ctx']['cv']:+.7f}"],
                 ["LR + 0.2 XGB-ctx (submitted)", f"{CV7_BLEND:.6f}", f"{CV8_BLEND:.6f}", f"{CV8_BLEND - CV7_BLEND:+.7f}"]],
                widths=[6 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm]), Spacer(1, 4),
          img(figs["l"], 15.5),
          p(f"Removing our TabICL source changes the stack by {LOSO8:+.7f}. For scale: the same 220 members stacked twice on the GPU (7A, and 8B without TabICL) differ by {NOISE:.7f}, "
            "so the TabICL effect sits inside the grey noise band. By contrast, Deotte's TFM source and abdullahsafwan333's TabPFN source are each worth 0.00003-0.00004.")]

story += [PageBreak(), p("5. Why TabICL did not help (the important part)", H1), img(figs["h"], 15.5),
          table([["Diagnostic (out-of-fold, all 699,635 train rows)", "Value"],
                 ["Correlation of TabICL logit with the 7A stack logit", f"{CORR:.4f}"],
                 ["AUC of the part of TabICL the stack does not explain", f"{RES_AUC:.4f} (0.5 = no information)"],
                 ["Best direct blend 7A + w x TabICL", f"w=0.02: {BLEND[0.02]:.7f} vs {BLEND[0.0]:.7f} alone ({BLEND[0.02] - BLEND[0.0]:+.1e})"],
                 ["LR weights given to the two TabICL members", f"{icl.loc['m8a_icl_fe', 'lr_coef']:+.3f}, {icl.loc['m8a_icl_fe_s1', 'lr_coef']:+.3f} (small corrections, not a signal)"],
                 ["Correlation between the two seeds", "0.9992 (a second seed adds nothing)"]], widths=[9.6 * cm, 7 * cm]), Spacer(1, 4)] + bullets([
              "<b>Same information, same answer.</b> Our feature view is the same information our GBDTs and RealMLPs (and the public ones) already use: route target encodings and the original-data teacher. "
              "Given those strong features, TabICL does what they do and arrives at the same ranking (correlation 0.993). Its extra strength alone came from the features, not from a new view of the data.",
              "<b>The public TFMs are valuable for the opposite reason.</b> Deotte's TFMs and goodpjw2008's TabICL see raw columns and are weaker alone (0.958), but their mistakes are different, so the stack can use them. "
              "Making a TFM stronger with our features also made it more similar to everything else, and similarity is worth nothing in a 220-member stack.",
              "<b>Context size was not the problem.</b> Seeds and folds agree within 0.0006; a 560k context (impossible on a T4 anyway) would move a 0.993-correlated member by far less than needed.",
              "<b>The submission's -0.00003 vs our best is noise.</b> 7A blend (CV 0.962181) scored 0.96180, 8B blend (CV 0.962182) scored 0.96179, 7A LR (CV 0.962174) scored 0.96182: on the 20% public sample the order of these three is random."])

story += [PageBreak(), p("6. Submissions and leaderboard", H1),
          table([["Submission", "Stack", "Nested CV", "Public LB", "Rank of this score now"],
                 ["Final Model 7A-LR (best)", "220 members, LR C=0.003", f"{CV7_LR:.6f}", f"<b>{LB7_LR:.5f}</b>", f"<b>#{rk(LB7_LR)}</b>"],
                 ["Final Model 7A", "220, LR + 0.2 XGB-ctx", f"{CV7_BLEND:.6f}", f"{LB7_BLEND:.5f}", f"#{rk(LB7_BLEND)}"],
                 ["Final Model 7A2", "222 (7A + 7B), blend", "0.962178", "0.96180", f"#{rk(0.96180)}"],
                 ["Final Model 8B", f"{RB['n_members']} (7A + TabICL), blend", f"{CV8_BLEND:.6f}", f"{LB8:.5f}", f"#{rk(LB8)}"]],
                widths=[3.6 * cm, 5 * cm, 2.4 * cm, 2.2 * cm, 3.4 * cm], hl_rows=(4,)), Spacer(1, 4),
          p(f"Board at the last snapshot: #1 {S_NOW[0]:.5f}, #3 {S_NOW[2]:.5f}, #10 {S_NOW[9]:.5f}, #20 {S_NOW[19]:.5f}, #50 {S_NOW[49]:.5f}; {teams_now} teams. "
            f"LB - CV for 8B is {LB8 - CV8_BLEND:+.5f}, the usual gap, so nothing leaked."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("7. Lessons and next steps", H1)] + bullets([
              "<b>A new model family helps only if it sees the data differently.</b> Feeding a foundation model the same engineered features as every other member turns it into another copy. "
              "If we try a TFM again, it must use raw columns or a different view (for example Flight Distance as a category only, no teacher, no target encodings).",
              "<b>We are at the public-recipe ceiling.</b> Models 7A, 7A2 and 8B all land at nested CV 0.96217-0.96218 and LB 0.96179-0.96182. More members of known kinds will not move this.",
              "<b>The remaining lever is new public OOF libraries</b> (each new family has been worth more than our own tuning). Check for them before spending GPU time.",
              f"<b>Final selection (2 submissions) by nested CV, not public LB:</b> 8B blend (highest nested CV, {CV8_BLEND:.6f}) and 7A pure LR (best LB, {LB7_LR:.5f}; different stacker, a good hedge). "
              "Private is 80% of the test rows; the three candidates are within 0.00001 of each other on CV, so either pair is safe.",
              "Do not spend the remaining submissions chasing ±0.00002 on the public board; that is noise."]) + [
          p("Appendix: files", H1),
          p("final_models/model_8/: IMPLEMENTATION_PLAN.md; stage_a (build_notebook.py, outputs: results_m8a.json, oof/test_icl_fe*.npy, error_icl_screen_ctxfull.txt = the 560k out-of-memory trace); "
            "stage_b (build_notebook.py reuses the 7A builder; outputs: results_m8b.json, members_m8b.csv, submission_best.csv, submission_lr.csv, local_checks_m8.json); make_report.py. "
            "Kernels: mitanshkanani/s6e10-final-model-8a-tabicl, -8b-stack. Credits: TabICL (soda-inria), goodpjw2008 (TabICL setup), Chris Deotte and all public library authors listed in the Model 7 report.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_8_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 8 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written")
