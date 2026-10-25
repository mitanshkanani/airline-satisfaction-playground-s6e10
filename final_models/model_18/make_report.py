"""Builds Final_Model_18_Report.pdf (18A GPT-2 generator surrogate, 18B AUC-direct stack, 0.96213-recipe OOF check).
Run: python make_report.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle

HERE = Path(__file__).resolve().parent
FIG = HERE / "report_figures"; FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK2 = "#2a78d6", "#eb6834", "#b9b8b3", "#52514e"
A = json.load(open(HERE / "outputs_18a" / "results_m18a.json"))
CVB = json.load(open(HERE / "outputs_18b" / "cv_m18b.json"))

def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)

# fig 1: 18A single-signal AUCs
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ep = [h["epoch"] + 1 for h in A["train_hist"]]; ho = [h["holdout_auc"] for h in A["train_hist"]]
ax[0].plot(ep, ho, "o-", color=BLUE)
for e, v in zip(ep, ho): ax[0].annotate(f"{v:.4f}", (e, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
ax[0].set_xticks(ep); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("AUC on 5,000 held-out ORIGINAL rows")
ax[0].set_title("GPT-2 surrogate learns the original data well", fontsize=9.5, loc="left"); clean(ax[0])
lab = ["GPT-2 LLR\n(3 orders)", "original-data\nteacher (LGBM)", "XGB base", "XGB base\n+ LLR"]
val = [A["llr_mean_auc"], A["og_teacher_auc"], A["xgb_base"]["auc"], A["xgb_base_plus_llr"]["auc"]]
b = ax[1].bar(range(4), val, color=[BLUE, GREY, GREY, ORANGE], width=0.6)
for i, v in enumerate(val): ax[1].text(i, v + 0.0003, f"{v:.5f}", ha="center", fontsize=8)
ax[1].set_ylim(0.948, 0.9625); ax[1].set_xticks(range(4), lab, fontsize=8)
ax[1].set_ylabel("OOF AUC on competition train"); ax[1].set_title("...but on the competition rows it adds nothing", fontsize=9.5, loc="left"); clean(ax[1])
fig.tight_layout(); f1 = FIG / "m18a_aucs.png"; fig.savefig(f1, dpi=170); plt.close(fig)

# fig 2: 18B AUC-direct steps
fig, ax = plt.subplots(figsize=(8, 3.4))
for cfg, c in [("tau0.10_eta0.001", BLUE), ("tau0.03_eta0.001", ORANGE), ("tau0.10_eta0.003", GREY)]:
    for seed, ls in [(7, "-"), (11, "--")]:
        its = [0, 25, 50, 100, 200, 400]
        v = [CVB.get(str(((cfg, it), seed))) for it in its]
        ax.plot(its, v, ls, marker="o", ms=3, color=c, label=f"{cfg} seed {seed}")
ax.set_xlabel("AUC-ascent steps from the LR solution"); ax.set_ylabel("nested CV AUC (held-out meta fold)")
ax.set_title("18B: climbing a smooth AUC on the training fold lowers held-out AUC at every step", fontsize=9.5, loc="left")
ax.legend(fontsize=6.5, ncol=2, frameon=False); clean(ax)
fig.tight_layout(); f2 = FIG / "m18b_steps.png"; fig.savefig(f2, dpi=170); plt.close(fig)

# fig 3: recipe check on OOF
W = [0, 0.02, 0.05, 0.10, 0.15, 0.20]
ours = [0.962333, 0.962333, 0.962330, 0.962321, 0.962310, 0.962300]
twin = [0.962224, 0.962224, 0.962221, 0.962213, 0.962204, 0.962195]
fig, ax = plt.subplots(figsize=(8, 3.0))
ax.plot(W, [v - ours[0] for v in ours], "o-", color=BLUE, label="our M11 stack")
ax.plot(W, [v - twin[0] for v in twin], "o-", color=ORANGE, label="public stack245")
ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("w in  (1-w) rank(stack) + w p_TabPFN"); ax.set_ylabel("OOF AUC change")
ax.set_title("The public 0.96213 recipe (w = 0.1) LOSES on 700k labelled rows", fontsize=9.5, loc="left"); ax.legend(fontsize=8, frameon=False); clean(ax)
fig.tight_layout(); f3 = FIG / "m18_recipe.png"; fig.savefig(f3, dpi=170); plt.close(fig)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=8, spaceAfter=5)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=6, spaceAfter=3)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=4)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bl = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]
tb = Table([["Part", "What", "GPU", "Nested CV / effect", "Public LB"],
            ["18A", "GPT-2 surrogate of the generator, LLR feature into XGB", "1h56m", f"XGB {A['xgb_delta']:+.6f} (1/5 folds up)", "0.96015 (single XGB)"],
            ["18A", "same LLR / XGB as extra members of our stack (CPU check)", "0", "+0.000000 (0.962331 -> 0.962331)", "not submitted"],
            ["18B", "AUC-direct refinement of the LR stack (CPU kernel)", "0", "-0.000013 (25 steps) to -0.0003 (400)", "no file (negative)"],
            ["check", "public 0.96213 recipe: 0.9 rank + 0.1 TabPFN prob (CPU)", "0", "-0.000011 on OOF (both stacks)", "-"]],
           colWidths=[1.2 * cm, 6.6 * cm, 1.3 * cm, 4.9 * cm, 3.0 * cm])
tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e4e3df")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
S = [p("Final Model 18: GPT-2 generator surrogate + AUC-direct stack", H1),
     p("<b>Result: no gain.</b> Both new ideas from the Season 6 winners' write-ups were measured honestly and both add nothing "
       "on top of our stack. Best public LB stays <b>0.96196</b> (Model 17), public rank <b>#292 / 3043</b> on 2026-10-26 "
       "(the board filled with public-file blends at 0.9620-0.9621). GPU used: <b>1h56m</b> (18A only); 18B ran on CPU."),
     tb,
     p("18A - GPT-2 surrogate of the data generator", H2),
     *bl(["<b>Idea</b> (S6E9 2nd place, ~+10u there): the synthetic rows were written by a model trained on the original data. "
          "Fine-tune distilgpt2 on the original rows as text (<i>'Age is 25, Class is Eco, ... satisfaction is'</i>), then score "
          "each competition row: log P(' satisfied') - log P(' neutral or dissatisfied'). Scored in 3 column orders, averaged.",
          f"<b>Training worked</b>: hold-out AUC on original rows {ho[-1]:.4f} after 3 epochs (1 h cap).",
          f"<b>On competition rows</b> the LLR scores AUC {A['llr_mean_auc']:.4f}, below the plain original-data LightGBM teacher "
          f"({A['og_teacher_auc']:.4f}), and is {A['corr_llr_teacher']:.3f} correlated with it. It is a weaker copy of a "
          "feature we already have.",
          f"XGB with the LLR: {A['xgb_base_plus_llr']['auc']:.6f} vs {A['xgb_base']['auc']:.6f} without "
          f"({A['xgb_delta']:+.6f}, 1/5 folds up). In our stack (CPU check, 3 meta seeds): 0.962331 -> 0.962331.",
          "<b>Why it worked in S6E9 and not here:</b> in S6E10 every value is copied from the original data, so the "
          "original-data teacher already captures what the generator 'knows'. The 3.5% label noise cannot be learnt by any "
          "model of the generator. 18B (re-stack with the LLR member) was therefore skipped, saving ~25 min GPU."]),
     Image(str(f1), width=17 * cm, height=5.8 * cm),
     p("18B - AUC-direct stack (CPU)", H2),
     *bl(["<b>Idea</b> (S6E9 2nd place, +1.6u): LR minimises log-loss, but the metric is AUC. Start from the LR weights and "
          "climb a smooth AUC (sigmoid of all positive-negative score gaps, computed with FFT histograms), with |w| fixed.",
          "LR start (sklearn, 270 members, C picked on seed 7 = 0.01): seed 7 0.962217, seed 11 0.962211 - consistent with "
          "Model 12's 0.962231.",
          "<b>Every ascent step lowers held-out AUC</b>, for all 3 settings and both finished seeds. With 270 members that are "
          "0.99 correlated, the extra freedom only fits training-fold noise; log-loss LR is already the AUC optimum here.",
          "The kernel ran out of memory on seed 23 before the final fit, so no test file exists. Not re-run: the result is "
          "clearly negative on 2 of 3 seeds."]),
     Image(str(f2), width=15 * cm, height=6.4 * cm),
     p("Check - is the public 0.96213 recipe real?", H2),
     *bl(["The 0.96213-0.96214 files on the board are 0.9 x rank(public blend) + 0.1 x TabPFN probability. We applied the same "
          "formula to out-of-fold predictions on all 700k labelled rows, with the strongest public TabPFN (ne4, OOF 0.961491).",
          "It <b>loses</b> -0.000011 at w = 0.1 on our stack and -0.000011 on the public stack245; more weight loses more. Its "
          "public gain (+0.0002) comes from the public 20% split only. <b>Expect the 0.9620-0.9621 crowd to fall on the private board.</b>"]),
     Image(str(f3), width=15 * cm, height=5.6 * cm),
     p("What this means", H2),
     *bl(["The honest pool is saturated: new information sources (generator surrogate) and new stackers (AUC-direct) both give 0.",
          "Public rank #292 is a public-board effect: ~280 teams above us submit blends of the same public files tuned on the "
          "public 20%. Our stack's honest CV (0.962231) is among the best published; the private board is where it should count.",
          "<b>Final-2 picks unchanged:</b> Model 12 rank-avg (pure stack) + Model 15 S2 (40 ours / 60 samanyu)."])]
SimpleDocTemplate(str(HERE / "Final_Model_18_Report.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                  topMargin=1.3 * cm, bottomMargin=1.3 * cm, title="Final Model 18 Report").build(S)
print("written", HERE / "Final_Model_18_Report.pdf")
