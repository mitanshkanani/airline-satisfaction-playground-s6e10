"""Builds Final_Model_19_Report.pdf (fold-nested pseudo-labelling). Run: python make_report.py"""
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
R = json.load(open(HERE / "outputs_19a" / "results_m19a.json"))
V = ["soft", "hard", "hard_conf"]; COL = {"soft": "#2a78d6", "hard": "#eb6834", "hard_conf": "#b9b8b3"}

fig, ax = plt.subplots(figsize=(8.5, 3.4))
for v in V:
    d = [(R[f"fold{k}"][v] - R[f"fold{k}"]["teacher"]) * 1e5 for k in range(5)]
    ax.plot(range(1, 6), d, "o-", color=COL[v], label=f"{v}: {R[v + '_delta'] * 1e5:+.1f}e-5 overall, {R[v + '_folds_up']}/5 folds up")
ax.axhline(0, color="#52514e", lw=0.8); ax.set_xticks(range(1, 6)); ax.set_xlabel("outer fold")
ax.set_ylabel("student - teacher AUC (x 1e-5)"); ax.legend(fontsize=8, frameon=False)
ax.set_title("19A: pseudo-labelled students vs the teacher, per fold", fontsize=10, loc="left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); f1 = FIG / "m19_folds.png"; fig.savefig(f1, dpi=170); plt.close(fig)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=8, spaceAfter=5)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=6, spaceAfter=3)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=4)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bl = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]
tb = Table([["Variant", "OOF AUC", "vs teacher", "folds up", "in our stack (3 meta seeds)"],
            ["teacher (base XGB)", f"{R['teacher']:.6f}", "-", "-", "0.962331 (= stack alone)"],
            ["soft pseudo-labels", f"{R['soft']:.6f}", f"{R['soft_delta']:+.6f}", f"{R['soft_folds_up']}/5", "0.962331 (+0.000000)"],
            ["hard pseudo-labels", f"{R['hard']:.6f}", f"{R['hard_delta']:+.6f}", f"{R['hard_folds_up']}/5", "-"],
            ["hard, confident only", f"{R['hard_conf']:.6f}", f"{R['hard_conf_delta']:+.6f}", f"{R['hard_conf_folds_up']}/5", "-"]],
           colWidths=[3.8 * cm, 2.4 * cm, 2.4 * cm, 1.8 * cm, 5.4 * cm])
tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")),
                        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#fdeee6")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e4e3df"))]))
S = [p("Final Model 19: fold-nested pseudo-labelling of the test rows", H1),
     p("<b>Result:</b> soft pseudo-labels lift a single XGB by <b>+0.000043</b> (3/5 folds) and its public LB from 0.96015 "
       "(18A single XGB) to <b>0.96028</b>, but add <b>0</b> to our stack. Public rank #297/3058, best LB unchanged 0.96196. "
       f"GPU: about 4 minutes (whole run {R['total_minutes']} min)."),
     p("Why this was worth testing", H2),
     *bl(["The 300k test rows come from the same generator and carry no labels. Pseudo-labelling turns them into extra training "
          "rows. Our earlier attempt used the full-train stack as teacher and leaked (route target encodings over all train "
          "carried the validation labels into the pseudo-labels): CV up, LB down.",
          "<b>Fix:</b> for outer fold k the teacher is an XGB trained on folds != k only. Its test predictions become the labels; "
          "the student trains on folds != k plus the labelled test rows and is scored on fold k. No label of fold k can reach it.",
          "Three students: soft (each test row twice, label 1 with weight p and label 0 with weight 1-p), hard (round p), "
          "hard-confident (only p &lt; 0.05 or p &gt; 0.95, about 61% of test rows)."]),
     tb, Image(str(f1), width=16 * cm, height=6.4 * cm),
     p("What it means", H2),
     *bl(["Soft labels help a little; hard labels hurt (-0.00024): with ~3.5% label noise, rounding the teacher's probabilities "
          "throws away its uncertainty and teaches the student to be overconfident.",
          "The soft student is 0.9944 correlated with our stack. What it learns from the test rows is the teacher's own view, "
          "which the stack already contains through ~270 members. Stack AUC is unchanged on all 3 meta seeds.",
          "A stronger teacher (the stack itself) cannot be used honestly: its test predictions come from members fitted on all "
          "train folds, which is exactly the leak we saw before. Re-fitting all 270 members per fold is not possible in the time left.",
          "Discussion check (10-26): the best honest numbers posted by others (OOF 0.96238 Jiatian Zhang, 0.962142 ZeKai) are at "
          "the same ceiling as our stack (OOF 0.962333, honest nested 0.962231).",
          "<b>Final-2 picks unchanged:</b> Model 12 rank-avg + Model 15 S2."])]
SimpleDocTemplate(str(HERE / "Final_Model_19_Report.pdf"), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                  topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="Final Model 19 Report").build(S)
print("written", HERE / "Final_Model_19_Report.pdf")
