"""Builds Final_Model_20_Report.pdf (code-tab scan + 20B noise-cleaned LR stack). Run: python make_report.py <LB> <rank> <teams>"""
import json, sys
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
LB, RANK, TEAMS = (sys.argv[1:4] + ["?", "?", "?"])[:3]
R = json.load(open(HERE / "outputs_20b" / "results_m20b.json"))
T = R["table"]
V = ["soft_0.2", "soft_0.5", "weight_1-e2", "drop_0.95", "drop_0.80", "drop_0.90"]
LAB = {"soft_0.2": "soft labels 0.2", "soft_0.5": "soft labels 0.5", "weight_1-e2": "weight 1 - err^2",
       "drop_0.95": "drop err > 0.95", "drop_0.80": "drop err > 0.80", "drop_0.90": "drop err > 0.90"}

fig, ax = plt.subplots(figsize=(8.5, 3.4))
d = [T[v]["delta"] * 1e5 for v in V]
ax.barh(range(len(V)), d, color=["#2a78d6" if x > -2 else "#eb6834" for x in d], height=0.6)
for i, x in enumerate(d): ax.text(x - 2, i, f"{x:+.1f}", va="center", ha="right", fontsize=8)
ax.set_yticks(range(len(V)), [LAB[v] for v in V], fontsize=8.5); ax.invert_yaxis()
ax.axvline(0, color="#52514e", lw=0.8); ax.set_xlabel("nested CV change vs plain LR stack (x 1e-5, mean of 3 meta seeds)")
ax.set_title("20B: every way of cleaning noisy labels makes the stack worse (0/3 seeds up for all)", fontsize=9.5, loc="left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); f1 = FIG / "m20b_variants.png"; fig.savefig(f1, dpi=170); plt.close(fig)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=8, spaceAfter=5)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=6, spaceAfter=3)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=4)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bl = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]
rows = [["Variant (inside each meta fold)", "nested CV (3 seeds)", "vs plain LR", "seeds up"]]
rows.append(["plain LR stack (C=0.01, 270 members)", f"{T['lr']['mean']:.6f}", "-", "-"])
for v in V: rows.append([LAB[v], f"{T[v]['mean']:.6f}", f"{T[v]['delta']:+.6f}", f"{T[v]['up_vs_lr']}/3"])
tb = Table(rows, colWidths=[6.6 * cm, 3.4 * cm, 2.8 * cm, 2.0 * cm])
tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e4e3df"))]))
sh = R["share_err_gt"]
S = [p("Final Model 20: code-tab scan + noise-cleaned stack", H1),
     p(f"<b>Result: no gain.</b> The top public notebooks hide no trick, and cleaning noisy labels makes our stack worse. "
       f"Best variant (soft labels 0.2) submitted: <b>LB {LB}</b>. Public rank #{RANK}/{TEAMS}, best LB unchanged 0.96196. GPU used: 0 (CPU kernel, ~4 h)."),
     p("Part 1 - what the top public notebooks do", H2),
     *bl(["Code tab sorted by score: the best public notebook is <b>0.96213</b> (8 notebooks tie), then 0.96209 / 0.96208. None is higher.",
          "All of them score through the same public CSV files (nina2025 ps-s6e10-7 + a TabPFN output at weight ~0.1). "
          "kirilltym's 'row-order correction' re-orders the models inside each row of a blend; it is not a data leak. "
          "The '(Invalid)' notebook is a standard pipeline plus the same public blend.",
          "The 78-vote 'Secrets to Satisfaction' notebook builds a real 199-member LR stack: honest nested CV 0.96213, below ours "
          "(0.962231). Its public 0.96213 comes from 85% nina blend + 10% TabPFN - the recipe that loses on our 700k labelled rows (Model 18).",
          "Its members are already in our 272-member matrix, except najiama's 7 blend OOFs: CPU check adds -0.000014 to +0.000001."]),
     p("Part 2 - 20B: does label noise hurt the stacker?", H2),
     *bl(["<b>Idea:</b> ~3.5% of train labels look like random flips. Log-loss gives confidently-wrong rows the largest gradients, so "
          "they might pull the LR weights. Inside each meta fold the LR is fitted on the training part, rows with |y - p| above a "
          "threshold are dropped / down-weighted / soft-labelled, the LR is refitted and the held-out fold is scored with its "
          "<b>original</b> labels.",
          f"Share of training rows flagged: err &gt; 0.95: {sh['0.95']:.1%}, &gt; 0.9: {sh['0.9']:.1%}, &gt; 0.8: {sh['0.8']:.1%} - "
          "about the noise rate, as expected."]),
     tb, Image(str(f1), width=16 * cm, height=6.4 * cm),
     p("Why it failed", H2),
     *bl(["Dropping rows removes real hard examples together with the flips. The held-out fold still contains its flipped and "
          "hard rows, so a stacker that never saw such rows ranks them worse (-0.0003 to -0.0009).",
          "Soft labels and down-weighting are milder but still lose: when the flips are spread evenly (Model 9: flip rate flat "
          "4.0-4.7% in every region), they change the scale of the LR weights, not their direction - and AUC only depends on the direction.",
          "Together with Model 18B (AUC-direct) this closes the stacker side: plain log-loss LR on logits is already the best ranking we can get from these members.",
          "<b>Final-2 picks unchanged:</b> Model 12 rank-avg + Model 15 S2."])]
SimpleDocTemplate(str(HERE / "Final_Model_20_Report.pdf"), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                  topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="Final Model 20 Report").build(S)
print("written", HERE / "Final_Model_20_Report.pdf")
