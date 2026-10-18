"""Builds Final_Model_17_Report.pdf (rank continuation away from our stack). Run: python make_report.py"""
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
T = [-1.0, -0.5, -0.3, 0.0, 0.2, 0.35, 0.5, 0.8]           # T=-1 ours, -0.5 50/50 blend, -0.3 S2 (approx 40/60), 0 = samanyu
LB = [0.96187, 0.96191, 0.96192, 0.96194, 0.96195, 0.96195, 0.96196, 0.96195]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(T, LB, "o-", color="#2a78d6")
for t, v in zip(T, LB): ax.annotate(f"{v:.5f}", (t, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
ax.axhline(0.96197, color="#eb6834", ls="--", lw=1); ax.text(-1, 0.961972, "top-10 cutoff 0.96197", color="#eb6834", fontsize=8)
ax.set_xlabel("T in  sam + T (sam - ours)   (T=-1: ours only, T=0: samanyu file)"); ax.set_ylabel("public LB")
ax.set_title("Public LB along the line through our stack and the public file", fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); f1 = FIG / "m17_path.png"; fig.savefig(f1, dpi=170); plt.close(fig)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=8, spaceAfter=5)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=4)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bl = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]
tb = Table([["File", "Formula (percentile ranks)", "Public LB"],
            ["x1_T020", "1.20 sam - 0.20 ours", "0.96195"], ["x2_T035", "1.35 sam - 0.35 ours", "0.96195"],
            ["x3_T050", "1.50 sam - 0.50 ours", "0.96196 (best)"], ["x4_T080", "1.80 sam - 0.80 ours", "0.96195"]],
           colWidths=[3 * cm, 8 * cm, 3.5 * cm])
tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")),
                        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#fdeee6")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e4e3df"))]))
S = [p("Final Model 17: rank continuation away from our stack", H1),
     p("<b>Result:</b> best public LB <b>0.96196</b> (x3, T=0.5), team rank <b>#11/2237</b> on 2026-10-18 (was #43 after Model 15, "
       "#195 this morning). CPU only, 0 GPU. 4 submissions (10 of 10 used on 2026-10-18)."),
     p("Why", H1),
     *bl(["The crowd at 0.96190-0.96194 (95 teams) submits public files as-is: nina2025 <i>0.96193.csv</i> and samanyu1808's "
          "continuation (0.96194). There is no hidden trick behind it.",
          "On the public board our stack (0.96187) is worse than the samanyu file (0.96194), so the rank difference "
          "<i>sam - ours</i> points in the direction the public board rewards. samanyu used the same idea along nina's blend path.",
          "Model 17 steps past the public file along that line: <i>rank(sam + T (sam - ours))</i>."]),
     p("Results", H1), tb, Image(str(f1), width=16 * cm, height=7.2 * cm),
     p("What it means (read before choosing final submissions)", H1),
     *bl(["The curve is flat-topped: +0.00002 over the samanyu file at T=0.5, then falling at T=0.8. The steps are 0.00001, i.e. "
          "inside the public-board noise (sd ~0.00008 per file), so the peak position itself is noisy.",
          "This is a <b>public-board probe</b>: it pushes rows where our stack and the public file disagree toward the public "
          "file's opinion, which was itself tuned on the public 20%. On the private 80% the effect is unknown and can be "
          "negative (it partly undoes what our stack corrects).",
          "<b>OOF check (added after submission):</b> the same move on out-of-fold predictions, with the public twin "
          "(goodpjw stack245 + Dariush stack247, the core of the public path) in place of samanyu: ours 0.962333, twin "
          "0.962222, twin + 0.5 (twin - ours) <b>0.962099</b>, twin + 0.8 (twin - ours) 0.962002. On 700k labelled rows "
          "moving away from our stack LOSES 0.00012-0.00022. The public-board gain is very likely noise on the 20% split and "
          "Model 17 should be expected to drop on the private board.",
          "<b>Final-2 decision unchanged:</b> Model 12 rank-avg (pure stack, best honest CV 0.962231) + Model 15 S2 "
          "(40 ours / 60 samanyu, LB 0.96192). Model 17 files should not be final picks unless the user accepts private risk."])]
SimpleDocTemplate(str(HERE / "Final_Model_17_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                  topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="Final Model 17 Report").build(S)
print("written", HERE / "Final_Model_17_Report.pdf")
