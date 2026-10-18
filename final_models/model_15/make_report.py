"""Builds Final_Model_15_Report.pdf (CPU rank blend of our stacks with public stacks).
Run: python make_report.py <LB b1> <LB b2> <LB b3> <rank> <teams>"""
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

HERE = Path(__file__).resolve().parent
FIG = HERE / "report_figures"; FIG.mkdir(exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
LB1, LB2, LB3 = (float(a) for a in sys.argv[1:4]); RANK, TEAMS = sys.argv[4], sys.argv[5]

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
    t.setStyle(TableStyle(st)); return t


def save(fig, name):
    for a in fig.axes: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); pth = FIG / name; fig.savefig(pth, dpi=170); plt.close(fig); return pth


# Figure 1: public LB of inputs vs blends
names = ["M11\n(ours)", "M14 B3\n50/50\n(prev best)", "samanyu\n0.96194", "S1 30 ours\n+70 sam", "S2 40 ours\n+60 sam", "S3 30/55\n+15 den"]
vals = [0.96187, 0.96191, 0.96194, LB1, LB2, LB3]
cols = [C1, C1, MUTED, C2, C2, C2]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(range(len(vals)), vals, color=cols)
for i, v in enumerate(vals): ax.text(i, v + 0.000003, f"{v:.5f}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=7.2)
ax.set_ylim(0.96175, 0.96200); ax.set_ylabel("public LB AUC")
ax.set_title("Model 15 weight sweep (orange) vs ours and the public input", fontsize=10)
f1 = save(fig, "m15_lb.png")

# Figure 2: rank correlation matrix (measured in the kernel)
labs = ["ours", "nina 0.96193", "denpugovkin", "samanyu 0.96194"]
M = np.array([[1, .99952, .99823, .99936], [.99952, 1, .99892, .99996], [.99823, .99892, 1, .99862], [.99936, .99996, .99862, 1]])
fig, ax = plt.subplots(figsize=(5.2, 4))
im = ax.imshow(M, cmap="Blues", vmin=0.998, vmax=1); ax.grid(False)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{M[i, j]:.5f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.9995 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labs, rotation=20, fontsize=8); ax.set_yticks(range(4)); ax.set_yticklabels(labs, fontsize=8)
ax.set_title("Test-rank correlation between the inputs", fontsize=10)
f2 = save(fig, "m15_corr.png")

S = []
S += [p("Final Model 15: weight sweep of the Model 14 rank blend", H1),
      p(f"<b>Result:</b> best public LB <b>{max(LB1, LB2, LB3):.5f}</b> (team best, Model 14 B3 was 0.96191), rank "
        f"<b>#{RANK}/{TEAMS}</b> on 2026-10-18 (was #58 after Model 14, #195 before). 0 GPU hours (CPU kernel "
        "<i>mitanshkanani/s6e10-final-model-15-blendsweep</i>). 3 submissions used."),
      p("Why", H1),
      *bullets(["Model 14 showed: ours alone 0.96187, 50/50 with samanyu's 0.96194 file gives 0.96191. The public file is "
                "0.00007 better on the public 20%, so moving weight toward it should lift the public score further.",
                "Den Pugovkin's file (rank corr 0.998 with ours) was retried at 15% as the only genuinely different public input."]),
      p("Results", H1),
      table([["File", "Weights (percentile ranks)", "Public LB"],
             ["M14 B3 (prev best)", "50 ours + 50 samanyu", "0.96191"],
             ["S1", "30 ours + 70 samanyu", f"{LB1:.5f}"],
             ["S2", "40 ours + 60 samanyu", f"{LB2:.5f}"],
             ["S3", "30 ours + 55 samanyu + 15 denpugovkin", f"{LB3:.5f}"]], widths=[3.5 * cm, 8 * cm, 3 * cm], hl_rows=(2, 3)),
      Image(str(f1), width=17 * cm, height=6.8 * cm),
      p("What it means", H1),
      *bullets(["+0.00001 over Model 14: the curve is flat between 40% and 70% public weight. We are now inside the crowded band "
                "(0.96190-0.96194) where public-board differences are noise (sd ~0.00008 per file).",
                "Den Pugovkin's file again adds nothing (S3 0.96191 < S1 0.96192), matching Model 14 and goodpjw2008's sweep.",
                "<b>What went wrong / limits:</b> blending cannot get above its best input; the best public input is 0.96194 and "
                "top 3 is 0.96238 (+0.00044). No public method or our 14 models comes close; the 0.963 teams use something unpublished.",
                "<b>Final-2 hedge unchanged:</b> Model 12 rank-avg (pure stack, best honest CV 0.962231) + one public blend "
                "(S2 40/60, LB 0.96192, keeps 40% of our own ranking)."])]

doc = SimpleDocTemplate(str(HERE / "Final_Model_15_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Final Model 15 Report")
doc.build(S)
print("written", HERE / "Final_Model_15_Report.pdf")
