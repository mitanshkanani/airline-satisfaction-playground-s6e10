"""Builds Final_Model_14_Report.pdf (CPU rank blend of our stacks with public stacks).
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
names = ["M12 rank-avg\n(ours)", "M13B\n(ours)", "M11\n(ours, prev best)", "denpugovkin", "nina 0.96193", "samanyu 0.96194",
         "B1 50 ours\n+50 nina", "B2 40/40\n+20 den", "B3 50 ours\n+50 samanyu"]
vals = [0.96185, 0.96186, 0.96187, 0.96183, 0.96193, 0.96194, LB1, LB2, LB3]
cols = [C1, C1, C1, MUTED, MUTED, MUTED, C2, C2, C2]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(range(len(vals)), vals, color=cols)
for i, v in enumerate(vals): ax.text(i, v + 0.000003, f"{v:.5f}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=7.2)
ax.set_ylim(0.96175, 0.96200); ax.set_ylabel("public LB AUC")
ax.set_title("Inputs (blue = ours, grey = public files) and Model 14 blends (orange)", fontsize=10)
f1 = save(fig, "m14_lb.png")

# Figure 2: rank correlation matrix (measured in the kernel)
labs = ["ours", "nina 0.96193", "denpugovkin", "samanyu 0.96194"]
M = np.array([[1, .99952, .99823, .99936], [.99952, 1, .99892, .99996], [.99823, .99892, 1, .99862], [.99936, .99996, .99862, 1]])
fig, ax = plt.subplots(figsize=(5.2, 4))
im = ax.imshow(M, cmap="Blues", vmin=0.998, vmax=1); ax.grid(False)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{M[i, j]:.5f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.9995 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labs, rotation=20, fontsize=8); ax.set_yticks(range(4)); ax.set_yticklabels(labs, fontsize=8)
ax.set_title("Test-rank correlation between the inputs", fontsize=10)
f2 = save(fig, "m14_corr.png")

S = []
S += [p("Final Model 14: our stacks x public stacks, rank blend", H1),
      p(f"<b>Result:</b> best public LB <b>{max(LB1, LB2, LB3):.5f}</b> (new team best, previous 0.96187), "
        f"rank <b>#{RANK}/{TEAMS}</b> on 2026-10-18 (was #195 before this model). 0 GPU hours: one CPU kernel, ~30 s of compute. "
        "3 submissions used."),
      p("Why this approach", H1),
      *bullets(["Models 7-13 showed our stack is saturated: every new model family (TabICL, FM/FFM/DeepFM, TabPFN route-local, "
                "route-token Transformer) added less than 0.00003 CV. A 6 h GPU run for more TabPFN seeds was expected to add ~0, "
                "so it was dropped to save GPU quota.",
                "The board is compressed: rank 10 = 0.96197, rank 150 = 0.96188, 123 teams at 0.96190 or better, most of them "
                "submitting the same public blend files.",
                "Our stack and the top public blends are built from overlapping but differently weighted member pools. Their test "
                "rankings correlate only 0.9995 (denpugovkin: 0.9982), while public files copied from each other sit at 0.9996+. "
                "Averaging two equally strong but different rankings cancels part of each one's error."]),
      p("What the notebook does (kernel <i>mitanshkanani/s6e10-final-model-14-blend</i>, CPU)", H1),
      *bullets(["<b>ours</b> = mean percentile rank of M11 best (LB 0.96187), M12 rank-avg top3 (0.96185), M13B LR no-stack C=0.003 (0.96186).",
                "<b>Public inputs</b>: nina2025 <i>ps-s6e10-7 / 0.96193.csv</i>, denpugovkin passenger-context ensemble (0.96183), "
                "samanyu1808 rank continuation (0.96194, an extrapolation along the nina blend path).",
                "Everything is blended on percentile ranks (AUC only uses the order), five files written, three submitted."]),
      Image(str(f2), width=9.5 * cm, height=7.3 * cm),
      p("Results", H1),
      table([["File", "Weights", "Public LB"],
             ["previous best (M11)", "ours only (M11)", "0.96187"],
             ["B1", "50 ours + 50 nina 0.96193", f"{LB1:.5f}"],
             ["B2", "40 ours + 40 nina + 20 denpugovkin", f"{LB2:.5f}"],
             ["B3", "50 ours + 50 samanyu 0.96194", f"{LB3:.5f}"]],
            widths=[3.5 * cm, 8 * cm, 3 * cm], hl_rows=(4,)),
      Image(str(f1), width=17 * cm, height=6.8 * cm),
      p("What went right, what did not", H1),
      *bullets([f"All three blends beat our previous best (+0.00003 to +0.00004), so mixing in a different stack helps on the public board.",
                f"None of the blends beat the best public input itself (0.96193/0.96194): blending moved us into the crowded band, "
                "not above it. The blend sits between its parents, as expected when one parent is 0.00007 better on the public 20%.",
                "Adding denpugovkin (B2) did not help, matching goodpjw2008's published dose-response: his file is different but "
                "not better.",
                "<b>Caveat:</b> public files have no OOF predictions, so these weights could not be checked by CV. The public files "
                "were themselves tuned on the public LB (nina's blend path, samanyu's extrapolation T=1.5), so part of their "
                "+0.00007 lead over us may vanish on the private 80%."]),
      p("Decision for the final 2 submissions", H1),
      *bullets(["Hedge: one pure stack of ours (best honest CV: Model 12 rank-avg, CV 0.962231) and one blend (B1 50/50 with "
                "nina 0.96193, LB 0.96190, the least extrapolated of the blends). If the public files are LB-overfit, the pure "
                "stack protects the private rank; if they are genuinely better, the blend captures half of it.",
                "B3 has the best public score but leans on an extrapolated file (samanyu T=1.5); it is a reasonable alternative "
                "to B1 if the user prefers the public number."])]

doc = SimpleDocTemplate(str(HERE / "Final_Model_14_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Final Model 14 Report")
doc.build(S)
print("written", HERE / "Final_Model_14_Report.pdf")
