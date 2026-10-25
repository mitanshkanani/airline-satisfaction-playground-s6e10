"""
Leaderboard tracker for Playground S6E10.

    python leaderboard_tracker.py            # snapshot + plot (default)
    python leaderboard_tracker.py snapshot   # pull public LB + our submissions, append to history
    python leaderboard_tracker.py plot       # redraw rank_over_time + submissions_scores (svg + png)

Each snapshot downloads the full public leaderboard and our submission list via the
Kaggle CLI and appends one row to leaderboard/history.csv. The plot shows:
  left  - our public rank at each snapshot (rank 1 at the top), with the top-10 / top-15 bands
  right - every submission we made, its public score, and where that score would rank on
          today's leaderboard
Run it after every submission (and whenever you want a fresh picture) to build the timeline.
"""
import io, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates

COMP = "playground-series-s6e10"
TEAM_USER = "mitanshkanani"
HERE = Path(__file__).resolve().parent / "leaderboard"
SNAP = HERE / "snapshots"
HIST = HERE / "history.csv"
SUBS = HERE / "submissions.csv"

# palette (validated reference palette, light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
OURS, HIGHLIGHT, OTHERS = "#2a78d6", "#eb6834", "#b9b8b3"


def kaggle(*args):
    out = subprocess.run(["kaggle", "competitions", *args], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"kaggle CLI failed: {out.stderr or out.stdout}")
    # newer CLI versions print an "outdated version" warning line before the CSV
    return "\n".join(l for l in out.stdout.splitlines() if not l.startswith("Warning:"))


def latest_lb():
    files = sorted(SNAP.glob("*.csv"))
    if not files:
        sys.exit("no leaderboard snapshot yet - run `snapshot` first")
    return pd.read_csv(files[-1], encoding="utf-8-sig")


def rank_of(score, lb):
    """Rank a score would get on this leaderboard (ignoring our own team's row)."""
    others = lb[~lb["TeamMemberUserNames"].astype(str).str.contains(TEAM_USER)]
    return int((others["Score"] > score).sum()) + 1


def snapshot():
    SNAP.mkdir(parents=True, exist_ok=True)
    tmp = HERE / "_dl"
    tmp.mkdir(exist_ok=True)
    kaggle("leaderboard", COMP, "-d", "-q", "-p", str(tmp))
    with zipfile.ZipFile(next(tmp.glob("*.zip"))) as z:
        name = z.namelist()[0]
        lb = pd.read_csv(io.BytesIO(z.read(name)), encoding="utf-8-sig")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M")
    lb.to_csv(SNAP / f"public_lb_{stamp}.csv", index=False)

    subs = pd.read_csv(io.StringIO(kaggle("submissions", COMP, "-v", "--page-size", "200")))
    subs.to_csv(SUBS, index=False)

    ours = lb[lb["TeamMemberUserNames"].astype(str).str.contains(TEAM_USER)]
    row = dict(timestamp_utc=stamp, teams=len(lb), top1=lb["Score"].max(),
               top10_cutoff=lb["Score"].nlargest(10).min(), top15_cutoff=lb["Score"].nlargest(15).min(),
               our_rank=int(ours["Rank"].iloc[0]) if len(ours) else None,
               our_best=float(ours["Score"].iloc[0]) if len(ours) else None)
    hist = pd.concat([pd.read_csv(HIST), pd.DataFrame([row])]) if HIST.exists() else pd.DataFrame([row])
    hist.to_csv(HIST, index=False)
    print(f"[{stamp}] rank {row['our_rank']}/{row['teams']}  best {row['our_best']}  "
          f"top1 {row['top1']}  top10 cutoff {row['top10_cutoff']}")


def label_for(r):
    d = str(r.get("description") or "").strip()
    if d and d != "nan":
        return d.split("|")[0].strip()
    import re
    m = re.search(r"(\d)", Path(str(r["fileName"])).stem)
    return f"prev Model {m.group(1) if m else 1}"


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})


def _save(fig, name):
    for ext, kw in ((".svg", {}), (".png", {"dpi": 150})):
        fig.savefig(HERE / (name + ext), facecolor=SURFACE, **kw)
    print("saved", HERE / (name + ".svg"), "and .png")
    plt.close(fig)


def _axes(figsize):
    fig, a = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    a.set_facecolor(SURFACE)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    return fig, a


def plot_rank():
    hist = pd.read_csv(HIST)
    _style()
    fig, a = _axes((10, 5.5))
    t = pd.Series(pd.to_datetime(hist["timestamp_utc"], format="%Y-%m-%dT%H-%M"))
    a.axhspan(0.5, 10.5, color=OURS, alpha=0.07, lw=0)
    a.axhspan(10.5, 15.5, color=OURS, alpha=0.04, lw=0)
    a.axhline(150, color=HIGHLIGHT, lw=1.2, ls="--")
    a.text(0.01, 150, "goal: top 150", transform=a.get_yaxis_transform(), va="bottom", fontsize=9, color=HIGHLIGHT)
    a.plot(t, hist["our_rank"], color=OURS, lw=2, marker="o", ms=8, mec=SURFACE, mew=2)
    for i, (x, r) in enumerate(zip(t, hist["our_rank"])):
        a.annotate(f"#{int(r)}", (x, r), textcoords="offset points", xytext=(0, 10 if i % 2 == 0 else -18), ha="center",
                   fontsize=9, color=INK2)
    a.set_yscale("log")
    a.invert_yaxis()
    a.set_ylim(max(hist["teams"].max(), 20) * 1.1, 0.8)
    ticks = [1, 5, 10, 15, 50, 100, 150, 250, 500, 1000]
    a.set_yticks([v for v in ticks if v <= hist["teams"].max() * 1.1])
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"#{int(v)}"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.text(0.99, 0.97, "top 10", transform=a.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    pad = pd.Timedelta(hours=12)
    a.set_xlim(t.min() - pad, t.max() + pad)
    a.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    a.tick_params(axis="x", labelsize=8)
    a.set_title("Playground S6E10 - our public-leaderboard rank over time", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, "rank_over_time")


def plot_submissions():
    lb, subs = latest_lb(), pd.read_csv(SUBS)
    subs = subs[subs["publicScore"].notna()].copy()
    subs["date"] = pd.to_datetime(subs["date"])
    subs = subs.sort_values("date").reset_index(drop=True)
    subs["label"] = subs.apply(label_for, axis=1)
    subs["rank_today"] = subs["publicScore"].apply(lambda s: rank_of(s, lb))
    _style()
    fig, a = _axes((12, 6))
    x = range(len(subs))
    best = subs["publicScore"].idxmax()
    colors = [HIGHLIGHT if i == best else (OURS if not l.startswith("prev") else OTHERS) for i, l in enumerate(subs["label"])]
    lo = min(subs["publicScore"].min(), lb["Score"].nlargest(15).min()) - 0.0008
    a.bar(x, subs["publicScore"] - lo, bottom=lo, color=colors, width=0.62, edgecolor=SURFACE, lw=2)
    top1, top10, top15 = lb["Score"].max(), lb["Score"].nlargest(10).min(), lb["Score"].nlargest(15).min()
    a.axhspan(top15, top1, color=OURS, alpha=0.10, lw=0)
    a.axhline(top1, color=INK2, lw=1)
    a.text(len(subs) - 0.5, top1, f" #1 {top1:.5f}\n top-10 cutoff {top10:.5f}\n top-15 cutoff {top15:.5f}",
           va="top", fontsize=8, color=INK2)
    for i, r in subs.iterrows():
        a.text(i, r["publicScore"] + 0.00006, f"{r['publicScore']:.5f}\n#{r['rank_today']}", ha="center",
               va="bottom", fontsize=8, color=INK)
    a.set_ylim(lo, top1 + 0.0009)
    a.set_xticks(list(x), subs["label"], rotation=30, ha="right", fontsize=8)
    a.set_xlim(-0.6, len(subs) + 0.9)
    a.set_ylabel("public ROC AUC")
    a.set_title(f"Every submission, ranked against today's leaderboard ({len(lb)} teams)", loc="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "grey = previous models · blue = final models · orange = our best", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "submissions_scores")


def plot():
    plot_rank()
    plot_submissions()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("snapshot", "all"):
        snapshot()
    if cmd in ("plot", "all"):
        plot()
