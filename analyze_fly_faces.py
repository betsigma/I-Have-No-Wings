"""
Analyse fly_faces_results.csv: paired comparisons + chart.

Every method was tested on the SAME people and photos within each trial, so the fair
comparison is the difference WITHIN each trial ("paired"). For each comparison we report
the mean difference, a 95% confidence interval (bootstrap over trials), and how many
trials favoured each side.

Usage (Windows):
    py analyze_fly_faces.py fly_faces_results.csv --out fig_fly_faces.png
Needs: py -m pip install matplotlib
"""
import argparse
import csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {
    "Real fly, busiest = top feature": ("#2a78d6", "o", "-", "Real fly, favoured channels = key features"),
    "Real fly, random channel order":  ("#1baf7a", "^", "--", "Real fly, features assigned at random"),
    "Shuffled fly":                    ("#eb6834", "s", "-", "Shuffled fly wiring"),
    "Even wiring":                     ("#eda100", "D", "--", "Even wiring (no favourites)"),
    "Features only, no fly layer":     ("#52514e", "v", ":", "No fly layer (reference)"),
}
COMPARISONS = [
    ("Real fly, busiest = top feature", "Shuffled fly", "Does the EXACT wiring matter?"),
    ("Real fly, busiest = top feature", "Even wiring", "Does favouritism help?"),
    ("Real fly, busiest = top feature", "Real fly, random channel order",
     "Does it matter WHICH features get the favoured channels?"),
]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def paired(acc, a, b, shots, cover, rng, n_boot=10000):
    ta = {t: v for (m, s, c, t), v in acc.items() if m == a and s == shots and c == cover}
    tb = {t: v for (m, s, c, t), v in acc.items() if m == b and s == shots and c == cover}
    d = np.array([ta[t] - tb[t] for t in sorted(ta) if t in tb])
    boot = rng.choice(d, (n_boot, len(d))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, int((d > 0).sum()), int((d < 0).sum()), len(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="fig_fly_faces.png", help="detailed two-panel chart")
    p.add_argument("--article_out", default="fig_fly_faces_article.png",
                   help="simple chart for general readers")
    a = p.parse_args()

    acc = {}
    with open(a.csv) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        acc[(r["method"], int(r["shots"]), float(r["cover"]), int(r["trial"]))] = float(r["accuracy"])
    shots = sorted({k[1] for k in acc})
    covers = sorted({k[2] for k in acc})
    n_trials = len({k[3] for k in acc})
    rng = np.random.default_rng(0)

    print(f"Paired comparisons ({n_trials} trials). Difference = first minus second, in % points.")
    print("A 95% CI that does not include 0 means the difference is unlikely to be luck.\n")
    for a_m, b_m, question in COMPARISONS:
        print(f"{question}\n  {a_m}  vs  {b_m}")
        for cover in covers:
            for s in shots:
                m, lo, hi, wins, losses, n = paired(acc, a_m, b_m, s, cover, rng)
                flag = "  <- clear" if lo > 0 or hi < 0 else ""
                print(f"    covered {int(cover * 100):>2}%, {s} photo(s): {m:+5.1f}  "
                      f"[95% CI {lo:+5.1f} to {hi:+5.1f}]  wins {wins}/{n}, losses {losses}/{n}{flag}")
        print()

    # ---- chart: A = accuracy by photos remembered (full face); B = paired differences
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200, layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.02})
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    for name, (col, mk, ls, label) in STYLE.items():
        means = [np.mean([v for (m, s, c, t), v in acc.items() if m == name and s == sh and c == 0])
                 for sh in shots]
        ax.plot(shots, means, color=col, marker=mk, ls=ls, lw=2, ms=7, mec=SURFACE, mew=1.5,
                label=label, zorder=3)
    ax.axhline(100 / 20, color=INK_2, lw=1, ls=(0, (2, 2)))
    ax.text(shots[0], 100 / 20 + 2, "random guessing (5%)", ha="left", color=INK_2, fontsize=8)
    ax.set_xticks(shots)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Photos remembered per person", color=INK_2)
    ax.set_ylabel("Faces recognised correctly (%)", color=INK_2)
    ax.set_title("A. Recognising full faces", loc="left", color=INK, fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16),
              ncol=2, labelcolor=INK)

    ax = axes[1]
    ticks, ticklabels, y = [], [], 0
    colors = ["#eb6834", "#eda100", "#1baf7a"]
    for (a_m, b_m, q), col in zip(COMPARISONS, colors):
        for i, s in enumerate(shots):
            m, lo, hi, *_ = paired(acc, a_m, b_m, s, 0.0, rng)
            ax.errorbar(m, -y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=6,
                        mec=SURFACE, mew=1.2, elinewidth=1.6, capsize=3, zorder=3)
            name = {"Shuffled fly": "vs shuffled", "Even wiring": "vs even wiring",
                    "Real fly, random channel order": "vs random features"}[b_m]
            ticks.append(-y)
            ticklabels.append(f"{name}, {s} photo" + ("s" if s > 1 else "") if i == 0
                              else f"{s} photo" + ("s" if s > 1 else ""))
            y += 1
        y += 0.8
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(ticks, ticklabels, fontsize=8.5)
    ax.set_xlabel("Difference in % recognised (right of 0 = real fly better)", color=INK_2)
    ax.set_title("B. How much better is the real fly? (full faces)", loc="left", color=INK,
                 fontsize=10.5, fontweight="bold")

    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x" if ax is axes[1] else "y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK_2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

    fig.suptitle("A fly's smell wiring recognises faces; its favourite channels help a little",
                 x=0.01, ha="left", color=INK, fontsize=12.5, fontweight="bold")
    fig.text(0.01, -0.06, f"Olivetti faces, 20 test people per trial, {n_trials} trials; bars in B = 95% "
             "confidence intervals. Real fly = FlyWire FAFB v783 wiring (Dorkenwald et al. 2024; "
             "Schlegel et al. 2024),\nwith the most-used smell channels given the most important "
             "face features.", ha="left", va="top", color=INK_2, fontsize=8.5)
    fig.savefig(a.out, facecolor=SURFACE, bbox_inches="tight")
    print(f"Saved chart to {a.out}")
    article_chart(acc, shots, n_trials, a.article_out, rng)


def article_chart(acc, shots, n_trials, out, rng):
    """One simple grouped bar chart: full faces, 1 photo vs. 5 photos per person."""
    versions = [("Real fly, busiest = top feature", "Real fly\nwiring"),
                ("Shuffled fly", "Shuffled\nfly wiring"),
                ("Even wiring", "Even wiring\n(no favourites)"),
                ("Features only, no fly layer", "No fly layer\n(reference)")]
    groups = [s for s in (shots[0], shots[-1])]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    width = 0.38
    shades = {groups[0]: 0.55, groups[-1]: 1.0}
    for gi, s in enumerate(groups):
        for vi, (m, _) in enumerate(versions):
            vals = np.array([v for (mm, ss, c, t), v in acc.items() if mm == m and ss == s and c == 0])
            boot = rng.choice(vals, (5000, len(vals))).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            x = vi + (gi - 0.5) * (width + 0.03)
            col = STYLE[m][0]
            ax.bar(x, vals.mean(), width, color=col, alpha=shades[s], zorder=2)
            ax.errorbar(x, vals.mean(), yerr=[[vals.mean() - lo], [hi - vals.mean()]],
                        color=INK, lw=1, capsize=2.5, zorder=3)
            ax.text(x, hi + 1.5, f"{vals.mean():.0f}%", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.axhline(5, color=INK_2, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.text(-0.45, 6.5, "random guessing (5%)", ha="left", fontsize=8, color=INK_2, zorder=4,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    ax.set_xticks(range(len(versions)), [v for _, v in versions], fontsize=9, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Faces recognised correctly (%)", color=INK_2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=INK_2, alpha=0.55, label=f"{groups[0]} photo per person"),
                       Patch(color=INK_2, alpha=1.0, label=f"{groups[-1]} photos per person")],
              frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 1.0),
              ncol=2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=INK_2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_title("Real fruit-fly brain wiring can recognise faces from a single photo",
                 loc="left", color=INK, fontsize=12, fontweight="bold", pad=26)
    fig.text(0.01, -0.02, f"20 people, full faces, average of {n_trials} trials; thin lines = 95% "
             "confidence intervals.\nFly wiring from the FlyWire brain map (Dorkenwald et al. 2024); in "
             "'Real fly wiring', the most-used smell channels get the most important face features.",
             ha="left", va="top", color=INK_2, fontsize=8)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(f"Saved article chart to {out}")


if __name__ == "__main__":
    main()
