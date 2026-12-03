"""
HOME-FIELD TEST: does the real fly wiring work better on SMELLS, the job it evolved for?

Real odour responses from DoOR (how each fly smell channel / glomerulus responds to each
odour) are sent into the matching channels of the real FlyWire wiring. No face squeezing, no
choosing which feature goes where: every channel gets its own real smell signal.

Task: each odour is "smelled" once (one noisy sniff) and remembered as a barcode (top 5% of
Kenyon cells). Then new noisy sniffs must be matched to the right odour. Noise levels play the
role that masks played for faces: they make the task harder.

Versions compared (same number of channels, cells and connections):
  Real fly                       real wiring, each odour signal goes to its real glomerulus
  Real fly, channels mixed up    real wiring, but odour signals sent to the wrong glomeruli
  Shuffled fly                   each cell keeps its number of inputs and each channel its
                                 number of outputs, but rewired at random
  Even wiring                    each cell keeps its number of inputs; all channels equally likely
  No fly layer                   compare the raw channel responses directly (reference)

Usage (Windows, from D:\\Projects\\fly_project; run get_door.py first):
    py fly_smells.py --trials 20
Needs: fly_wiring.npz, fly_faces.py (for shared helpers), door_data\\ folder.
"""
import argparse
import csv
import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from faces import nearest_person
from fly_faces import load_wiring, shuffle_keep_counts, even_wiring, fly_tags

METHODS = ["Real fly", "Real fly, channels mixed up", "Shuffled fly", "Even wiring", "No fly layer"]


def load_door(door_dir, min_glom_cov, min_odor_cov):
    """Odour x glomerulus response table from DoOR, keeping a well-measured block."""
    m = pd.read_csv(os.path.join(door_dir, "door_response_matrix.csv"), sep=";", index_col=0)
    mp = pd.read_csv(os.path.join(door_dir, "door_mappings.csv"), sep=";")

    def glom(col):
        for key in ["receptor", "OSN", "code.OSN", "Ors"]:
            r = mp[mp[key].astype(str) == col]
            if len(r):
                return r["glomerulus"].iloc[0]
        return None

    # keep receptors that map to exactly one known glomerulus
    keep = {c: g for c in m.columns if isinstance(g := glom(c), str)
            and g != "?" and "+" not in g and "/" not in g}
    G = m[list(keep)].T.groupby(pd.Series(keep)).mean().T.drop(index="SFR", errors="ignore")
    G = G[G.columns[G.notna().mean() >= min_glom_cov]]
    G = G[G.notna().mean(axis=1) >= min_odor_cov]
    filled = G.notna().mean().mean()
    G = G.fillna(G.median())                     # the few gaps: that channel's typical response
    return G, filled


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--door_dir", default="door_data")
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--min_glom_cov", type=float, default=0.15)
    p.add_argument("--min_odor_cov", type=float, default=0.9)
    p.add_argument("--noise", default="0.1,0.2,0.3", help="noise levels (sniff-to-sniff variability)")
    p.add_argument("--test_sniffs", type=int, default=10, help="new sniffs tested per odour")
    p.add_argument("--active", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="fly_smells_results.csv")
    a = p.parse_args()

    W_real, channels = load_wiring(a.wiring)
    channels = [str(c) for c in channels]
    G, filled = load_door(a.door_dir, a.min_glom_cov, a.min_odor_cov)
    shared = [g for g in G.columns if g in channels]
    missing = [g for g in G.columns if g not in channels]
    G = G[shared]
    n_odors, n_ch, n_kc = len(G), len(channels), W_real.shape[1]
    print(f"DoOR block: {n_odors} odours x {len(shared)} glomeruli ({filled:.0%} measured, gaps filled "
          f"with each glomerulus's median). FlyWire channels without DoOR data get no input: "
          f"{n_ch - len(shared)} of {n_ch}.", file=sys.stderr)
    if missing:
        print(f"  DoOR glomeruli not found in FlyWire channels (dropped): {missing}", file=sys.stderr)

    # odour responses placed into the FlyWire channel order (unmeasured channels stay 0)
    base = np.zeros((n_odors, n_ch))
    col_idx = [channels.index(g) for g in shared]
    base[:, col_idx] = G.values
    scale = base[:, col_idx].std()
    noise_levels = [float(x) for x in a.noise.split(",")]

    def sniffs(rng, reps, noise):
        """Noisy sniffs: each channel's response wobbles from sniff to sniff."""
        X = np.repeat(base, reps, axis=0)
        X = X * (1 + noise * rng.standard_normal(X.shape)) + noise * scale * rng.standard_normal(X.shape)
        X[:, [i for i in range(n_ch) if i not in col_idx]] = 0    # unmeasured channels stay silent
        return np.clip(X, 0, None), np.repeat(np.arange(n_odors), reps)

    rows = []
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        mixed = np.arange(n_ch)
        mixed[col_idx] = rng.permutation(col_idx)       # send each odour signal to a wrong glomerulus
        wirings = {
            "Real fly": W_real,
            "Real fly, channels mixed up": W_real[mixed],
            "Shuffled fly": shuffle_keep_counts(W_real, rng),
            "Even wiring": even_wiring(W_real, rng),
        }
        for noise in noise_levels:
            Xm, ym = sniffs(rng, 1, noise)                 # one remembered sniff per odour
            Xt, yt = sniffs(rng, a.test_sniffs, noise)     # new sniffs to recognise
            for name in METHODS:
                if name == "No fly layer":
                    pred = nearest_person(Xm[:, col_idx], Xt[:, col_idx], ym)
                else:
                    W = wirings[name]
                    pred = nearest_person(fly_tags(Xm, W, a.active), fly_tags(Xt, W, a.active), ym)
                rows.append([name, noise, t, round(np.mean(pred == yt) * 100, 3)])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "noise", "trial", "accuracy"])
        w.writerows(rows)

    acc = {(r[0], r[1], r[2]): r[3] for r in rows}
    print(f"\n% of new sniffs matched to the right odour ({n_odors} odours, chance = "
          f"{100 / n_odors:.1f}%, mean over {a.trials} trials)")
    print("  " + "method".ljust(30) + "".join(f"noise {n}".rjust(12) for n in noise_levels))
    for m in METHODS:
        print("  " + m.ljust(30) + "".join(
            f"{np.mean([acc[(m, n, t)] for t in range(a.trials)]):.1f}".rjust(12) for n in noise_levels))

    rng = np.random.default_rng(0)
    print("\nPaired comparisons: Real fly minus each other version, % points [95% CI]")
    for other in METHODS[1:]:
        print(f"\n  vs {other}")
        for n in noise_levels:
            d = np.array([acc[("Real fly", n, t)] - acc[(other, n, t)] for t in range(a.trials)])
            boot = rng.choice(d, (10000, len(d))).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            flag = "  <- clear" if lo > 0 or hi < 0 else ""
            print(f"    noise {n}: {d.mean():+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]  "
                  f"wins {(d > 0).sum()}/{len(d)}, losses {(d < 0).sum()}/{len(d)}{flag}")
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
