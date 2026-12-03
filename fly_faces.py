"""
"There's a Fly in My Neural Network": face recognition with the REAL fly smell-memory wiring.

Question: the fly's smell channels are used unevenly (some feed many more memory cells).
Does the real fly wiring recognise faces from 1-5 photos, even half-covered, and does
its unevenness help when the busiest channels carry the most important face features?

Pipeline:
  photo -> squeeze to one number per smell channel (PCA, learned from OTHER people)
        -> real FlyWire wiring (smell channels -> Kenyon cells)
        -> keep the top 5% most active Kenyon cells (the fly's inhibition does this)
        -> compare that tag with the tags of remembered photos -> closest person wins

Wiring versions compared (same number of channels, cells and connections):
  Real fly, busiest channel = top feature   real wiring; most-used channel gets feature 1
  Real fly, random channel order            real wiring; features assigned to channels at random
  Shuffled fly                              each cell keeps its number of inputs and each
                                            channel its number of outputs, but rewired at random
  Even (uniform) wiring                     each cell keeps its number of inputs, but every
                                            channel is equally likely (no favourites)
  Features only, no fly layer               reference: compare the squeezed features directly

Usage (Windows, from D:\\Projects\\fly_project, after build_fly_wiring.py):
    py fly_faces.py --trials 20
    py fly_faces.py --data digits --trials 5        # quick offline test
Needs faces.py and fly_wiring.npz in the same folder.
"""
import argparse
import csv
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from faces import load, cover_bottom, nearest_person

METHODS = ["Real fly, busiest = top feature", "Real fly, random channel order",
           "Shuffled fly", "Even wiring", "Features only, no fly layer"]


def load_wiring(path):
    z = np.load(path, allow_pickle=False)
    W1 = sp.csr_matrix((z["W1_data"], z["W1_indices"], z["W1_indptr"]), shape=tuple(z["W1_shape"]))
    return (W1 > 0).astype(float).tocsr(), list(z["channels"])


def busiest_first(W):
    return W[np.argsort(-np.asarray(W.sum(axis=1)).ravel(), kind="stable")]


def shuffle_keep_counts(W, rng, swaps_per_edge=10):
    """Degree-preserving rewiring by edge swaps (keeps every cell's and channel's count)."""
    W = W.tocoo()
    src, dst = W.row.copy(), W.col.copy()
    edges = set(zip(src.tolist(), dst.tolist()))
    for _ in range(swaps_per_edge * len(src)):
        i, j = rng.integers(len(src), size=2)
        a, b, c, d = src[i], dst[i], src[j], dst[j]
        if a == c or b == d or (a, d) in edges or (c, b) in edges:
            continue
        edges -= {(a, b), (c, d)}
        edges |= {(a, d), (c, b)}
        dst[i], dst[j] = d, b
    return sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=W.shape)


def even_wiring(W, rng):
    """Same number of inputs per cell as the real fly, but channels chosen uniformly."""
    n_ch, n_kc = W.shape
    k_in = np.diff(W.T.tocsr().indptr)
    rows = np.concatenate([rng.choice(n_ch, min(k, n_ch), replace=False) for k in k_in])
    cols = np.repeat(np.arange(n_kc), np.minimum(k_in, n_ch))
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=W.shape)


def fly_tags(F, W, active_frac):
    Y = np.asarray((W.T @ F.T).T)
    k = max(1, int(active_frac * W.shape[1]))
    idx = np.argpartition(-Y, k, axis=1)[:, :k]
    r = np.repeat(np.arange(len(F)), k)
    return sp.csr_matrix((np.ones(len(r)), (r, idx.ravel())), shape=Y.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="faces", choices=["faces", "digits"])
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--shots", default="1,2,3,5")
    p.add_argument("--cover", default="0,0.3,0.5")
    p.add_argument("--active", type=float, default=0.05, help="share of Kenyon cells kept on")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="fly_faces_results.csv")
    a = p.parse_args()

    W_real, channels = load_wiring(a.wiring)
    n_ch = W_real.shape[0]
    print(f"Real wiring: {n_ch} smell channels -> {W_real.shape[1]:,} Kenyon cells, "
          f"{W_real.nnz:,} connections", file=sys.stderr)

    images, labels = load(a.data)
    flat = images.reshape(len(images), -1)
    people = np.unique(labels)
    shots_list = [int(s) for s in a.shots.split(",")]
    covers = [float(c) for c in a.cover.split(",")]
    shots_list = [s for s in shots_list if s < np.bincount(labels).min()]
    W_busy = busiest_first(W_real)

    rows = []
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        # Half the people teach the "squeeze" (PCA); the other half are recognised.
        pca_people = rng.choice(people, len(people) // 2, replace=False)
        test_people = np.setdiff1d(people, pca_people)
        pca_mask = np.isin(labels, pca_people)
        n_comp = min(n_ch, pca_mask.sum() - 1, flat.shape[1])
        pca = PCA(n_components=n_comp, random_state=t).fit(flat[pca_mask])

        wirings = {
            "Real fly, busiest = top feature": W_busy[:n_comp],
            "Real fly, random channel order": W_real[rng.permutation(n_ch)][:n_comp],
            "Shuffled fly": busiest_first(shuffle_keep_counts(W_real, rng))[:n_comp],
            "Even wiring": even_wiring(W_real, rng)[:n_comp],
        }
        for shots in shots_list:
            g, te = [], []
            for person in test_people:
                idx = rng.permutation(np.flatnonzero(labels == person))
                g += list(idx[:shots]); te += list(idx[shots:])
            g, te = np.array(g), np.array(te)
            Fg = pca.transform(flat[g])
            for cover in covers:
                Ft = pca.transform(cover_bottom(images[te], cover).reshape(len(te), -1))
                for name in METHODS:
                    if name == "Features only, no fly layer":
                        pred = nearest_person(Fg, Ft, labels[g])
                    else:
                        W = wirings[name]
                        pred = nearest_person(fly_tags(Fg, W, a.active), fly_tags(Ft, W, a.active), labels[g])
                    rows.append([a.data, name, shots, cover, t, round(np.mean(pred == labels[te]) * 100, 3)])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "method", "shots", "cover", "trial", "accuracy"])
        w.writerows(rows)

    n_test = len(people) - len(people) // 2
    print(f"\n% recognised correctly ({a.data}: {n_test} people per test, chance = {100 / n_test:.0f}%, "
          f"mean ± sd over {a.trials} trials)")
    for cover in covers:
        print(f"\n  face covered: {int(cover * 100)}%")
        print("  " + "method".ljust(34) + "".join(f"{s} photo(s)".rjust(14) for s in shots_list))
        for m in METHODS:
            vals = [[r[5] for r in rows if r[1] == m and r[2] == s and r[3] == cover] for s in shots_list]
            print("  " + m.ljust(34) + "".join(f"{np.mean(v):.1f} ± {np.std(v):.1f}".rjust(14) for v in vals))
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
