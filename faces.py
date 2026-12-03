"""
Can a fruit fly's smell-memory trick recognise faces from ONE photo,
even with the lower half of the face covered (like a mask)?

Methods compared (same photos, same tag size k):
  FlyHash   fly-inspired tags (Dasgupta et al. 2017): sparse random wiring
            into many cells, keep only the k most active cells
  LSH       standard random-projection hashing with k numbers
  Pixels    no hashing at all, compare raw photos (a "best case" reference)

Experiment: for each person, keep `shots` photos as "memories" (the gallery).
Every other photo is a test: whose memory is it closest to? Score = % correct.
Test photos can be covered (bottom part blanked) or noisy.

Usage (Windows):
    py faces.py                                  # Olivetti faces: 40 people x 10 photos
    py faces.py --shots 1,2,3,5 --cover 0,0.3,0.5 --trials 20
    py faces.py --data digits                    # quick offline test on digits

Needs: py -m pip install numpy scipy scikit-learn
The Olivetti faces are downloaded once (about 4 MB) by scikit-learn.
Results are saved to faces_results.csv; plot with plot_faces.py.
"""
import argparse
import csv
import sys
import numpy as np
from flyhash import make_lsh_matrix, lsh_apply, make_fly_matrix, fly_apply


def load(name):
    if name == "digits":  # offline stand-in: 10 "people" = the digits 0-9, 8x8 pixels
        from sklearn.datasets import load_digits
        d = load_digits()
        return d.images.astype(np.float64), d.target
    from sklearn.datasets import fetch_olivetti_faces
    d = fetch_olivetti_faces()  # 400 photos, 40 people, 64x64 grey, values 0-1
    return d.images.astype(np.float64), d.target


def cover_bottom(images, frac):
    """Blank out the bottom `frac` of each photo, like a mask over mouth and nose."""
    out = images.copy()
    if frac > 0:
        h = images.shape[1]
        out[:, h - int(round(frac * h)):, :] = images.mean()
    return out


def split(labels, shots, rng):
    """Pick `shots` gallery photos per person; the rest are tests."""
    gallery, test = [], []
    for person in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == person))
        gallery += list(idx[:shots])
        test += list(idx[shots:])
    return np.array(gallery), np.array(test)


def nearest_person(G, T, g_labels):
    """For each test code, the label of the closest gallery code (Euclidean)."""
    import scipy.sparse as sp
    if sp.issparse(G):
        gsq = np.asarray(G.multiply(G).sum(1)).ravel()
        tsq = np.asarray(T.multiply(T).sum(1)).ravel()
        dot = (T @ G.T).toarray()
    else:
        gsq, tsq, dot = (G ** 2).sum(1), (T ** 2).sum(1), T @ G.T
    dist = tsq[:, None] - 2 * dot + gsq[None, :]
    return g_labels[np.argmin(dist, axis=1)]


def center(X):
    return X - X.mean(axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="faces", choices=["faces", "digits"])
    p.add_argument("--shots", default="1,2,3,5", help="photos remembered per person")
    p.add_argument("--cover", default="0,0.3,0.5", help="share of the face covered from the bottom")
    p.add_argument("--noise", type=float, default=0.0, help="extra random noise on test photos (0-1 scale)")
    p.add_argument("--k", type=int, default=32, help="tag size: active cells (fly) or numbers (LSH)")
    p.add_argument("--m", type=int, default=2000, help="fly cells (the real fly has about 2,000)")
    p.add_argument("--sample_frac", type=float, default=0.1, help="share of pixels each fly cell sees")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="faces_results.csv")
    a = p.parse_args()

    images, labels = load(a.data)
    n, h, w = images.shape
    shots_list = [int(s) for s in a.shots.split(",")]
    covers = [float(c) for c in a.cover.split(",")]
    max_shots = np.bincount(labels).min() - 1
    shots_list = [s for s in shots_list if s <= max_shots]

    rows = []
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        G_lsh = make_lsh_matrix(h * w, a.k, rng)
        M_fly = make_fly_matrix(h * w, a.m, a.sample_frac, rng)
        for shots in shots_list:
            g_idx, t_idx = split(labels, shots, rng)
            Xg = center(images[g_idx].reshape(len(g_idx), -1))
            for cover in covers:
                tests = cover_bottom(images[t_idx], cover)
                if a.noise > 0:
                    tests = tests + rng.normal(0, a.noise, tests.shape)
                Xt = center(tests.reshape(len(t_idx), -1))
                truth = labels[t_idx]
                codes = {
                    "FlyHash": (fly_apply(Xg, M_fly, a.k), fly_apply(Xt, M_fly, a.k)),
                    "LSH": (lsh_apply(Xg, G_lsh), lsh_apply(Xt, G_lsh)),
                    "Pixels": (Xg, Xt),
                }
                for name, (G, T) in codes.items():
                    acc = np.mean(nearest_person(G, T, labels[g_idx]) == truth) * 100
                    rows.append([a.data, name, shots, cover, a.noise, a.k, t, round(acc, 3)])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["data", "method", "shots", "cover", "noise", "k", "trial", "accuracy"])
        wr.writerows(rows)

    people = len(np.unique(labels))
    print(f"\n% of test photos matched to the right person "
          f"({a.data}: {people} people, tag size k={a.k}, mean ± sd over {a.trials} trials;"
          f" random guessing = {100 / people:.1f}%)")
    for cover in covers:
        print(f"\n  face covered: {int(cover * 100)}%")
        print("  " + "photos remembered".ljust(20) + "".join(m.rjust(16) for m in ["FlyHash", "LSH", "Pixels"]))
        for shots in shots_list:
            cells = []
            for name in ["FlyHash", "LSH", "Pixels"]:
                v = [r[7] for r in rows if r[1] == name and r[2] == shots and r[3] == cover]
                cells.append(f"{np.mean(v):.1f} ± {np.std(v):.1f}".rjust(16))
            print("  " + str(shots).ljust(20) + "".join(cells))
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
