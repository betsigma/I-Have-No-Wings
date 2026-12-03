"""
FlyHash vs. LSH: a small replication of Dasgupta, Stevens & Navlakha (2017),
"A neural algorithm for a fundamental computing problem", Science 358:793-796.

Question: does the fly-inspired hash find true nearest neighbours better than
classic random-projection LSH, at the same hash length k?

Usage examples:
    python flyhash.py                       # quick test on sklearn's built-in digits
    python flyhash.py --data mnist.npy      # any (n_samples, n_features) .npy file
    python flyhash.py --ablation            # also run the "which fly trick helps?" variants

Defaults follow the paper (checked against the Science paper, its supplementary
materials and the bioRxiv preprint 10.1101/180471): 10,000 items, 1,000 queries,
top 2% neighbours, each Kenyon cell samples 10% of inputs, inputs mean-centred,
m = 20k (Fig. 2) or 10d (Fig. 3, --m_mode 10d), 50 trials for final results.
The paper gives no exact mAP formula; the one below is our own choice.
"""
import argparse
import csv
import sys
import time
import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------- data
def load_data(path, n_max, rng):
    if path is None:
        from sklearn.datasets import load_digits  # bundled with sklearn, no download
        X = load_digits().data
    else:
        X = np.load(path)
    X = X.astype(np.float64)
    if len(X) > n_max:  # the paper used 10,000-item subsets (CHECK)
        X = X[rng.choice(len(X), n_max, replace=False)]
    return X


def center(X):
    """Fly step 1: give every input the same mean (subtract each row's mean)."""
    return X - X.mean(axis=1, keepdims=True)


# ---------------------------------------------------------------- hashes
def make_lsh_matrix(d, k, rng):
    """Classic LSH: k dense Gaussian random projections."""
    return rng.standard_normal((d, k))


def lsh_apply(X, G, binary=False):
    """binary=True -> keep only the sign of each projection (supplementary Fig. S3)."""
    Y = X @ G
    return (Y > 0).astype(np.float64) if binary else Y


def make_fly_matrix(d, m, sample_frac, rng, projection="sparse_binary"):
    """
    Fly step 2: connect d inputs to m >> d "Kenyon cells".
      sparse_binary  -> each cell sums 10% of the inputs, picked at random (the fly)
      dense_gaussian -> ablation: a dense random matrix instead
    """
    if projection == "sparse_binary":
        s = max(1, int(round(sample_frac * d)))  # inputs per Kenyon cell
        rows = np.argpartition(rng.random((m, d)), s, axis=1)[:, :s].ravel()
        cols = np.repeat(np.arange(m), s)
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(d, m))
    return rng.standard_normal((d, m))


def fly_apply(X, M, k, rng=None, wta=True, binary=False):
    """
    Fly step 3: winner-take-all. Keep the k most active cells, set all others to 0.
    The tag keeps those cells' VALUES (paper's main figures);
    binary=True keeps only which cells won (supplementary Fig. S3).
    wta=False -> ablation: keep the same k random cells for every item.
    """
    n, m = X.shape[0], M.shape[1]
    Y = np.asarray((M.T @ X.T).T) if sp.issparse(M) else X @ M
    if wta:
        idx = np.argpartition(-Y, k, axis=1)[:, :k]  # top-k cells, chosen per item
    else:
        idx = np.tile(rng.choice(m, k, replace=False), (n, 1))  # same k cells for all
    r = np.repeat(np.arange(n), k)
    vals = np.ones(n * k) if binary else Y[r, idx.ravel()]
    return sp.csr_matrix((vals, (r, idx.ravel())), shape=(n, m))


def lsh(X, k, rng, binary=False):
    return lsh_apply(X, make_lsh_matrix(X.shape[1], k, rng), binary)


def fly_hash(X, k, m, sample_frac, rng, projection="sparse_binary", wta=True, binary=False):
    M = make_fly_matrix(X.shape[1], m, sample_frac, rng, projection)
    return fly_apply(X, M, k, rng, wta=wta, binary=binary)


# ---------------------------------------------------------------- evaluation
def mean_average_precision(X, H, n_queries, top_frac, rng):
    """
    For each query: true neighbours = closest top_frac of items in the ORIGINAL space.
    Rank items by Euclidean distance in HASH space (paper); compute average precision.
    Ties are broken randomly (binary hashes create many ties).
    """
    n = len(X)
    q = rng.choice(n, min(n_queries, n), replace=False)
    n_true = max(1, int(round(top_frac * (n - 1))))
    sq = (X ** 2).sum(1)
    if sp.issparse(H):
        hsq = np.asarray(H.multiply(H).sum(1)).ravel()
    else:
        hsq = (H ** 2).sum(1)
    aps = []
    for start in range(0, len(q), 250):  # queries in batches, for speed
        b = q[start:start + 250]
        rows = np.arange(len(b))

        d_true = sq[None, :] - 2 * (X[b] @ X.T) + sq[b, None]
        d_true[rows, b] = np.inf
        true_nn = np.argpartition(d_true, n_true, axis=1)[:, :n_true]
        relevant = np.zeros((len(b), n), bool)
        relevant[rows[:, None], true_nn] = True

        dot = (H[b] @ H.T).toarray() if sp.issparse(H) else H[b] @ H.T
        score = hsq[None, :] - 2 * dot + hsq[b, None]  # squared Euclidean distance in hash space
        score = score + rng.random(score.shape) * 1e-9  # random tie-break
        score[rows, b] = np.inf
        # Paper: compare the top 2% TRUE neighbours with the top 2% PREDICTED
        # neighbours in hash space. The paper gives no exact AP formula, so this
        # standard version is our choice: say so in your Methods.
        top = np.argpartition(score, n_true, axis=1)[:, :n_true]
        top = np.take_along_axis(top, np.argsort(np.take_along_axis(score, top, 1), 1), 1)
        hits = relevant[rows[:, None], top]
        prec = np.cumsum(hits, 1) / np.arange(1, n_true + 1)
        aps.extend((prec * hits).sum(1) / n_true)
    return float(np.mean(aps))


# ---------------------------------------------------------------- speed & memory
def code_bytes(H, binary):
    """Memory needed to store every item's code, at 32-bit precision.
    Sparse fly codes store each winning cell's id (+ its value, unless binary)."""
    if sp.issparse(H):
        per_winner = 4 if binary else 8
        return H.nnz * per_winner + (H.shape[0] + 1) * 4  # + row pointers
    if binary:
        return int(np.ceil(H.shape[1] / 8)) * H.shape[0]  # 1 bit per sign
    return H.size * 4


def search(Q, H, n_top):
    """Find each query's n_top nearest items in hash space (no ground truth needed)."""
    hsq = np.asarray(H.multiply(H).sum(1)).ravel() if sp.issparse(H) else (H ** 2).sum(1)
    for start in range(0, Q.shape[0], 250):
        b = Q[start:start + 250]
        dot = (b @ H.T).toarray() if sp.issparse(H) else b @ H.T
        score = hsq[None, :] - 2 * dot
        np.argpartition(score, n_top, axis=1)[:, :n_top]


def time_methods(X, ks, m_mode, sample_frac, n_queries, top_frac, binary, repeats, rng):
    """
    For each method and hash length k, measure on THIS computer:
      hash_ms   time to compute codes for all items (random wiring is made beforehand)
      query_ms  time to find the top 2% neighbours for n_queries queries
      memory_kb memory to store all codes
    Each time is the median of `repeats` runs. Times depend on your CPU and on how
    well numpy/scipy optimise each operation, so report them as "on our laptop".
    Fairness rule: each method uses its fastest available numpy/scipy version. For the
    fly's wiring that is a dense matrix multiply, which numpy runs faster than scipy's
    sparse multiply on a typical CPU, even though most of the wiring is zeros.
    """
    n, d = X.shape
    n_top = max(1, int(round(top_frac * (n - 1))))
    q = rng.choice(n, min(n_queries, n), replace=False)
    X32 = X.astype(np.float32)
    rows = []
    for k in ks:
        m = 20 * k if m_mode == "20k" else 10 * d
        G = make_lsh_matrix(d, k, rng).astype(np.float32)
        M = make_fly_matrix(d, m, sample_frac, rng).astype(np.float32).toarray()
        for name, make in [("LSH", lambda: lsh_apply(X32, G, binary).astype(np.float32)),
                           ("FlyHash", lambda: fly_apply(X32, M, k, binary=binary).astype(np.float32))]:
            hash_t, query_t = [], []
            for _ in range(repeats):
                t0 = time.perf_counter(); H = make(); hash_t.append(time.perf_counter() - t0)
                Q = H[q]
                t0 = time.perf_counter(); search(Q, H, n_top); query_t.append(time.perf_counter() - t0)
            rows.append([name, k, m if name == "FlyHash" else k,
                         1000 * np.median(hash_t), 1000 * np.median(query_t), code_bytes(H, binary) / 1024])
    return rows


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help=".npy file, shape (n, d); default = sklearn digits")
    p.add_argument("--n_max", type=int, default=10000, help="paper: 10,000-item subsets")
    p.add_argument("--ks", default="2,4,8,16,32", help="hash lengths to test")
    p.add_argument("--m_mode", choices=["20k", "10d"], default="20k",
                   help="Kenyon cells: 20k = paper's Fig. 2 (equal operations with LSH); "
                        "10d = paper's Fig. 3 (bigger expansion, closer to the real fly)")
    p.add_argument("--sample_frac", type=float, default=0.1, help="share of inputs each cell samples (paper: 10%%)")
    p.add_argument("--queries", type=int, default=1000, help="paper: 1,000 random queries")
    p.add_argument("--top_frac", type=float, default=0.02, help="true neighbours = closest 2%% (paper)")
    p.add_argument("--seeds", type=int, default=5, help="paper: 50 trials (use 50 for final results)")
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--binary", action="store_true",
                   help="binary tags for both methods (paper's supplementary Fig. S3)")
    p.add_argument("--csv", default="results.csv",
                   help="where to save every trial's score (plot it with plot_results.py)")
    p.add_argument("--timing", default=None, metavar="CSV",
                   help="ALSO measure speed and memory on this computer and save them here, "
                        "e.g. --timing timing_mnist.csv")
    p.add_argument("--repeats", type=int, default=5, help="timing runs per setting (median is kept)")
    a = p.parse_args()

    ks = [int(k) for k in a.ks.split(",")]
    methods = ["LSH", "FlyHash"]
    if a.ablation:
        methods += ["Fly: dense projection", "Fly: no WTA (random k)"]

    results = {m: {k: [] for k in ks} for m in methods}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        X = center(load_data(a.data, a.n_max, rng))
        for k in ks:
            m = 20 * k if a.m_mode == "20k" else 10 * X.shape[1]
            for name in methods:
                if name == "LSH":
                    H = lsh(X, k, rng, binary=a.binary)
                elif name == "FlyHash":
                    H = fly_hash(X, k, m, a.sample_frac, rng, binary=a.binary)
                elif name == "Fly: dense projection":
                    H = fly_hash(X, k, m, a.sample_frac, rng, projection="dense_gaussian", binary=a.binary)
                else:
                    H = fly_hash(X, k, m, a.sample_frac, rng, wta=False, binary=a.binary)
                results[name][k].append(
                    mean_average_precision(X, H, a.queries, a.top_frac, rng))
        print(f"trial {seed + 1}/{a.seeds} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "m_mode", "binary", "method", "k", "trial", "mAP"])
        for name in methods:
            for k in ks:
                for t, v in enumerate(results[name][k]):
                    w.writerow([a.data or "sklearn digits", a.m_mode, a.binary, name, k, t, f"{v:.6f}"])
    print(f"Saved all trial scores to {a.csv}", file=sys.stderr)

    print(f"\nmAP (mean ± sd over {a.seeds} seeds), data = {a.data or 'sklearn digits'}")
    print("k".ljust(26) + "".join(str(k).rjust(15) for k in ks))
    for name in methods:
        row = "".join(f"{np.mean(v):.3f} ± {np.std(v):.3f}".rjust(15) for v in results[name].values())
        print(name.ljust(26) + row)

    if a.timing:
        print("\nMeasuring speed and memory (close other apps for steadier times)...", file=sys.stderr)
        rng = np.random.default_rng(12345)
        X = center(load_data(a.data, a.n_max, rng))
        rows = time_methods(X, ks, a.m_mode, a.sample_frac, a.queries, a.top_frac,
                            a.binary, a.repeats, rng)
        with open(a.timing, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["data", "m_mode", "binary", "method", "k", "code_width",
                        "hash_ms", "query_ms", "memory_kb"])
            for r in rows:
                w.writerow([a.data or "sklearn digits", a.m_mode, a.binary] + r[:3] +
                           [f"{x:.3f}" for x in r[3:]])
        print(f"\nSpeed & memory on this computer (median of {a.repeats} runs, "
              f"{a.queries} queries over {len(X)} items)")
        print("method".ljust(10) + "k".rjust(5) + "code width".rjust(12) + "hash ms".rjust(10)
              + "query ms".rjust(11) + "memory KB".rjust(12))
        for name, k, width, h, qt, mem in rows:
            print(name.ljust(10) + str(k).rjust(5) + str(width).rjust(12) + f"{h:10.1f}"
                  + f"{qt:11.1f}" + f"{mem:12.1f}")
        print(f"Saved speed & memory to {a.timing}", file=sys.stderr)


if __name__ == "__main__":
    main()
