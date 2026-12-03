"""
The whole fly smell pathway, learning like a fly (Part 2).

  smell -> smell channels -> Kenyon cells (barcode) -> decision neurons (MBONs) -> good or bad?
            Layer 1: real FlyWire wiring                Layer 2: real FlyWire wiring
            (optional: trained slowly with ML)          (learns fast: dopamine rule or standard ML)

Task: 20 NEW odours are randomly labelled "good" or "bad" (10 each). The network gets 1-3
pairings per odour (a sniff + good/bad), like a fly tasting sugar or getting a shock.
Then it must judge NEW noisy sniffs of those odours. Chance = 50%.

Layer 2 learning rules compared:
  Dopamine rule   The fly's way. Decision neurons are split into an "approach" group and an
                  "avoid" group. A bad pairing weakens connections from the active Kenyon cells to
                  the approach group; a good pairing weakens their connections to the avoid group.
                  A sniff is judged good if, compared with before learning, approach now wins more.
                  --valence random: approach/avoid split is random (half and half) each trial.
                  --valence real: split by transmitter, following Aso et al. 2014 (eLife):
                  glutamate MBONs -> avoid, GABA/ACh MBONs -> approach. Needs the labels file
                  made by add_mbon_nt.py (run it once). Also runs a random split with the SAME
                  group sizes, so the two can be compared fairly.
  Standard ML     Logistic regression trained on the same few pairings, reading all Kenyon cells.

Layer 1 wiring compared: real fly, shuffled (same counts, rewired), even (no favourite channels).
Reference: standard ML on the raw smell signals (no fly at all).

Stages (switches):
  py fly_learning.py --trials 20                         Stage 1: Layer 2 learning only (B)
  py fly_learning.py --trials 20 --valence real          Stage 1 with real approach/avoid labels
  py fly_learning.py --trials 20 --train_layer1          Stage 2: also train Layer 1 with ML (A + B)
  py fly_learning.py --trials 20 --train_layer1 --shuffle_layer2
                                                         Stage 3: shuffled versions also get a
                                                         shuffled Layer 2

Needs (in D:\\Projects\\fly_project): fly_wiring.npz, door_data\\, faces.py, fly_faces.py,
fly_smells.py, train_fly_faces_v2.py, and torch for --train_layer1.
"""
import argparse
import csv
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from fly_faces import load_wiring, shuffle_keep_counts, even_wiring
from fly_smells import load_door


def load_layer2(path):
    z = np.load(path, allow_pickle=False)
    return sp.csr_matrix((z["W2_data"], z["W2_indices"], z["W2_indptr"]), shape=tuple(z["W2_shape"]))


def shuffle_weighted(W, rng):
    """Rewire Layer 2 keeping each cell's and each MBON's number of connections, and reuse the
    real synapse counts on the new connections in random order."""
    B = shuffle_keep_counts((W > 0).astype(float), rng).tocoo()
    vals = rng.permutation(W.tocoo().data)
    return sp.csr_matrix((vals, (B.row, B.col)), shape=W.shape)


def top_barcodes(activity, active_frac):
    n, m = activity.shape
    k = max(1, int(active_frac * m))
    idx = np.argpartition(-activity, k, axis=1)[:, :k]
    B = np.zeros((n, m))
    B[np.repeat(np.arange(n), k), idx.ravel()] = 1
    return B


def dopamine_judge(B_pair, y_pair, B_test, W2, approach, avoid, rate, rng, readout="relative"):
    """Fly rule on a copy of the real KC->MBON weights. Returns predicted good (1) / bad (0)."""
    W = W2.toarray().astype(float)
    W0 = W.copy()
    for b, good in zip(B_pair, y_pair):
        active = b > 0
        target = avoid if good else approach      # dopamine weakens the opposite group
        W[np.ix_(active, target)] *= (1 - rate)
    if readout == "raw":
        score = lambda Wm: (B_test @ Wm[:, approach]).sum(1) - (B_test @ Wm[:, avoid]).sum(1)
        delta = score(W) - score(W0)
    else:
        # relative: what fraction of each group's original drive is left after learning.
        # Fair when the groups differ in size (e.g. 37 approach vs 9 avoid neurons).
        def kept(group):
            before = (B_test @ W0[:, group]).sum(1)
            after = (B_test @ W[:, group]).sum(1)
            return np.divide(after, before, out=np.ones_like(after), where=before > 0)
        delta = kept(approach) - kept(avoid)
    pred = (delta > 0).astype(int)
    ties = delta == 0                              # sniff overlaps nothing learned: a guess
    pred[ties] = rng.integers(0, 2, ties.sum())
    return pred, ties.mean()


def ml_judge(X_pair, y_pair, X_test):
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X_pair, y_pair)
    return clf.predict(X_test)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--door_dir", default="door_data")
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--pairings", default="1,3", help="good/bad pairings per new odour")
    p.add_argument("--test_sniffs", type=int, default=10)
    p.add_argument("--active", type=float, default=0.05)
    p.add_argument("--rate", type=float, default=0.5, help="dopamine weakening per pairing (0-1)")
    p.add_argument("--n_new", type=int, default=20, help="new odours to learn good/bad")
    p.add_argument("--readout", default="relative", choices=["relative", "raw"],
                   help="dopamine decision: relative (share of each group's drive left) or raw (old)")
    p.add_argument("--valence", default="random", choices=["random", "real"],
                   help="approach/avoid split of MBONs: random, or real (by transmitter, Aso 2014)")
    p.add_argument("--train_layer1", action="store_true", help="Stage 2: train Layer 1 with ML first")
    p.add_argument("--shuffle_layer2", action="store_true",
                   help="Stage 3: shuffled/even versions also get a shuffled Layer 2")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lrs", default="0.003,0.01,0.03")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="fly_learning_results.csv")
    a = p.parse_args()

    W1, channels = load_wiring(a.wiring)
    W2 = load_layer2(a.wiring)
    channels = [str(c) for c in channels]
    G, _ = load_door(a.door_dir, 0.15, 0.9)
    shared = [g for g in G.columns if g in channels]
    G = G[shared]
    col_idx = [channels.index(g) for g in shared]
    n_ch, n_kc, n_mbon = len(channels), W1.shape[1], W2.shape[1]
    base = np.zeros((len(G), n_ch))
    base[:, col_idx] = G.values
    scale = base[:, col_idx].std()
    print(f"{len(G)} odours x {len(shared)} measured channels; Layer 1: {n_ch} channels -> "
          f"{n_kc:,} Kenyon cells; Layer 2: {n_kc:,} -> {n_mbon} MBONs ({W2.nnz:,} connections)",
          file=sys.stderr)

    def sniffs(rng, odours, reps):
        X = np.repeat(base[odours], reps, axis=0)
        X = X * (1 + a.noise * rng.standard_normal(X.shape)) + a.noise * scale * rng.standard_normal(X.shape)
        mask = np.zeros(n_ch, bool); mask[col_idx] = True
        X[:, ~mask] = 0
        return np.clip(X, 0, None), np.repeat(odours, reps)

    if a.train_layer1:
        import torch
        from train_fly_faces_v2 import CellLayer, train_fewshot
        lrs = [float(x) for x in a.lrs.split(",")]

    pairings = [int(x) for x in a.pairings.split(",")]
    if a.valence == "real":
        import os
        from add_mbon_nt import label_path
        lp = label_path(a.wiring)
        if not os.path.exists(lp):
            sys.exit(f"No transmitter labels for {a.wiring}. Run first:  py add_mbon_nt.py --wiring {a.wiring}")
        z = np.load(lp, allow_pickle=False)
        if not np.array_equal(z["mbon_ids"], np.load(a.wiring, allow_pickle=False)["mbon_ids"]):
            sys.exit(f"{lp} does not match {a.wiring}. Rerun add_mbon_nt.py.")
        nt = z["mbon_nt"].astype(str)
        real_app, real_avo = np.isin(nt, ["GABA", "ACH"]), nt == "GLUT"
        print(f"Real valence: {real_app.sum()} approach (GABA/ACh), {real_avo.sum()} avoid (glutamate), "
              f"{n_mbon - real_app.sum() - real_avo.sum()} left out", file=sys.stderr)
        n_app, n_avo = real_app.sum(), real_avo.sum()
    else:
        n_app = n_mbon // 2; n_avo = n_mbon - n_app
    rows, guesses = [], {}
    silent = np.asarray((W2 > 0).sum(axis=1)).ravel() == 0
    print(f"Kenyon cells with NO connection to any MBON in this wiring: {silent.mean():.0%}",
          file=sys.stderr)
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        order = rng.permutation(len(G))
        new = order[:a.n_new]
        rest = order[a.n_new:]
        n_val = max(2, len(rest) // 5)
        val, train = rest[:n_val], rest[n_val:]
        labels = np.zeros(len(G), int)
        labels[rng.permutation(new)[: a.n_new // 2]] = 1          # half the new odours are "good"
        perm = rng.permutation(n_mbon)                             # random split, same group sizes
        rand_app = np.zeros(n_mbon, bool); rand_app[perm[:n_app]] = True
        rand_avo = np.zeros(n_mbon, bool); rand_avo[perm[n_app:n_app + n_avo]] = True
        splits = {"dopamine": (rand_app, rand_avo)}
        if a.valence == "real":
            splits = {"dopamine (random split)": (rand_app, rand_avo),
                      "dopamine (real valence)": (real_app, real_avo)}

        layer1 = {"Real fly": W1, "Shuffled fly": shuffle_keep_counts(W1, rng),
                  "Even wiring": even_wiring(W1, rng)}
        layer2 = {"Real fly": W2}
        for name in ["Shuffled fly", "Even wiring"]:
            layer2[name] = shuffle_weighted(W2, rng) if a.shuffle_layer2 else W2

        # Layer 1 encoders: name -> function(sniffs) -> barcodes
        encoders = {}
        for name, W in layer1.items():
            Wd = W.toarray()
            encoders[name + ", untrained L1"] = (lambda Wd: lambda X: top_barcodes(X @ Wd, a.active))(Wd)
            if a.train_layer1:
                feats = lambda ods: {o: sniffs(rng, np.array([o]), 10)[0] for o in ods}
                tr_f, val_f = feats(train), feats(val)
                mask = torch.tensor(Wd, dtype=torch.float32)
                best = (-1, None)
                for lr in lrs:
                    layer, v = train_fewshot(CellLayer(n_ch, n_kc, mask, positive=True, seed=t),
                                             tr_f, val_f, lr, a.steps, a.active, seed=t)
                    if v > best[0]:
                        best = (v, layer)
                enc = (lambda layer: lambda X: top_barcodes(
                    layer(torch.tensor(X, dtype=torch.float32)).detach().numpy(), a.active))(best[1])
                encoders[name + ", trained L1"] = enc

        for k in pairings:
            Xp, op = sniffs(rng, new, k)
            Xt, ot = sniffs(rng, new, a.test_sniffs)
            yp, yt = labels[op], labels[ot]
            for enc_name, enc in encoders.items():
                wiring_name = enc_name.split(",")[0]
                Bp, Bt = enc(Xp), enc(Xt)
                for rule, (app, avo) in splits.items():
                    pred, tie = dopamine_judge(Bp, yp, Bt, layer2[wiring_name], app, avo, a.rate, rng, a.readout)
                    rows.append([f"{enc_name} + {rule}", k, t, round(np.mean(pred == yt) * 100, 3)])
                    guesses.setdefault(f"{enc_name} + {rule}", []).append(tie * 100)
                pred = ml_judge(Bp, yp, Bt)
                rows.append([f"{enc_name} + standard ML", k, t, round(np.mean(pred == yt) * 100, 3)])
            pred = ml_judge(Xp[:, col_idx], yp, Xt[:, col_idx])
            rows.append(["No fly: standard ML on raw smells", k, t, round(np.mean(pred == yt) * 100, 3)])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "pairings", "trial", "accuracy"])
        w.writerows(rows)

    versions = list(dict.fromkeys(r[0] for r in rows))
    acc = {(r[0], r[1], r[2]): r[3] for r in rows}
    print(f"\n% of new sniffs judged correctly as good or bad ({a.n_new} new odours, noise {a.noise}, "
          f"chance = 50%, mean over {a.trials} trials)")
    print("  " + "version".ljust(52) + "".join(f"{k} pairing(s)".rjust(14) for k in pairings))
    for v in versions:
        print("  " + v.ljust(52) + "".join(
            f"{np.mean([acc[(v, k, t)] for t in range(a.trials)]):.1f}".rjust(14) for k in pairings))

    print("\nDopamine rule: % of test sniffs where learning had nothing to act on (pure guesses)")
    for v, g in guesses.items():
        print(f"  {v.ljust(52)} {np.mean(g):.0f}%")

    rng = np.random.default_rng(0)
    def compare(x, y):
        print(f"\n  {x}\n    minus {y}")
        for k in pairings:
            d = np.array([acc[(x, k, t)] - acc[(y, k, t)] for t in range(a.trials)])
            boot = rng.choice(d, (10000, len(d))).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            flag = "  <- clear" if lo > 0 or hi < 0 else ""
            print(f"    {k} pairing(s): {d.mean():+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]{flag}")

    print("\nPaired comparisons, % points [95% CI]")
    L1 = ["untrained L1"] + (["trained L1"] if a.train_layer1 else [])
    dop = list(splits)
    best_dop = dop[-1]
    for l1 in L1:
        if a.valence == "real":
            for w in ["Real fly", "Shuffled fly", "Even wiring"]:
                compare(f"{w}, {l1} + dopamine (real valence)", f"{w}, {l1} + dopamine (random split)")
        for rule in [best_dop, "standard ML"]:
            for other in ["Shuffled fly", "Even wiring"]:
                compare(f"Real fly, {l1} + {rule}", f"{other}, {l1} + {rule}")
        compare(f"Real fly, {l1} + {best_dop}", f"Real fly, {l1} + standard ML")
        compare(f"Real fly, {l1} + {best_dop}", "No fly: standard ML on raw smells")
    if a.train_layer1:
        for rule in [best_dop, "standard ML"]:
            compare(f"Real fly, trained L1 + {rule}", f"Real fly, untrained L1 + {rule}")
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
