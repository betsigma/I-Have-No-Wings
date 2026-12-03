"""
Version 2: a FAIRER test of whether the real fly wiring helps machine learning.

Fixes compared with train_fly_faces.py:
  1. Same size: adds a regular sparse network with the SAME number of cells and connections
     as the fly, wired completely at random (the old regular network had ~14x more connections).
  2. Trained for the real goal: networks learn "same person -> similar barcode, different
     people -> different barcodes" (prototype / few-shot training), instead of naming people.
  3. Barcode step inside training: a smooth version of "keep the top 5% of cells" is used
     while training, so networks practise with the step they are judged on.
  4. Fair settings: each version picks its own learning rate and training length using
     validation people it never trains on.
  5. Biology: fly and scrambled-fly connections stay positive (excitatory), as in the real fly.

People in every trial: 20 NEW people (final test), 15 TRAINING people, 5 VALIDATION people.

Usage (Windows, from D:\\Projects\\fly_project; needs faces.py, fly_faces.py, fly_wiring.npz, torch):
    py train_fly_faces_v2.py --trials 20
    py train_fly_faces_v2.py --data digits --trials 2      # quick offline test
"""
import argparse
import copy
import csv
import sys
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from faces import load, cover_bottom, nearest_person
from fly_faces import load_wiring, busiest_first, shuffle_keep_counts

METHODS = ["Untrained fly", "Trained fly", "Trained scrambled fly",
           "Trained random, same size", "Trained regular, 14x bigger"]


class CellLayer(nn.Module):
    """features -> layer of cells. mask = fixed wiring (fly / scrambled) or None (fully connected)."""

    def __init__(self, n_in, n_cells, mask=None, positive=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.positive = positive
        if mask is not None:
            self.register_buffer("mask", mask)
            w = mask * (1 + 0.1 * torch.randn(n_in, n_cells, generator=g))
        else:
            self.mask = None
            w = torch.randn(n_in, n_cells, generator=g) / np.sqrt(n_in)
        self.w = nn.Parameter(w)
        self.b = nn.Parameter(torch.zeros(n_cells))

    def forward(self, x):
        w = self.w * self.mask if self.mask is not None else self.w
        return x @ w + self.b

    def clamp_(self):
        if self.positive:
            with torch.no_grad():
                self.w.clamp_(min=0)


def soft_barcode(y, active_frac):
    """Smooth stand-in for 'top 5% of cells on, rest off', so it can be trained."""
    k = max(1, int(active_frac * y.shape[1]))
    kth = torch.topk(y, k, dim=1).values[:, -1:].detach()
    scale = y.std(dim=1, keepdim=True).detach() * 0.1 + 1e-6
    return torch.sigmoid((y - kth) / scale)


def barcodes(activity, active_frac):
    n, m = activity.shape
    k = max(1, int(active_frac * m))
    idx = np.argpartition(-activity, k, axis=1)[:, :k]
    r = np.repeat(np.arange(n), k)
    return sp.csr_matrix((np.ones(len(r)), (r, idx.ravel())), shape=(n, m))


def one_shot_accuracy(layer, feats_by_person, shots, active_frac, rng, covers=(0.0,), images=None):
    """Recognition accuracy on a set of people: remember `shots` photos each, test on the rest."""
    out = {}
    people = list(feats_by_person)
    g, te, gl, tl = [], [], [], []
    for q in people:
        i = rng.permutation(len(feats_by_person[q]))
        g.append(feats_by_person[q][i[:shots]]); te.append(feats_by_person[q][i[shots:]])
        gl += [q] * shots; tl += [q] * (len(i) - shots)
    with torch.no_grad():
        Bg = barcodes(layer(torch.tensor(np.vstack(g), dtype=torch.float32)).numpy(), active_frac)
        Bt = barcodes(layer(torch.tensor(np.vstack(te), dtype=torch.float32)).numpy(), active_frac)
    return np.mean(nearest_person(Bg, Bt, np.array(gl)) == np.array(tl)) * 100


def train_fewshot(layer, train_feats, val_feats, lr, steps, active_frac, seed):
    """Prototype training: in each step, one photo per training person is the 'memory', the
    others must be closest to their own person's memory barcode."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(layer.parameters(), lr=lr, weight_decay=1e-4)
    people = list(train_feats)
    best_val, best_state, check_every = -1, copy.deepcopy(layer.state_dict()), 25
    for step in range(1, steps + 1):
        sup, qry, qlab = [], [], []
        for c, q in enumerate(people):
            i = rng.permutation(len(train_feats[q]))
            sup.append(train_feats[q][i[0]]); qry.append(train_feats[q][i[1:4]]); qlab += [c] * len(i[1:4])
        S = soft_barcode(layer(torch.tensor(np.array(sup), dtype=torch.float32)), active_frac)
        Q = soft_barcode(layer(torch.tensor(np.vstack(qry), dtype=torch.float32)), active_frac)
        k = max(1, int(active_frac * S.shape[1]))
        logits = -torch.cdist(Q, S) ** 2 / k * 10
        loss = nn.functional.cross_entropy(logits, torch.tensor(qlab))
        opt.zero_grad(); loss.backward(); opt.step(); layer.clamp_()
        if step % check_every == 0:   # early stopping on validation people
            v = one_shot_accuracy(layer, val_feats, 1, active_frac, np.random.default_rng(seed + step))
            if v > best_val:
                best_val, best_state = v, copy.deepcopy(layer.state_dict())
    layer.load_state_dict(best_state)
    return layer, best_val


def paired_ci(d, rng, n_boot=10000):
    d = np.asarray(d)
    boot = rng.choice(d, (n_boot, len(d))).mean(axis=1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="faces", choices=["faces", "digits"])
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--shots", default="1,3,5")
    p.add_argument("--cover", default="0,0.3")
    p.add_argument("--active", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=400, help="training steps (best one picked on validation)")
    p.add_argument("--lrs", default="0.003,0.01,0.03", help="learning rates tried for each version")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="train_v2_results.csv")
    a = p.parse_args()

    W_real, _ = load_wiring(a.wiring)
    n_ch, n_kc = W_real.shape
    images, labels = load(a.data)
    flat = images.reshape(len(images), -1)
    people = np.unique(labels)
    shots_list = [s for s in map(int, a.shots.split(",")) if s < np.bincount(labels).min()]
    covers = [float(c) for c in a.cover.split(",")]
    lrs = [float(x) for x in a.lrs.split(",")]
    n_new = len(people) // 2
    n_val = max(2, (len(people) - n_new) // 4)

    rows, chosen = [], []
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        perm = rng.permutation(people)
        new_p, val_p, tr_p = perm[:n_new], perm[n_new:n_new + n_val], perm[n_new + n_val:]
        pca = PCA(n_components=min(n_ch, np.isin(labels, tr_p).sum() - 1, flat.shape[1]),
                  random_state=t).fit(flat[np.isin(labels, tr_p)])
        n_comp = pca.n_components_
        F = pca.transform(flat[np.isin(labels, tr_p)])
        mu, sd = F.mean(0), F.std(0) + 1e-8
        feats = lambda imgs: (pca.transform(imgs.reshape(len(imgs), -1)) - mu) / sd
        by_person = lambda ps: {q: feats(images[labels == q]) for q in ps}
        tr_f, val_f = by_person(tr_p), by_person(val_p)

        fly = torch.tensor(busiest_first(W_real)[:n_comp].toarray(), dtype=torch.float32)
        scr = torch.tensor(busiest_first(shuffle_keep_counts(W_real, rng))[:n_comp].toarray(),
                           dtype=torch.float32)
        # same cells and same number of connections as the fly, placed completely at random
        n_conn = int(fly.sum())
        flat_idx = rng.choice(n_comp * n_kc, n_conn, replace=False)
        rnd = torch.zeros(n_comp * n_kc)
        rnd[torch.tensor(flat_idx)] = 1
        rnd = rnd.reshape(n_comp, n_kc)
        setups = {
            "Trained fly": lambda s: CellLayer(n_comp, n_kc, fly, positive=True, seed=s),
            "Trained scrambled fly": lambda s: CellLayer(n_comp, n_kc, scr, positive=True, seed=s),
            "Trained random, same size": lambda s: CellLayer(n_comp, n_kc, rnd, seed=s),
            "Trained regular, 14x bigger": lambda s: CellLayer(n_comp, n_kc, None, seed=s),
        }
        layers = {"Untrained fly": CellLayer(n_comp, n_kc, fly, seed=t)}
        with torch.no_grad():
            layers["Untrained fly"].w.copy_(fly)
        for name, make in setups.items():
            best = (-1, None, None)
            for lr in lrs:
                layer, v = train_fewshot(make(t), tr_f, val_f, lr, a.steps, a.active, seed=t)
                if v > best[0]:
                    best = (v, layer, lr)
            layers[name] = best[1]
            chosen.append((name, best[2]))

        for shots in shots_list:
            g, te = [], []
            for q in new_p:
                i = rng.permutation(np.flatnonzero(labels == q))
                g += list(i[:shots]); te += list(i[shots:])
            g, te = np.array(g), np.array(te)
            Xg = torch.tensor(feats(images[g]), dtype=torch.float32)
            for cover in covers:
                Xt = torch.tensor(feats(cover_bottom(images[te], cover)), dtype=torch.float32)
                for name, layer in layers.items():
                    with torch.no_grad():
                        Bg = barcodes(layer(Xg).numpy(), a.active)
                        Bt = barcodes(layer(Xt).numpy(), a.active)
                    acc = np.mean(nearest_person(Bg, Bt, labels[g]) == labels[te]) * 100
                    rows.append([a.data, name, shots, cover, t, round(acc, 3)])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "method", "shots", "cover", "trial", "accuracy"])
        w.writerows(rows)

    acc = {(r[1], r[2], r[3], r[4]): r[5] for r in rows}
    print(f"\nWiring: {n_ch} channels -> {n_kc:,} Kenyon cells, {W_real.nnz:,} connections. "
          f"'Random, same size' = same cells and connections, placed at random. "
          f"'Regular, 14x bigger' = every channel to every cell ({n_ch * n_kc:,} connections).")
    print(f"% of NEW people recognised ({a.data}: {n_new} new people, chance = {100 / n_new:.0f}%, "
          f"mean over {a.trials} trials)")
    for cover in covers:
        print(f"\n  face covered {int(cover * 100)}%")
        print("  " + "method".ljust(30) + "".join(f"{s} photo(s)".rjust(13) for s in shots_list))
        for m in METHODS:
            vals = [np.mean([acc[(m, s, cover, t)] for t in range(a.trials)]) for s in shots_list]
            print("  " + m.ljust(30) + "".join(f"{v:.1f}".rjust(13) for v in vals))

    print("\nLearning rate picked on validation people (how often):")
    for m in METHODS[1:]:
        picks = [lr for n, lr in chosen if n == m]
        print(f"  {m.ljust(30)} " + ", ".join(f"{lr}: {picks.count(lr)}" for lr in lrs))

    rng = np.random.default_rng(0)
    print("\nPaired comparisons: Trained fly minus each other version, % points [95% CI]")
    for other in [m for m in METHODS if m != "Trained fly"]:
        print(f"\n  vs {other}")
        for cover in covers:
            for s in shots_list:
                d = [acc[("Trained fly", s, cover, t)] - acc[(other, s, cover, t)] for t in range(a.trials)]
                m, lo, hi = paired_ci(d, rng)
                flag = "  <- clear" if lo > 0 or hi < 0 else ""
                print(f"    covered {int(cover * 100):>2}%, {s} photo(s): {m:+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]{flag}")
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
