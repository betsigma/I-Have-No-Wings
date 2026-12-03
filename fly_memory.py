"""
How is a memory stored, copied, damaged and relearned? Tested on the fly smell-memory model.

Setup (as in fly_learning.py): real FlyWire wiring, real DoOR smells, the fly's dopamine rule.
The model learns whether 20 smells are good or bad. That learned state = its MEMORY.
Score = % of new sniffs of those 20 smells judged correctly (chance = 50%).

How the model decides (a readout that needs nothing but the brain itself):
  For each sniff it compares the "approach" and "avoid" decision neurons with how strongly they
  normally respond (their average response to smells it never learned). If approach is weaker
  than normal relative to avoid, the sniff is judged bad, and the other way round.

Tests
  A. UPLOAD: copy the learned brain into a new model.
       - copy the wiring map only (connections + synapse counts, no learned changes)
       - copy the learned strengths, with copy errors of 10%, 30%, 50%, 100%
  B. RELEARNING ("savings"): after each copy, give ONE more example of each smell.
       Compare with a brand-new brain given the same one example.
       If a bad copy relearns faster than a new brain, leftover traces helped.
  C. DAMAGE (loosely like brain diseases that lose cells or connections):
       on the learned brain, remove 10-70% of memory cells, or 10-70% of the
       memory-cell -> decision-neuron synapses, at random.
       Done for memories learned from 1 example and from 3 examples:
       do stronger (repeated) memories survive damage better?

This is a very simple model of one small fly circuit. It shows how memory behaves in THIS
model; it cannot say how human memory or dementia works.

Usage (D:\\Projects\\fly_project):
  py fly_memory.py --trials 20 --wiring fly_wiring_syn1.npz
Needs: door_data\\, the wiring file (+ its _mbon_nt.npz labels if present), fly_learning.py,
fly_faces.py, fly_smells.py, add_mbon_nt.py.
"""
import argparse
import csv
import os
import sys
import numpy as np
from fly_faces import load_wiring
from fly_smells import load_door
from fly_learning import load_layer2, top_barcodes
from add_mbon_nt import label_path


def learn(W, B, y, app, avo, rate):
    """Dopamine rule: bad -> weaken active cells' links to approach; good -> to avoid."""
    W = W.copy()
    for b, good in zip(B, y):
        active = b > 0
        target = avo if good else app
        W[np.ix_(active, target)] *= (1 - rate)
    return W


def judge(W, B_test, B_ref, app, avo, rng):
    """Approach vs avoid, each relative to its normal response (average over unlearned smells)."""
    def rel(group):
        normal = (B_ref @ W[:, group]).sum(1).mean()
        return (B_test @ W[:, group]).sum(1) / max(normal, 1e-12)
    score = rel(app) - rel(avo)
    pred = (score > 0).astype(int)
    ties = np.isclose(score, 0)
    pred[ties] = rng.integers(0, 2, ties.sum())
    return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--door_dir", default="door_data")
    p.add_argument("--wiring", default="fly_wiring_syn1.npz")
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--n_new", type=int, default=20)
    p.add_argument("--test_sniffs", type=int, default=10)
    p.add_argument("--active", type=float, default=0.05)
    p.add_argument("--rate", type=float, default=0.2)
    p.add_argument("--pairings", type=int, default=3, help="examples per smell for the original memory")
    p.add_argument("--errors", default="0.1,0.3,0.5,1.0,2.0,3.0", help="copy errors (0.3 = each strength off by ~30%%)")
    p.add_argument("--damage", default="0.1,0.3,0.5,0.7")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="fly_memory_results.csv")
    a = p.parse_args()

    W1, channels = load_wiring(a.wiring)
    W0 = load_layer2(a.wiring).toarray().astype(float)     # the map: synapse counts, no learning
    n_kc, n_mbon = W0.shape
    channels = [str(c) for c in channels]
    lp = label_path(a.wiring)
    if os.path.exists(lp):
        nt = np.load(lp, allow_pickle=False)["mbon_nt"].astype(str)
        app0, avo0 = np.isin(nt, ["GABA", "ACH"]), nt == "GLUT"
        split = "real (by transmitter)"
    else:
        app0 = avo0 = None
        split = "random half/half"
    G, _ = load_door(a.door_dir, 0.15, 0.9)
    shared = [g for g in G.columns if g in channels]
    col_idx = [channels.index(g) for g in shared]
    base = np.zeros((len(G), len(channels)))
    base[:, col_idx] = G[shared].values
    scale = base[:, col_idx].std()
    mask = np.zeros(len(channels), bool); mask[col_idx] = True
    W1d = W1.toarray()
    print(f"{len(G)} odours; {n_kc:,} memory cells -> {n_mbon} decision neurons; approach/avoid split: {split}",
          file=sys.stderr)

    def sniffs(rng, odours, reps):
        X = np.repeat(base[odours], reps, axis=0)
        X = X * (1 + a.noise * rng.standard_normal(X.shape)) + a.noise * scale * rng.standard_normal(X.shape)
        X[:, ~mask] = 0
        return top_barcodes(np.clip(X, 0, None) @ W1d, a.active), np.repeat(odours, reps)

    errors = [float(x) for x in a.errors.split(",")]
    damage = [float(x) for x in a.damage.split(",")]
    rows = []
    def add(test, cond, t, acc):
        rows.append([test, cond, t, round(acc, 3)])

    for t in range(a.trials):
        rng = np.random.default_rng(t)
        if app0 is None:
            app = np.zeros(n_mbon, bool); app[rng.permutation(n_mbon)[: n_mbon // 2]] = True
            avo = ~app
        else:
            app, avo = app0, avo0
        order = rng.permutation(len(G))
        new, rest = order[:a.n_new], order[a.n_new:]
        labels = np.zeros(len(G), int)
        labels[rng.permutation(new)[: a.n_new // 2]] = 1
        B_ref, _ = sniffs(rng, rest, 3)
        Bt, ot = sniffs(rng, new, a.test_sniffs)
        yt = labels[ot]
        acc = lambda W: np.mean(judge(W, Bt, B_ref, app, avo, rng) == yt) * 100
        B1, o1 = sniffs(rng, new, 1)                                  # the ONE relearning example

        mem = {}
        for k in sorted({1, a.pairings}):
            Bp, op = sniffs(rng, new, k)
            mem[k] = learn(W0, Bp, labels[op], app, avo, a.rate)
        Wmem = mem[a.pairings]

        # A + B: upload and relearning
        fresh_relearn = learn(W0, B1, labels[o1], app, avo, a.rate)
        add("A upload", "original brain (learned)", t, acc(Wmem))
        add("A upload", "copy: wiring map only", t, acc(W0))
        add("B relearn", "brand-new brain + 1 example", t, acc(fresh_relearn))
        add("B relearn", "copy: wiring map only + 1 example", t, acc(learn(W0, B1, labels[o1], app, avo, a.rate)))
        for e in errors:
            noise = np.clip(1 + e * rng.standard_normal(W0.shape), 0, None)
            Wc = Wmem * noise
            add("A upload", f"copy: strengths, {int(e * 100)}% error", t, acc(Wc))
            add("B relearn", f"copy: strengths, {int(e * 100)}% error + 1 example", t,
                acc(learn(Wc, B1, labels[o1], app, avo, a.rate)))

        # C: damage
        for k, Wk in mem.items():
            add("C damage", f"memory from {k} example(s), no damage", t, acc(Wk))
            for d in damage:
                Wc = Wk.copy(); Wc[rng.random(n_kc) < d, :] = 0
                add("C damage", f"memory from {k} example(s), lose {int(d * 100)}% of memory cells", t, acc(Wc))
                Wc = Wk * (rng.random(Wk.shape) >= d)
                add("C damage", f"memory from {k} example(s), lose {int(d * 100)}% of synapses", t, acc(Wc))
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["test", "condition", "trial", "accuracy"]); w.writerows(rows)

    acc_of = {(r[1], r[2]): r[3] for r in rows}
    brng = np.random.default_rng(0)
    def ci(vals):
        vals = np.asarray(vals)
        lo, hi = np.percentile(brng.choice(vals, (10000, len(vals))).mean(axis=1), [2.5, 97.5])
        return vals.mean(), lo, hi
    def show(cond):
        m, lo, hi = ci([acc_of[(cond, t)] for t in range(a.trials)])
        print(f"  {cond.ljust(62)} {m:5.1f}%  [{lo:4.1f} to {hi:4.1f}]")
    def diff(x, y, label):
        d = [acc_of[(x, t)] - acc_of[(y, t)] for t in range(a.trials)]
        m, lo, hi = ci(d)
        flag = "  <- clear" if lo > 0 or hi < 0 else ""
        print(f"  {label.ljust(62)} {m:+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]{flag}")

    print(f"\n% of sniffs of the 20 learned smells judged correctly (chance = 50%, mean [95% CI] over {a.trials} trials)")
    print(f"Original memory learned from {a.pairings} example(s) per smell.")
    conds = list(dict.fromkeys(r[1] for r in rows))
    for test in ["A upload", "B relearn", "C damage"]:
        print(f"\n{test.upper()}")
        for c in [c for c in conds if any(r[0] == test and r[1] == c for r in rows)]:
            show(c)

    print("\nRELEARNING: copy + 1 example MINUS brand-new brain + 1 example (positive = the copy's leftover memory helped)")
    for e in errors:
        diff(f"copy: strengths, {int(e * 100)}% error + 1 example", "brand-new brain + 1 example",
             f"{int(e * 100)}% copy error")
    print("\nHOW MUCH THE ONE EXAMPLE ADDED: (after relearning) MINUS (before relearning)")
    for e in errors:
        diff(f"copy: strengths, {int(e * 100)}% error + 1 example", f"copy: strengths, {int(e * 100)}% error",
             f"{int(e * 100)}% copy error")

    print("\nDAMAGE: points of memory LOST (damaged minus undamaged; closer to 0 = survived better)")
    for k in sorted({1, a.pairings}):
        for d in damage:
            for kind in ["memory cells", "synapses"]:
                diff(f"memory from {k} example(s), lose {int(d * 100)}% of {kind}",
                     f"memory from {k} example(s), no damage", f"{k} example(s): lose {int(d * 100)}% of {kind}")
    if a.pairings != 1:
        print(f"\nDid the memory from {a.pairings} examples LOSE LESS than the memory from 1 example? "
              f"(positive = repeated memory survived better)")
        for d in damage:
            for kind in ["memory cells", "synapses"]:
                x = f"memory from {a.pairings} example(s), lose {int(d * 100)}% of {kind}"
                y = f"memory from 1 example(s), lose {int(d * 100)}% of {kind}"
                d_ = [(acc_of[(x, t)] - acc_of[(f"memory from {a.pairings} example(s), no damage", t)])
                      - (acc_of[(y, t)] - acc_of[("memory from 1 example(s), no damage", t)]) for t in range(a.trials)]
                m, lo, hi = ci(d_)
                flag = "  <- clear" if lo > 0 or hi < 0 else ""
                print(f"  {f'lose {int(d * 100)}% of {kind}'.ljust(62)} {m:+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]{flag}")
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
