"""
"Would the copy still be you?"

Two brains can be equally GOOD at a task but still make DIFFERENT choices.
Here, brains with different wiring learn the SAME 20 smells (same sniffs, same good/bad labels).
Then they judge smells they NEVER learned. How often do they agree with the original brain?

Original brain: the real right-side wiring (--wiring).
Compared with the original:
  Same brain, new sniffs        the original judged again on fresh sniffs (how often a brain
                                agrees with ITSELF: the highest agreement possible).
                                Every other brain is judged on those same fresh sniffs, so the
                                comparison with this baseline is fair.
  Scrambled memory-cell wiring  same design, connections to memory cells moved at random
  Scrambled whole pathway       also the memory-cell -> decision-neuron wiring scrambled
                                (dopamine rule only)
  Even wiring                   no busy channels
  Other half of the brain       the real LEFT wiring (--other), a separately wired real copy.
                                NOTE: with the dopamine rule it also has its own decision neurons
                                and its own random approach/avoid split, so it can differ for
                                that reason too. With standard ML this does not apply.
  No fly (raw smells)           standard ML straight on the smell data (ML only)
  Chance                        two brains guessing independently with the same good/bad rates

Two learning rules, as in fly_learning.py: standard ML on barcodes, and the dopamine rule
(random approach/avoid split, the same for every version that shares the decision neurons).

Usage (D:\\Projects\\fly_project):
  py fly_identity.py --trials 20 --wiring fly_wiring.npz --other fly_wiring_left.npz
Needs: door_data\\, fly_faces.py, fly_smells.py, fly_learning.py.
"""
import argparse
import csv
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from fly_faces import load_wiring, shuffle_keep_counts, even_wiring
from fly_smells import load_door
from fly_learning import load_layer2, shuffle_weighted, top_barcodes, dopamine_judge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--door_dir", default="door_data")
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--other", default="fly_wiring_left.npz", help="other half of the brain (none to skip)")
    p.add_argument("--n_learn", type=int, default=20)
    p.add_argument("--pairings", type=int, default=3)
    p.add_argument("--test_sniffs", type=int, default=10)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--active", type=float, default=0.05)
    p.add_argument("--rate", type=float, default=0.2)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--csv", default="fly_identity_results.csv")
    a = p.parse_args()
    if a.other.lower() in ("", "none"):
        a.other = ""

    G, _ = load_door(a.door_dir, 0.15, 0.9)
    gloms = list(G.columns)
    brains = {}
    def add_brain(key, path):
        W1, ch = load_wiring(path)
        ch = [str(c) for c in ch]
        idx = [(gloms.index(c), i) for i, c in enumerate(ch) if c in gloms]
        brains[key] = dict(W1=W1, W2=load_layer2(path), idx=idx, n_ch=len(ch))
    add_brain("orig", a.wiring)
    if a.other:
        add_brain("other", a.other)
    o = brains["orig"]
    n_od = len(G)
    Gv = G.values
    scale = Gv.std()
    print(f"{n_od} odours; original: {o['W1'].shape[1]:,} memory cells, {o['W2'].shape[1]} decision neurons"
          + (f"; other half: {brains['other']['W1'].shape[1]:,} memory cells" if a.other else ""), file=sys.stderr)

    def gsniffs(rng, odours, reps):
        """Sniffs at the glomerulus level, so every brain smells exactly the same thing."""
        X = np.repeat(Gv[odours], reps, axis=0)
        X = X * (1 + a.noise * rng.standard_normal(X.shape)) + a.noise * scale * rng.standard_normal(X.shape)
        return np.clip(X, 0, None), np.repeat(odours, reps)

    def to_channels(Xg, brain):
        X = np.zeros((len(Xg), brain["n_ch"]))
        for g, c in brain["idx"]:
            X[:, c] = Xg[:, g]
        return X

    rows = []
    for t in range(a.trials):
        rng = np.random.default_rng(t)
        order = rng.permutation(n_od)
        learn, unseen = order[:a.n_learn], order[a.n_learn:]
        y = np.zeros(n_od, int); y[rng.permutation(learn)[: a.n_learn // 2]] = 1
        Xp, op = gsniffs(rng, learn, a.pairings)
        tests = {}
        for name, ods in [("learned", learn), ("NEW", unseen)]:
            tests[name] = (gsniffs(rng, ods, a.test_sniffs), gsniffs(rng, ods, a.test_sniffs))

        n_m = o["W2"].shape[1]
        app = np.zeros(n_m, bool); app[rng.permutation(n_m)[: n_m // 2]] = True
        versions = {
            "Original": (o, o["W1"], o["W2"], app),
            "Scrambled memory-cell wiring": (o, shuffle_keep_counts(o["W1"], rng), o["W2"], app),
            "Scrambled whole pathway": (o, shuffle_keep_counts(o["W1"], rng), shuffle_weighted(o["W2"], rng), app),
            "Even wiring": (o, even_wiring(o["W1"], rng), o["W2"], app),
        }
        if a.other:
            b = brains["other"]
            m2 = b["W2"].shape[1]
            app2 = np.zeros(m2, bool); app2[rng.permutation(m2)[: m2 // 2]] = True
            versions["Other half of the brain"] = (b, b["W1"], b["W2"], app2)

        for rule in ["standard ML", "dopamine rule"]:
            for test_name, ((Xa, oa), (Xb, ob)) in tests.items():
                preds = {}
                for vname, (brain, W1, W2, ap) in versions.items():
                    if rule == "standard ML" and vname == "Scrambled whole pathway":
                        continue
                    Wd = W1.toarray()
                    enc = lambda Xg: top_barcodes(to_channels(Xg, brain) @ Wd, a.active)
                    Bp = enc(Xp)
                    def decide(Xg):
                        Bt = enc(Xg)
                        if rule == "standard ML":
                            return LogisticRegression(max_iter=2000).fit(Bp, y[op]).predict(Bt)
                        return dopamine_judge(Bp, y[op], Bt, W2, ap, ~ap, a.rate, rng)[0]
                    # every other brain is tested on a FRESH set of sniffs (set b), the same set the
                    # 'same brain' baseline uses, so sniff-to-sniff noise affects all of them equally
                    if vname == "Original":
                        preds["Original"] = decide(Xa)
                        preds["Same brain, new sniffs"] = decide(Xb)
                    else:
                        preds[vname] = decide(Xb)
                if rule == "standard ML":
                    clf = LogisticRegression(max_iter=2000).fit(Xp, y[op])
                    preds["No fly (raw smells)"] = clf.predict(Xb)
                ref = preds["Original"]
                for vname, pr in preds.items():
                    if vname == "Original":
                        continue
                    agree = np.mean(pr == ref) * 100
                    q1, q2 = ref.mean(), pr.mean()
                    chance = (q1 * q2 + (1 - q1) * (1 - q2)) * 100
                    rows.append([rule, test_name, vname, t, round(agree, 3), round(chance, 3)])
                if test_name == "learned":
                    for vname, pr in preds.items():
                        truth = y[oa] if vname == "Original" else y[ob]
                        rows.append([rule, "accuracy on learned smells", vname, t,
                                     round(np.mean(pr == truth) * 100, 3), np.nan])
        print(f"trial {t + 1}/{a.trials} done", file=sys.stderr, flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "test", "version", "trial", "value", "chance_agreement"])
        w.writerows(rows)

    brng = np.random.default_rng(0)
    def ci(v):
        v = np.asarray(v, float)
        lo, hi = np.percentile(brng.choice(v, (10000, len(v))).mean(axis=1), [2.5, 97.5])
        return v.mean(), lo, hi
    for rule in ["standard ML", "dopamine rule"]:
        R = [r for r in rows if r[0] == rule]
        print(f"\n===== {rule.upper()} =====")
        print("  How GOOD each brain is: % correct on the learned smells")
        for v in dict.fromkeys(r[2] for r in R if r[1] == "accuracy on learned smells"):
            m, lo, hi = ci([r[4] for r in R if r[1] == "accuracy on learned smells" and r[2] == v])
            print(f"    {v.ljust(32)} {m:5.1f}%  [{lo:4.1f} to {hi:4.1f}]")
        for test in ["learned", "NEW"]:
            label = "learned smells" if test == "learned" else "NEW smells (never learned: pure 'personality')"
            print(f"\n  % of decisions that AGREE with the original brain, {label}")
            vs = list(dict.fromkeys(r[2] for r in R if r[1] == test))
            ch = ci([r[5] for r in R if r[1] == test])[0]
            for v in vs:
                m, lo, hi = ci([r[4] for r in R if r[1] == test and r[2] == v])
                print(f"    {v.ljust(32)} {m:5.1f}%  [{lo:4.1f} to {hi:4.1f}]")
            print(f"    {'Chance (independent guessing)'.ljust(32)} {ch:5.1f}%")
            same = {r[3]: r[4] for r in R if r[1] == test and r[2] == "Same brain, new sniffs"}
            print("    Difference from 'Same brain, new sniffs' (negative = a different 'individual'):")
            for v in vs:
                if v == "Same brain, new sniffs":
                    continue
                d = [r[4] - same[r[3]] for r in R if r[1] == test and r[2] == v]
                m, lo, hi = ci(d)
                flag = "  <- clear" if lo > 0 or hi < 0 else ""
                print(f"      {v.ljust(30)} {m:+5.1f}  [{lo:+5.1f} to {hi:+5.1f}]{flag}")
    print(f"\nSaved to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
