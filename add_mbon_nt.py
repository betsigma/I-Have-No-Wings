"""
Add each decision neuron's (MBON's) neurotransmitter to a wiring file.

Why: Aso et al. 2014 (eLife 3:e04580) turned on MBON types one at a time and found that
"all MBONs eliciting aversion were glutamatergic and all the MBONs eliciting attraction were
either GABAergic or cholinergic". So we use the transmitter as the approach/avoid label:
    glutamate  -> avoid group
    GABA, ACh  -> approach group
    other      -> left out of both groups

FlyWire predicts a transmitter for every connection (column nt_type). For each MBON we add
up the synapses it SENDS, by transmitter, and take the most common one.

Usage (in D:\\Projects\\fly_project):
    py add_mbon_nt.py --wiring fly_wiring_syn1.npz
    py add_mbon_nt.py --wiring fly_wiring.npz
This saves the labels next to the wiring file, e.g. fly_wiring_syn1_mbon_nt.npz.
The wiring file itself is not changed.
"""
import argparse
import os
import numpy as np
import pandas as pd


def label_path(wiring):
    return wiring[:-4] + "_mbon_nt.npz" if wiring.endswith(".npz") else wiring + "_mbon_nt.npz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wiring", default="fly_wiring.npz")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--connections", default=None,
                   help="connections file inside the data folder (default: the one the wiring was built from)")
    a = p.parse_args()

    z = np.load(a.wiring, allow_pickle=False)     # only plain arrays are read below
    mbon_ids = z["mbon_ids"]
    conn_file = a.connections or (str(z["connections_file"]) if "connections_file" in z.files
                                  else "connections_princeton.csv.gz")
    print(f"{len(mbon_ids)} MBONs in {a.wiring}; reading {conn_file} (about a minute)...")

    ids = set(mbon_ids.tolist())
    parts = []
    for chunk in pd.read_csv(os.path.join(a.data_dir, conn_file),
                             usecols=["pre_root_id", "syn_count", "nt_type"], chunksize=2_000_000):
        parts.append(chunk[chunk.pre_root_id.isin(ids)])
    out = pd.concat(parts)
    by_nt = out.groupby(["pre_root_id", "nt_type"])["syn_count"].sum().unstack(fill_value=0)
    share = by_nt.div(by_nt.sum(axis=1), axis=0)

    nt, conf = [], []
    for m in mbon_ids:
        if m in share.index:
            nt.append(str(share.loc[m].idxmax())); conf.append(float(share.loc[m].max()))
        else:
            nt.append("unknown"); conf.append(0.0)
    # cell type names come from the FlyWire cell-type file (the copy inside the wiring file
    # is stored in a format numpy won't open safely)
    try:
        ct = pd.read_csv(os.path.join(a.data_dir, "consolidated_cell_types.csv.gz"),
                         usecols=["root_id", "primary_type"]).set_index("root_id")["primary_type"]
        types = [str(ct.get(m, "?")) for m in mbon_ids]
    except (OSError, ValueError):
        types = ["?"] * len(mbon_ids)
    group = {"GLUT": "avoid", "GABA": "approach", "ACH": "approach"}
    print(f"\n  {'MBON type':<18}{'transmitter':<13}{'share of its synapses':<24}group")
    for t, n, c in sorted(zip(types, nt, conf)):
        print(f"  {str(t):<18}{n:<13}{c:>6.0%}{'':<18}{group.get(n, 'left out')}")
    counts = pd.Series([group.get(n, "left out") for n in nt]).value_counts()
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))

    out_path = label_path(a.wiring)
    np.savez_compressed(out_path, mbon_ids=mbon_ids, mbon_nt=np.array(nt), share=np.array(conf))
    print(f"\nSaved labels to {out_path}")


if __name__ == "__main__":
    main()
