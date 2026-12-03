"""
Build the REAL fruit-fly smell-memory wiring from FlyWire Codex files.

Layer 1: smell channels (ALPN projection neurons, grouped by glomerulus) -> Kenyon cells
Layer 2: Kenyon cells -> MBONs (decision neurons), saved for Part 2

Usage (Windows, from D:\\Projects\\fly_project):
    py build_fly_wiring.py
    py build_fly_wiring.py --side right --min_syn 5 --data_dir data
    py build_fly_wiring.py --connections <unfiltered file name> --out fly_wiring_unfiltered.npz

Reads (from the data folder):
    classification.csv.gz           which class each neuron is (ALPN, Kenyon_Cell, MBON)
    consolidated_cell_types.csv.gz  cell type names (gives each ALPN's glomerulus)
    connections_princeton.csv.gz    who connects to whom, per brain region
Writes:
    fly_wiring.npz                  the wiring matrices + names, used by fly_faces.py

Data: FlyWire FAFB v783 (Dorkenwald et al. 2024; Schlegel et al. 2024).
"""
import argparse
import os
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp


def glomerulus_of(cell_type):
    """Uniglomerular PN types look like 'DA1_lPN', 'VA1d_adPN', 'DM6_PN', 'VP1d+_l2PN'.
    Returns the glomerulus name, or None for multiglomerular PNs (e.g. 'M_lPNm11A').
    Run with --show_skipped to check which names were kept and skipped."""
    if not isinstance(cell_type, str):
        return None
    if cell_type.startswith(("M_", "MZ_")):
        return None
    m = re.match(r"^([A-Za-z0-9+]+)_[A-Za-z0-9]*PN[A-Za-z0-9]*$", cell_type)
    return m.group(1) if m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--side", default="right", choices=["right", "left"],
                   help="which half of the brain to use (Kenyon cells on this side)")
    p.add_argument("--min_syn", type=int, default=5,
                   help="minimum synapses for a connection to count (Codex default: 5)")
    p.add_argument("--connections", default="connections_princeton.csv.gz",
                   help="connections file inside the data folder. The Codex 'Filtered' file already "
                        "drops rows under 5 synapses per brain region; use the 'Unfiltered' file to "
                        "sum regions first, then apply --min_syn")
    p.add_argument("--out", default="fly_wiring.npz")
    p.add_argument("--show_skipped", action="store_true",
                   help="list the projection-neuron types that were skipped / kept")
    a = p.parse_args()
    path = lambda f: os.path.join(a.data_dir, f)

    cls = pd.read_csv(path("classification.csv.gz"), usecols=["root_id", "class", "sub_class", "side"])
    types = pd.read_csv(path("consolidated_cell_types.csv.gz"), usecols=["root_id", "primary_type"])
    cls = cls.merge(types, on="root_id", how="left")

    kcs = cls[(cls["class"] == "Kenyon_Cell") & (cls["side"] == a.side)].copy()
    pns = cls[cls["class"] == "ALPN"].copy()
    pns["glomerulus"] = pns["primary_type"].map(glomerulus_of)
    multi = pns["glomerulus"].isna().sum()
    pns = pns.dropna(subset=["glomerulus"])
    mbons = cls[(cls["class"] == "MBON") & (cls["side"] == a.side)].copy()
    print(f"Kenyon cells ({a.side} side): {len(kcs):,}")
    print(f"Uniglomerular projection neurons: {len(pns):,}  (skipped {multi} as multiglomerular)")
    if a.show_skipped:
        skipped = cls[(cls["class"] == "ALPN")]
        skipped = skipped[skipped["primary_type"].map(glomerulus_of).isna()]
        counts = skipped["primary_type"].fillna("(no type)").value_counts()
        print(f"\n  Skipped projection-neuron types ({len(counts)} types):")
        print("   " + ", ".join(f"{k} ({v})" for k, v in counts.items()))
        kept = pns["primary_type"].value_counts()
        print(f"\n  Kept types, first 40 of {len(kept)}:")
        print("   " + ", ".join(f"{k}->{glomerulus_of(k)} ({v})" for k, v in kept.head(40).items()))
        print()
    print(f"MBONs ({a.side} side): {len(mbons):,}")

    kc_ids, pn_ids, mbon_ids = set(kcs.root_id), set(pns.root_id), set(mbons.root_id)
    wanted = []
    print("Reading connections (about a minute)...")
    for chunk in pd.read_csv(path(a.connections),
                             usecols=["pre_root_id", "post_root_id", "syn_count"],
                             chunksize=2_000_000):
        pre, post = chunk.pre_root_id, chunk.post_root_id
        keep = (pre.isin(pn_ids) & post.isin(kc_ids)) | (pre.isin(kc_ids) & post.isin(mbon_ids))
        wanted.append(chunk[keep])
    conn = pd.concat(wanted)
    # Sum synapses over brain regions FIRST, then apply the threshold
    conn = conn.groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
    if a.show_skipped:
        pk = conn[conn.pre_root_id.isin(pn_ids) & conn.post_root_id.isin(kc_ids)]
        pk = pk.merge(pns[["root_id", "glomerulus"]], left_on="pre_root_id", right_on="root_id")
        print(f"  Smell-channel inputs per Kenyon cell at different synapse cutoffs:")
        for cut in [1, 2, 3, 5]:
            per_kc = pk[pk.syn_count >= cut].groupby("post_root_id").glomerulus.nunique()
            print(f"    >= {cut} synapses: mean {per_kc.mean():.2f} channels per KC, "
                  f"{len(per_kc):,} KCs with input")
        print(f"  (Smallest synapse count in the file: {conn.syn_count.min()})\n")
    conn = conn[conn.syn_count >= a.min_syn]

    # ---- Layer 1: glomerulus (smell channel) x Kenyon cell, summed synapses
    l1 = conn[conn.pre_root_id.isin(pn_ids) & conn.post_root_id.isin(kc_ids)]
    l1 = l1.merge(pns[["root_id", "glomerulus"]], left_on="pre_root_id", right_on="root_id")
    l1 = l1.groupby(["glomerulus", "post_root_id"], as_index=False)["syn_count"].sum()
    channels = sorted(l1.glomerulus.unique())
    kc_list = sorted(set(l1.post_root_id))            # KCs with at least one smell input
    ch_idx = {g: i for i, g in enumerate(channels)}
    kc_idx = {k: i for i, k in enumerate(kc_list)}
    W1 = sp.csr_matrix((l1.syn_count.values.astype(float),
                        (l1.glomerulus.map(ch_idx), l1.post_root_id.map(kc_idx))),
                       shape=(len(channels), len(kc_list)))

    # ---- Layer 2: Kenyon cell x MBON, summed synapses
    l2 = conn[conn.pre_root_id.isin(kc_ids) & conn.post_root_id.isin(mbon_ids)]
    l2 = l2[l2.pre_root_id.isin(kc_idx)]
    mbon_list = sorted(set(l2.post_root_id))
    mb_idx = {m: i for i, m in enumerate(mbon_list)}
    W2 = sp.csr_matrix((l2.syn_count.values.astype(float),
                        (l2.pre_root_id.map(kc_idx), l2.post_root_id.map(mb_idx))),
                       shape=(len(kc_list), len(mbon_list)))

    kc_info = kcs.set_index("root_id").loc[kc_list]
    mbon_info = mbons.set_index("root_id").loc[mbon_list] if mbon_list else mbons.iloc[:0]
    np.savez_compressed(
        a.out,
        W1_data=W1.data, W1_indices=W1.indices, W1_indptr=W1.indptr, W1_shape=W1.shape,
        W2_data=W2.data, W2_indices=W2.indices, W2_indptr=W2.indptr, W2_shape=W2.shape,
        channels=np.array(channels), kc_ids=np.array(kc_list),
        kc_subclass=kc_info["sub_class"].astype(str).values,
        mbon_ids=np.array(mbon_list), mbon_types=mbon_info["primary_type"].astype(str).values,
        side=a.side, min_syn=a.min_syn, connections_file=a.connections)

    # ---- Sanity checks against published numbers
    inputs_per_kc = np.diff((W1 > 0).T.tocsr().indptr)
    kcs_per_channel = np.asarray((W1 > 0).sum(axis=1)).ravel()
    print(f"\nLayer 1: {len(channels)} smell channels -> {len(kc_list):,} Kenyon cells "
          f"({len(kcs) - len(kc_list):,} KCs had no smell input at >= {a.min_syn} synapses)")
    print(f"  smell channels per Kenyon cell: mean {inputs_per_kc.mean():.2f}, "
          f"median {np.median(inputs_per_kc):.0f}  (published: about 6)")
    busiest = np.argsort(-kcs_per_channel)
    print(f"  most-used channels: " + ", ".join(f"{channels[i]} ({kcs_per_channel[i]})" for i in busiest[:5]))
    print(f"  least-used channels: " + ", ".join(f"{channels[i]} ({kcs_per_channel[i]})" for i in busiest[-5:]))
    print(f"  busiest / median channel use: {kcs_per_channel.max() / np.median(kcs_per_channel):.1f}x")
    print(f"Layer 2: {len(kc_list):,} Kenyon cells -> {len(mbon_list)} MBONs, "
          f"{W2.nnz:,} connections")
    print(f"\nSaved to {a.out}  (connections file: {a.connections})")


if __name__ == "__main__":
    main()
