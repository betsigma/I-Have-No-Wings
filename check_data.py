"""
Two data checks (D:\\Projects\\fly_project):

1. Neurotransmitter: does FlyWire's per-NEURON prediction file agree with what we used
   (per-connection predictions), and does it also give MBON02 / MBON10 different
   transmitters on the left and right? Needs the Codex file "Neurotransmitter Type
   Predictions" saved in the data folder (neurons.csv.gz, or any file name containing "neurotransmitter").
2. VP channels: what does FlyWire's own classification call the VP projection neurons?
   (Checks my guess that they carry temperature / humidity, not smell.)

Usage:  py check_data.py
"""
import glob
import os
import pandas as pd

D = "data"
cls = pd.read_csv(os.path.join(D, "classification.csv.gz"))
types = pd.read_csv(os.path.join(D, "consolidated_cell_types.csv.gz"), usecols=["root_id", "primary_type"])
info = cls.merge(types, on="root_id", how="left")

print("=== 1. Neurotransmitter predictions for MBONs ===")
files = [f for f in glob.glob(os.path.join(D, "*"))
         if "neurotransmitter" in os.path.basename(f).lower() or os.path.basename(f).lower().startswith("neurons.csv")]
if not files:
    print("No neurotransmitter file found in the data folder. Download 'Neurotransmitter Type "
          "Predictions' from Codex and put it in data\\, then run again.")
else:
    nt = pd.read_csv(files[0])
    print(f"File: {files[0]}\nColumns: {list(nt.columns)}")
    idcol = next(c for c in nt.columns if "root_id" in c.lower())
    nt = nt.rename(columns={idcol: "root_id"})
    m = info[info["class"] == "MBON"].merge(nt, on="root_id", how="left")
    keep = [c for c in m.columns if c not in ("flow", "super_class", "hemilineage", "nerve", "class")]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(m[keep].sort_values(["primary_type", "side"]).to_string(index=False))

print("\n=== 2. What FlyWire calls the VP projection neurons ===")
vp = info[(info["class"] == "ALPN") & info["primary_type"].astype(str).str.startswith("VP")]
print(vp.groupby(["primary_type", "sub_class"], dropna=False).size().to_string())
print("\nAll ALPN sub-classes in the file:")
print(info[info["class"] == "ALPN"]["sub_class"].value_counts(dropna=False).to_string())
