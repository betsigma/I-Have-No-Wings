"""
Download the two DoOR 2.0 files needed for the smell test into a folder called door_data.

DoOR (Database of Odorant Responses): Muench & Galizia (2016), Scientific Reports 6:21841.
Data: github.com/ropensci/DoOR.data, licence CC-BY-SA 4.0.

Usage (Windows):  py get_door.py
"""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/ropensci/DoOR.data/master/data/"
FILES = ["door_response_matrix.csv", "door_mappings.csv"]

os.makedirs("door_data", exist_ok=True)
for name in FILES:
    out = os.path.join("door_data", name)
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(BASE + name, out)
    print(f"  saved {out} ({os.path.getsize(out) / 1024:.0f} KB)")
print("Done. Now run: py fly_smells.py")
