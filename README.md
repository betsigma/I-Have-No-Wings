# I Have No Wings, and I Must Fly

Code and results for the STEMScope research article *"I Have No Wings, and I Must Fly"* by Betsy Tran.

The project copies the real wiring of a fruit fly's smell and memory system from the FlyWire connectome (61 smell channels → 2,374 memory cells, called Kenyon cells) into a computer, and asks:

> **Can a real fly's brain map help a computer learn and remember from fewer examples?**

## Results in the article and the script behind each one

| Article section | What it tests | Script | Results file |
|---|---|---|---|
| 4. Experiment 1: Face recognition | Recognising faces from 1 photo; real vs scrambled wiring | `fly_faces.py` | `fly_faces_results.csv` |
| 5. Experiment 2: Smells | Learning good vs bad smells from 1 example; fly's dopamine rule | `fly_learning.py` | `fly_learning_*.csv` |
| 6.1 Experiment 3: Can memories be uploaded? | Copying a trained brain: map only vs connection strengths; damage | `fly_memory.py` | `fly_memory_results.csv` |
| 6.2 Experiment 4: Would the copy be you? | Brains with different wiring: same skill, different answers on new smells | `fly_identity.py` | `fly_identity_results.csv` |
| Figures 3–5 | Bar charts of Experiments 2–4 | `make_figs.py` | `fig3_smells.png`, `fig4_memory.png`, `fig5_identity.png` |

All experiments use 20 trials.

## Files

**Core (needed for the article results)**

| File | What it does |
|---|---|
| `build_fly_wiring.py` | Reads the FlyWire download and builds the smell-channel → memory-cell wiring (`fly_wiring*.npz`) |
| `add_mbon_nt.py` | Adds the output (decision) neurons and their predicted transmitters (`*_mbon_nt.npz`) |
| `check_data.py` | Checks that the FlyWire data files are in place |
| `flyhash.py`, `faces.py` | Shared helpers: the fly "barcode" method and loading the face photos |
| `fly_faces.py` | Experiment 1 |
| `fly_smells.py` | Loads the DoOR smell data (used by Experiments 2–4); also a smell recognition test |
| `fly_learning.py` | Experiment 2 |
| `fly_memory.py` | Experiment 3 |
| `fly_identity.py` | Experiment 4 |
| `train_fly_faces_v2.py` | Training helpers that `fly_learning.py` can use |
| `get_door.py` | Downloads the DoOR smell data into `door_data/` |
| `analyze_fly_faces.py` | Draws the Experiment 1 charts |
| `make_figs.py` | Draws Figures 3–5 of the article |
| `fly_wiring*.npz` | The ready-made fly wiring (right side 5+ synapses, right side 1+ synapse, left side, and others), so you can run the experiments without downloading FlyWire |

**Extra tests (not in the article)**

| File | What it tests |
|---|---|
| `fly_valence.py` + `knaden_valence.csv` | Can the wiring predict whether a never-smelled odour is attractive? (No: about 53%) |
| `fly_fovea.py` | A prediction from Zheng et al. (2022) about food odours (not supported) |
| `train_fly_faces.py`, `train_fly_inputs.py` | Training the fly wiring as a machine-learning layer on faces |

## How to run

1. Install Python 3 and the packages:
   ```
   pip install -r requirements.txt
   ```
2. **Fly wiring.** The `fly_wiring*.npz` files are included, so you can skip this step. To rebuild them, download these files (FlyWire public release, version 783) from the FlyWire Codex download page (https://codex.flywire.ai/api/download) into a folder called `data/`:
   `connections_princeton.csv.gz`, `classification.csv.gz`, `consolidated_cell_types.csv.gz`, `neurons.csv.gz`
   Then run:
   ```
   py check_data.py
   py build_fly_wiring.py                                            (right side, 5+ synapses -> fly_wiring.npz)
   py build_fly_wiring.py --min_syn 1 --out fly_wiring_syn1.npz
   py build_fly_wiring.py --side left --out fly_wiring_left.npz
   py add_mbon_nt.py --wiring fly_wiring.npz
   py add_mbon_nt.py --wiring fly_wiring_syn1.npz
   py add_mbon_nt.py --wiring fly_wiring_left.npz
   ```
3. **Smell data:**
   ```
   py get_door.py
   ```
4. **Experiments** (the face photos download automatically through scikit-learn):
   ```
   py fly_faces.py --trials 20                                       (Experiment 1)
   py fly_learning.py --trials 20 --valence real                     (Experiment 2)
   py fly_memory.py --trials 20                                      (Experiment 3)
   py fly_identity.py --trials 20 --wiring fly_wiring.npz --other fly_wiring_left.npz   (Experiment 4)
   py make_figs.py                                                   (Figures 3-5)
   ```
   On Mac or Linux, type `python3` instead of `py`.

## Limits

This is a simplified model of one fly's brain. It uses the wiring map only, with no brain chemistry except a simple dopamine learning rule. The memories in Experiments 3 and 4 come from training the model; the FlyWire map cannot show a real fly's memories.

## Data credits

- **FlyWire connectome:** Dorkenwald, S., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature, 634*, 124–138. https://doi.org/10.1038/s41586-024-07558-y, and Schlegel, P., et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature, 634*, 139–152. https://doi.org/10.1038/s41586-024-07686-5
- **FlyWire Codex:** Matsliah, A., et al. (2023). *Codex: Connectome data explorer*. https://doi.org/10.13140/RG.2.2.35928.67844
- **DoOR smell data:** Münch, D., & Galizia, C. G. (2016). DoOR 2.0—Comprehensive mapping of *Drosophila melanogaster* odorant responses. *Scientific Reports, 6*, 21841. https://doi.org/10.1038/srep21841
- **Face photos:** the Olivetti faces dataset (AT&T Laboratories Cambridge), loaded through scikit-learn.
- **Fly barcode method:** Dasgupta, S., Stevens, C. F., & Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science, 358*(6364), 793–796. https://doi.org/10.1126/science.aam9868
- **Odour attraction labels** (extra test): Knaden, M., et al. (2012). Spatial representation of odorant valence in an insect brain. *Cell Reports, 1*(4), 392–399.
