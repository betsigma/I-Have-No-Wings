import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
INK, QUIET = "#1a1a1a", "#555555"
LAV, LAV_E = "#cfc8ea", "#8a7cc8"
PINK, PINK_E = "#f4cddb", "#d98aa8"
YEL, YEL_E = "#fde9b3", "#e9b949"
GREY, GREY_E = "#e4e2dc", "#b9b6ad"


def finish(ax, chance, chance_label, xmax=100):
    ax.set_xlim(0, xmax)
    ax.axvline(chance, color="#888888", ls=(0, (4, 4)), lw=1)
    ax.text(chance, -0.75, chance_label, ha="center", va="top", fontsize=11, color=QUIET)
    ax.invert_yaxis()
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=13)


def hbar(fname, title, note, labels, values, fills, edges, chance, chance_label, inside=()):
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labels) + 1.9), dpi=200)
    y = list(range(len(labels)))
    ax.barh(y, values, height=0.58, color=fills, edgecolor=edges, linewidth=1.2)
    ax.set_yticks(y, labels)
    for i, v in enumerate(values):
        if i in inside:
            ax.text(v - 1.2, i, f"{v:.1f}%", va="center", ha="right", fontsize=13, fontweight="bold", color=INK)
        else:
            ax.text(v + 1.2, i, f"{v:.1f}%", va="center", ha="left", fontsize=13, fontweight="bold", color=INK)
    finish(ax, chance, chance_label)
    fig.text(0.02, 0.97, note, fontsize=11.5, color=QUIET, va="top")
    fig.subplots_adjust(left=0.33, right=0.93, top=1 - 0.75 / (0.62 * len(labels) + 1.9), bottom=0.6 / (0.62 * len(labels) + 1.9))
    fig.savefig(fname, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


# Experiment 2 (fly_learning.py, right side >=5 synapses, 1 example per smell, 20 trials)
hbar("fig3_smells.png",
     "The fly's barcodes helped the computer learn good vs bad smells",
     "Right answers after 1 example per smell (20 smells, 20 trials)",
     ["Computer + fly's barcodes", "Fly's own dopamine rule", "Computer without the fly wiring"],
     [90.2, 79.3, 78.3],
     [LAV, YEL, GREY], [LAV_E, YEL_E, GREY_E],
     50, "Guessing: 50%")

# Experiment 3 (fly_memory.py, right side >=1 synapse, 20 trials)
hbar("fig4_memory.png",
     "Copying only the map lost the memory; copying the strengths kept it",
     "Memory score after the brain learned 20 smells and was copied into a new model",
     ["Original brain", "Copy of the brain map only", "Copy of the strengths (100% error)", "Copy of the strengths (300% error)"],
     [84.5, 48.8, 82.9, 80.8],
     [LAV, PINK, LAV, LAV], [LAV_E, PINK_E, LAV_E, LAV_E],
     50, "Guessing: 50%", inside=(1,))

# Experiment 4 (fly_identity.py, run 1, computer learning, 37 never-learned smells, 20 trials)
hbar("fig5_identity.png",
     "Different wiring learned just as well, but answered new smells differently",
     "How often each brain gave the same answer as the real brain on 37 new smells (all learned the 20 smells at about 96%)",
     ["Real brain, trained again", "Scrambled copy", "Left half of the brain"],
     [81.4, 77.7, 77.8],
     [LAV, PINK, YEL], [LAV_E, PINK_E, YEL_E],
     51.9, "Same answer by luck: 52%")
print("done")
