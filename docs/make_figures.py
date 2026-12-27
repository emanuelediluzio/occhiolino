"""Genera le figure del README dai risultati salvati in results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CATS = {"cashew": "Anacardi", "capsules": "Capsule", "pcb1": "Scheda pcb1", "pcb3": "Scheda pcb3"}
MODELS = {"dinov2-small": ("DINOv2", "#c3cad3"), "dinov3-small": ("DINOv3", "#7ba4f4"),
          "finale": ("DINOv3 + foto specchiate", "#1d4ed8")}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, key, title in zip(axes, ("missed", "false_reject"), ("Difettosi non rilevati (%)", "Buoni scartati per errore (%)")):
    for j, (m, (name, color)) in enumerate(MODELS.items()):
        v = [100 * np.mean([r[key] for r in json.loads((ROOT / f"results/{c}_{m}.json").read_text())
                            if r.get("method", "insieme") == "insieme" and r.get("n_bad", 20) == 20]) for c in CATS]
        y = np.arange(len(CATS)) + (j - 1) * 0.27
        ax.barh(y, v, 0.25, color=color, label=name)
        for a, b in zip(y, v):
            ax.text(b + 0.3, a, f"{b:.1f}".replace(".", ","), va="center", fontsize=8.5)
    ax.set_yticks(range(len(CATS)), CATS.values())
    ax.set_xlim(0, 26)
    ax.set_title(title, fontsize=11, loc="left")
    ax.xaxis.set_visible(False)
    ax.tick_params(left=False)
    ax.spines[:].set_visible(False)
axes[0].invert_yaxis()
axes[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(ROOT / "docs/risultati.png", dpi=170, facecolor="white")
