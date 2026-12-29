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
fig.savefig(ROOT / "docs/confronto-modelli.png", dpi=170, facecolor="white")

NAMES = {"pcb1": "Scheda pcb1", "pcb2": "Scheda pcb2", "pcb3": "Scheda pcb3", "pcb4": "Scheda pcb4", "capsules": "Capsule",
         "cashew": "Anacardi", "candle": "Candele", "macaroni1": "Maccheroni 1", "macaroni2": "Maccheroni 2",
         "chewinggum": "Gomme", "fryum": "Snack", "pipe_fryum": "Snack a tubo"}
USED = {"0 difettosi, finale": ("solo pezzi buoni", "#c3cad3"), "5 difettosi, finale": ("+ 5 difettosi", "#7ba4f4"),
        "20 difettosi, finale": ("+ 20 difettosi", "#1d4ed8")}
rows = {(r["category"], r["method"]): 100 * r["missed"] for r in json.loads((ROOT / "results/generica_test.json").read_text())}
for c in ("macaroni1", "macaroni2", "candle"):  # qui si attiva l'ingrandimento dei pezzi
    zoom = {r["method"]: 100 * r["missed"] for r in json.loads((ROOT / f"results/{c}_ingrandita.json").read_text())}
    rows |= {(c, m): zoom[m.split(",")[0]] for m in USED}
order = sorted(NAMES, key=lambda c: rows[c, "20 difettosi, finale"])
fig, ax = plt.subplots(figsize=(10, 7))
for j, (m, (name, color)) in enumerate(USED.items()):
    y, v = np.arange(len(order)) + (j - 1) * 0.27, [rows[c, m] for c in order]
    ax.barh(y, v, 0.25, color=color, label=name)
    for a, b in zip(y, v):
        ax.text(b + 0.6, a, f"{b:.0f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(order)), [NAMES[c] for c in order])
ax.set_title("Difettosi non rilevati (%), su 60 per prodotto", fontsize=11, loc="left")
ax.xaxis.set_visible(False)
ax.tick_params(left=False)
ax.spines[:].set_visible(False)
ax.invert_yaxis()
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(ROOT / "docs/risultati.png", dpi=170, facecolor="white")

NEW = {"05 cable end sleeve": "Terminale per cavi", "08 ethernet connector": "Connettore ethernet", "12 rotary encoder": "Encoder",
       "28 key": "Chiave", "35 pink tablet": "Pastiglia rosa", "38 round pill": "Pillola", "39 self-tapping bolt": "Vite",
       "48 saw blade": "Lama da sega"}
rows = {(r["product"], r["method"]): 100 * r["missed"] for r in json.loads((ROOT / "results/conferma_viaduct.json").read_text())}
USED = {"0: + ultimo strato e base": ("solo pezzi buoni", "#c3cad3"), "5: + ultimo strato": ("+ 5 difettosi", "#7ba4f4"),
        "20: + ultimo strato": ("+ 19-20 difettosi", "#1d4ed8")}
order = sorted(NEW, key=lambda c: rows[c, "20: + ultimo strato"])
fig, ax = plt.subplots(figsize=(10, 5))
for j, (m, (name, color)) in enumerate(USED.items()):
    y, v = np.arange(len(order)) + (j - 1) * 0.27, [rows[c, m] for c in order]
    ax.barh(y, v, 0.25, color=color, label=name)
    for a, b in zip(y, v):
        ax.text(b + 0.6, a, f"{b:.0f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(order)), [NEW[c] for c in order])
ax.set_title("Prodotti nuovi: difettosi non rilevati (%)", fontsize=11, loc="left")
ax.xaxis.set_visible(False)
ax.tick_params(left=False)
ax.spines[:].set_visible(False)
ax.invert_yaxis()
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(ROOT / "docs/risultati-nuovi.png", dpi=170, facecolor="white")
