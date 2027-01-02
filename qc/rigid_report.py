"""Confronto per posizione contro LoupeAD, con la variante fissata in docs/verifica-mvtec.md.

  python -m qc.rigid_report visa|realiad      scrive results/rigid_visa.json o results/rigid_realiad.json
"""
import json
import sys

import numpy as np

from .aligned_report import fill
from .data import ROOT
from .fewshot import OUT
from .sota_report import measures

GROUP, RADIUS, TOP = "(10,)", 4, 0.01
CATS = {"visa": ["pcb1", "pcb2", "pcb3", "pcb4"],
        "realiad": [f"ri:{c}" for c in ("audiojack", "pcb", "phone_battery", "sim_card_set", "switch", "toy", "usb", "usb_adaptor")]}


def final(cat):
    """{cella: (attiva, LoupeAD, solo allineato, finale, rotazioni)} ed etichette; prime 20 foto = calibrazione."""
    f = cat.replace(":", "_")
    o = np.load(OUT / f"original_{f}.npz")
    a = np.load(OUT / f"aligned_{f}.npz")
    assert list(a["path"]) == list(o["path"]), cat
    at = {tuple(c): i for i, c in enumerate(a["cells"].tolist())}
    ix = (slice(None), [str(g) for g in a["groups"]].index(GROUP), a["radii"].tolist().index(RADIUS), a["top"].tolist().index(TOP))
    out = {}
    for c, l in zip(map(tuple, o["cells"].tolist()), o["score"]):
        if c in at:
            s, l = fill(a["score"][at[c]][ix], l)
            out[c] = (True, l, s, np.sqrt(s * l), a["rotation"][at[c]])
        else:
            out[c] = (False, l, l, l, None)
    return out, o["y"]


def main():
    what, out = sys.argv[1], {}
    for cat in CATS[what]:
        cells, y = final(cat)
        out[cat.removeprefix("ri:")] = {f"{k},{s}": {"active": v[0], "LoupeAD": measures(v[1], y), "aligned": measures(v[2], y), "final": measures(v[3], y)}
                                        for (k, s), v in cells.items()}
    json.dump(out, open(ROOT / f"results/rigid_{what}.json", "w"), indent=1)
    for k in sorted({c.split(",")[0] for o in out.values() for c in o}):
        get = lambda c, m, q: np.array([out[c][f"{k},{s}"][m][q] for s in range(3)])
        print(f"\n{what}, {k} foto: AUROC LoupeAD | solo allineato | finale; persi e scartati LoupeAD -> finale")
        for c in out:
            print(f"  {c:15s} attiva {sum(out[c][f'{k},{s}']['active'] for s in range(3))}/3  " + "  ".join(f"{get(c, m, 0).mean():5.1f}" for m in ("LoupeAD", "aligned", "final"))
                  + f"   guadagni {np.round(get(c, 'final', 0) - get(c, 'LoupeAD', 0), 1).tolist()}   persi {get(c, 'LoupeAD', 2).mean():.1f} -> {get(c, 'final', 2).mean():.1f}   scartati {get(c, 'LoupeAD', 3).mean():.1f} -> {get(c, 'final', 3).mean():.1f}")
        M = {m: np.mean([[get(c, m, q) for q in range(4)] for c in out], 0) for m in ("LoupeAD", "aligned", "final")}
        for m, v in M.items():
            print(f"  media {m:8s} AUROC {v[0].mean():.2f} ±{v[0].std(ddof=1):.2f}  AP {v[1].mean():.2f}  persi {v[2].mean():.1f}  scartati {v[3].mean():.1f}")


if __name__ == "__main__":
    main()
