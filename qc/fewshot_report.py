"""Mette insieme i punteggi salvati da qc.fewshot: AUROC, difettosi persi e buoni scartati per (K, seme).

Regole fissate prima di guardare il test:
  pezzo  = radice(b10 * b12), con b = media dell'1% di patch piu' anomale del ritaglio
  foto   = pezzo peggiore; numero di pezzi diverso dai riferimenti -> NOK
  soglia = 95-esimo percentile delle 20 foto buone di calibrazione, come LoupeAD
"""
import argparse

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import ROOT
from .fewshot import N_CAL, OUT, draws

WRONG = 1e3
PUBLISHED4 = {"candle": 96.5, "capsules": 99.4, "cashew": 97.8, "chewinggum": 98.9, "fryum": 98.7, "pipe_fryum": 99.3,
              "macaroni1": 96.4, "macaroni2": 88.8, "pcb1": 94.1, "pcb2": 93.8, "pcb3": 97.1, "pcb4": 98.7}


def top(a, share=0.01):
    k = max(1, round(share * a.shape[-1]))
    return np.partition(a.astype(np.float64), -k, -1)[..., -k:].mean(-1)


def piece_scores(cat, shots):
    """{(K, seme): punteggi delle foto} e varianti con un solo blocco."""
    z = np.load(OUT / f"pieces_{cat}.npz", allow_pickle=True)
    refs, n = list(z["refs"]), int(z["n"])
    out = {}
    for cell, r in draws(cat, shots).items():
        ix = [refs.index(x) for x in r]
        v = {"pezzi": [], "pezzi b10": [], "pezzi b12": []}
        for d in z["dist"]:
            if d is None or d.shape[2] != n:
                for x in v.values():
                    x.append(WRONG)
                continue
            b10, b12 = top(d[ix].min(0))
            v["pezzi"].append(np.sqrt(b10 * b12).max()), v["pezzi b10"].append(b10.max()), v["pezzi b12"].append(b12.max())
        out[cell] = {k: np.array(x) for k, x in v.items()}
    return out, z["y"], int((z["npieces"][~z["y"]] != n).sum()), int((z["npieces"][z["y"]] != n).sum())


def metrics(s, y):
    cal, t, l = s[:N_CAL], s[N_CAL:], y[N_CAL:]
    q = np.quantile(cal, 0.95)
    return np.array([roc_auc_score(l, t), average_precision_score(l, t), (t[l] <= q).mean(), (t[~l] > q).mean()]) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4])
    a = ap.parse_args()
    for cat in a.categories:
        S, y, bad_good, bad_def = piece_scores(cat, a.shots)
        lp = OUT / f"loupe_{cat}.npz"
        if lp.exists():
            z = np.load(lp)
            for i, c in enumerate(map(tuple, z["cells"])):
                if c in S:
                    S[c]["LoupeAD (rifatto)"] = z["parts"][:, i, 4]
                    S[c]["insieme"] = np.where(S[c]["pezzi"] == WRONG, WRONG, np.sqrt(S[c]["pezzi"] * z["parts"][:, i, 4]))
        print(f"\n{cat}: conteggio errato su {bad_good} buone e {bad_def} difettose; LoupeAD pubblicato, 4 foto: {PUBLISHED4[cat]}")
        for k in a.shots:
            for name in next(iter(S.values())):
                m = np.array([metrics(S[c][name], y) for c in S if c[0] == k])
                print(f"  K={k} {name:18s} AUROC {m[:, 0].mean():5.1f} ±{m[:, 0].std(ddof=1):.1f}  AP {m[:, 1].mean():5.1f}  persi {m[:, 2].mean():5.1f}  scartati {m[:, 3].mean():5.1f}")


if __name__ == "__main__":
    main()
