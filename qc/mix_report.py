"""Pezzi vicini e LoupeAD insieme (media geometrica). Scelta sulla meta' di sviluppo, conferma sull'altra.

  python -m qc.mix_report sviluppo|conferma
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from .fewshot import OUT, draws
from .peers_report import half, scores


def parts(cat, k):
    """{seme: {nome: punteggi}} ed etichette. 'ritagli' = un ritaglio per pezzo; 'finestre' = griglia."""
    p, l, m = np.load(OUT / f"peers_{cat}.npz", allow_pickle=True), np.load(OUT / f"loupe_{cat}.npz"), np.load(OUT / f"multi_{cat}.npz")
    refs, blocks, n = list(p["refs"]), list(p["blocks"]), np.bincount(p["npieces"]).argmax()
    cells = [tuple(c) for c in l["cells"]]
    out = {}
    for (kk, s), r in draws(cat, [k]).items():
        ix = [refs.index(x) for x in r]
        crop = np.array([scores(d, ix, (9,), "minimo", "semplice", [0.01], blocks)[0] if d is not None and d.shape[3] == n else np.inf for d in p["dist"]])
        v = {"LoupeAD": l["parts"][:, cells.index((k, s)), 4], "ritagli": crop}
        if k == 4:
            v["finestre"] = m["score"][[tuple(c) for c in m["cells"]].index((k, s))][:, 1]
        for a in [x for x in v if x != "LoupeAD"]:
            v[f"{a} x LoupeAD"] = np.sqrt(v[a] * v["LoupeAD"])
        out[s] = {a: np.where(np.isinf(x), 1e3, x) for a, x in v.items()}
    return out, l["y"]


def main():
    keep = {"sviluppo": 1, "conferma": 2, "tutto": 0}[sys.argv[1]]
    for k in (1, 2, 4):
        T = {}
        for cat in ("macaroni2", "macaroni1", "candle"):
            S, y = parts(cat, k)
            i = half(y) == keep if keep else half(y) > 0
            for n in S[0]:
                T.setdefault(n, []).append(100 * np.mean([roc_auc_score(y[i], S[s][n][i]) for s in S]))
        print(f"{sys.argv[1]} K={k}   macaroni2 macaroni1 candle media")
        for n, v in T.items():
            print(f"  {n:20s}" + "  ".join(f"{x:5.1f}" for x in v) + f"   {np.mean(v):.2f}")


if __name__ == "__main__":
    main()
