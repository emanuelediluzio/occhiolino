"""Confronto per posizione sulle schede: sceglie sulla meta' di sviluppo, conferma sull'altra.

  python -m qc.aligned_report sviluppo
  python -m qc.aligned_report conferma "aligned|(9,)|2|0.003|mix"

mix = radice(allineato x LoupeAD originale). Dove l'allineamento fallisce vale LoupeAD, riportato alla stessa scala con le
foto di calibrazione. Stampa anche l'AUROC fra le sole foto con lo stesso orientamento, per escludere l'effetto rotazione.
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from .fewshot import N_CAL, OUT
from .peers_report import half

CATS = ("pcb1", "pcb2", "pcb3", "pcb4")


def load(name, cat):
    """{cella: (punteggi [foto, gruppi, raggi, quote], LoupeAD, rotazione)}, y, nomi delle varianti."""
    f = OUT / f"{name}_{cat}.npz"
    if not f.exists():
        return None
    z, o = np.load(f), np.load(OUT / f"original_{cat}.npz")
    assert list(z["path"]) == list(o["path"])
    L = {tuple(c): s for c, s in zip(o["cells"].tolist(), o["score"])}
    return {tuple(c): (z["score"][i], L[tuple(c)], z["rotation"][i]) for i, c in enumerate(z["cells"].tolist())}, z["y"], [str(g) for g in z["groups"]], z["radii"].tolist(), z["top"].tolist()


def fill(s, l):
    """Punteggio diviso per la mediana di calibrazione; dove manca, quello di LoupeAD."""
    l = l / np.median(l[:N_CAL])
    s = s / np.nanmedian(s[:N_CAL], 0)
    return np.where(np.isfinite(s), s, l.reshape(-1, *[1] * (s.ndim - 1))), l


def auc(y, s):
    """AUROC per colonna."""
    from scipy.stats import rankdata
    r, n = rankdata(s, axis=0), y.sum()
    return 100 * (r[y].sum(0) - n * (n + 1) / 2) / (n * (~y).sum())


def main():
    dev, want = sys.argv[1] == "sviluppo", sys.argv[2] if len(sys.argv) > 2 else None
    keep, res, base = 1 if dev else 2, {}, {}
    for name in ("aligned", "alignedL"):
        for c in CATS:
            got = load(name, c)
            if got is None:
                continue
            cells, y, G, R, T = got
            ix = half(y) == keep
            for (k, s), (a, l, rot) in cells.items():
                a, l = fill(a, l)
                base.setdefault((c, k), {})[s] = auc(y[ix], l[ix])
                for kind, v in (("solo", a), ("mix", np.sqrt(a * l[:, None, None, None]))):
                    A = auc(y[ix], v[ix])
                    for i, g in enumerate(G):
                        for j, r in enumerate(R):
                            for t, q in enumerate(T):
                                res.setdefault((name, g, r, q, kind), {}).setdefault((c, k), []).append(A[i, j, t])
                if want and name == want.split("|")[0]:
                    n, g, r, q, kind = want.split("|")
                    v = a[:, G.index(g), R.index(int(r)), T.index(float(q))]
                    v = np.sqrt(v * l) if kind == "mix" else v
                    flip = np.abs(rot) > 90
                    line = [f"{('girate' if f else 'dritte')} {y[m].sum()}/{(~y[m]).sum()} {roc_auc_score(y[m], v[m]) * 100:.1f} (LoupeAD {roc_auc_score(y[m], l[m]) * 100:.1f})"
                            for f in (False, True) for m in [ix & (flip == f)] if 4 < y[m].sum() and (~y[m]).sum() > 4]
                    print(f"  {c} K={k} s={s}: solo girando {roc_auc_score(y[ix], flip[ix]) * 100:.1f}; " + "; ".join(line))
    cols = sorted({x for v in res.values() for x in v}, key=lambda x: (x[1], x[0]))
    pr = lambda f: "  ".join(f"{f(x):5.1f}" for x in cols) + "  | " + "  ".join(f"K={k} {np.mean([f(x) for x in cols if x[1] == k]):.2f}" for k in sorted({x[1] for x in cols}))
    print(sys.argv[1], "colonne:", "  ".join(f"{c}/{k}" for c, k in cols))
    print("  " + pr(lambda x: np.mean(list(base[x].values()))) + "   LoupeAD")
    full = {n: v for n, v in res.items() if len(v) == len(cols)}
    score = lambda n: np.mean([np.mean(v) for v in full[n].values()])
    names = ["|".join(map(str, n)) for n in full]
    for n in sorted(full, key=score, reverse=True)[:16] if dev else [n for n, t in zip(full, names) if t == want]:
        print("  " + pr(lambda x: np.mean(full[n][x])) + "   " + "|".join(map(str, n)))
    if dev:
        for i, lab in enumerate(("modello", "blocchi", "raggio", "quota", "tipo")):
            print(" ", lab, {str(o): round(max(score(n) for n in full if n[i] == o), 2) for o in dict.fromkeys(n[i] for n in full)})


if __name__ == "__main__":
    main()
