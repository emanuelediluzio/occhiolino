"""Sceglie sulla meta' "sviluppo" del test e conferma sull'altra meta' (foto alternate, dentro ogni classe).

  python -m qc.peers_report sviluppo        tutte le varianti, solo sulla prima meta'
  python -m qc.peers_report conferma "nome" una sola variante, sulla seconda meta'
"""
import argparse
import itertools

import numpy as np
from sklearn.metrics import roc_auc_score

from .fewshot import N_CAL, OUT, draws

CATS = ("macaroni2", "macaroni1", "candle")
LAYERS = {"b10": (10,), "b8": (8,), "b9": (9,), "b7-10": (7, 8, 9, 10), "b8-10": (8, 9, 10), "b6-12": (6, 7, 8, 9, 10, 11, 12), "b10+12": (10, 12)}
USE = ("riferimenti", "vicini", "minimo", "media geometrica")
NORM = ("semplice", "normalizzata")
TOP = (0.01, 0.003, 0.001)


def half(y):
    """0 = calibrazione, 1 = sviluppo, 2 = conferma."""
    h = np.zeros(len(y), int)
    for c in (False, True):
        ix = [i for i in range(N_CAL, len(y)) if y[i] == c]
        h[ix[::2]], h[ix[1::2]] = 1, 2
    return h


def scores(d, ix, layers, use, norm, tops, blocks):
    """d: (riferimenti + 1, blocchi, 2, pezzi, patch) -> punteggio della foto per ogni quota di patch."""
    b = [blocks.index(l) for l in layers]
    d = d[:, b].astype(np.float32)
    r, peer = d[ix], d[-1, :, 0]
    k = r[:, :, 0].argmin(0)[None]
    ref, sp = (np.take_along_axis(r[:, :, j], k, 0)[0] for j in (0, 1))
    if norm == "normalizzata":
        ref = ref / np.sqrt(sp + 0.02)
        peer = peer / np.sqrt(sp + 0.02)
    m = {"riferimenti": ref, "vicini": peer, "minimo": np.minimum(ref, peer), "media geometrica": np.sqrt(ref * peer)}[use].mean(0)
    s = np.sort(m, -1)[:, ::-1]
    return [s[:, :max(1, round(t * s.shape[1]))].mean(1).max() for t in tops]


def table(cat, shots, keep, variants):
    z = np.load(OUT / f"peers_{cat}.npz", allow_pickle=True)
    refs, blocks, y = list(z["refs"]), list(z["blocks"]), z["y"]
    h = half(y)
    n = max(set(z["npieces"].tolist()), key=z["npieces"].tolist().count)
    ids = [i for i in range(len(y)) if h[i] == keep]
    D = {i: z["dist"][i] for i in ids}
    out = {}
    for l, u, m in variants:
        for k in shots:
            v = []
            for cell, r in draws(cat, [k]).items():
                ix = [refs.index(x) for x in r]
                v.append([scores(D[i], ix, LAYERS[l], u, m, TOP, blocks) if D[i] is not None and D[i].shape[3] == n else [1e3] * len(TOP) for i in ids])
            v = np.array(v)
            for j, t in enumerate(TOP):
                out[(l, u, m, t, k)] = 100 * np.mean([roc_auc_score(y[ids], s[:, j]) for s in v])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sviluppo", "conferma"])
    ap.add_argument("variant", nargs="?", help="strati|uso|norma|quota")
    ap.add_argument("--cats", nargs="+", default=CATS)
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 4])
    a = ap.parse_args()
    if a.what == "conferma":
        l, u, m, t = a.variant.split("|")
        variants, only = [(l, u, m)], float(t)
    else:
        variants, only = list(itertools.product(LAYERS, USE, NORM)), None
    from concurrent.futures import ProcessPoolExecutor
    keep = 1 if a.what == "sviluppo" else 2
    with ProcessPoolExecutor(3) as p:
        T = dict(zip(a.cats, p.map(table, a.cats, itertools.repeat(a.shots), itertools.repeat(keep), itertools.repeat(variants))))
    names = [v for v in {k[:4]: 0 for k in T[a.cats[0]]} if only is None or v[3] == only]
    names.sort(key=lambda v: -np.mean([T[c][(*v, k)] for c in a.cats for k in a.shots]))
    print(f"{a.what}: AUROC medio di 3 estrazioni; colonne: " + "  ".join(f"{c} K={k}" for c in a.cats for k in a.shots) + "  | media")
    show = names if only else names[:14] + [n for n in names if n in {("b10", "riferimenti", "semplice", 0.01), ("b10", "minimo", "semplice", 0.01), ("b10+12", "riferimenti", "semplice", 0.01)}]
    for v in show:
        x = [T[c][(*v, k)] for c in a.cats for k in a.shots]
        print("  " + "  ".join(f"{q:5.1f}" for q in x) + f"  | {np.mean(x):5.2f}  " + "|".join(map(str, v)))


if __name__ == "__main__":
    main()
