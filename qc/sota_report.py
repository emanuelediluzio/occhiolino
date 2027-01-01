"""Confronto finale con LoupeAD (codice originale) a parita' di foto: VisA (12 prodotti) e MVTec AD 2 (8 prodotti).

  python -m qc.sota_report visa|ad2      scrive results/sota_visa.json o results/sota_ad2.json

Metodo: radice(pezzi vicini x LoupeAD) dove la regola trova piu' pezzi uguali, altrimenti LoupeAD.
Su VisA i pezzi sono ritagliati uno a uno se il loro numero e' costante, altrimenti finestre (qc.multi).
"""
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import ROOT
from .fewshot import N_CAL, OUT, draws
from .peers_report import scores

NAMES = ("LoupeAD", "pieces, references only", "pieces with peers", "final")


def measures(s, y):
    """AUROC, AP, difettosi persi e buoni scartati; soglia al 95% delle foto di calibrazione con il numero giusto di pezzi."""
    c = s[:N_CAL]
    q, t, l = np.quantile(c[np.isfinite(c)], 0.95), np.where(np.isfinite(s[N_CAL:]), s[N_CAL:], 1e9), y[N_CAL:]
    return [100 * float(x) for x in (roc_auc_score(l, t), average_precision_score(l, t), (t[l] <= q).mean(), (t[~l] > q).mean())]


def crops(cat, cells):
    """Un ritaglio per pezzo: {cella: (solo riferimenti, con i vicini)}; numero di pezzi diverso = infinito."""
    p = np.load(OUT / f"peers_{cat}.npz", allow_pickle=True)
    refs, blocks, n, dist = list(p["refs"]), list(p["blocks"]), np.bincount(p["npieces"]).argmax(), p["dist"]
    out = {}
    for cell, r in draws(cat, [c[0] for c in cells]).items():
        ix = [refs.index(x) for x in r]
        one = lambda d, use: scores(d, ix, (9,), use, "semplice", [0.01], blocks)[0] if d is not None and d.shape[3] == n else np.inf
        out[cell] = tuple(np.array([one(d, u) for d in dist]) for u in ("riferimenti", "minimo"))
    return out, list(p["path"])


def grids(cat):
    f = OUT / f"multi_{cat.replace(':', '_')}.npz"
    if not f.exists():
        return {}, None
    m = np.load(f)
    return {tuple(map(int, c)): (m["score"][i][:, 0], m["score"][i][:, 1]) for i, c in enumerate(m["cells"])}, list(m["path"])


def main():
    what, out = sys.argv[1], {}
    cats = list(json.load(open(ROOT / "benchmarks/visa_loupead_draws.json"))["classes"]) if what == "visa" else [
        f"ad2:{c}" for c in ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")]
    for cat in cats:
        z = np.load(OUT / f"original_{cat.replace(':', '_')}.npz")
        y, L = z["y"], {tuple(map(int, c)): z["score"][i] for i, c in enumerate(z["cells"])}
        P, path = crops(cat, L) if (OUT / f"peers_{cat}.npz").exists() else grids(cat)
        assert path is None or path == list(z["path"]), cat
        o = out[cat.removeprefix("ad2:")] = {}
        for cell, l in L.items():
            ref, both = P.get(cell, (l, l))
            v = (l, ref, both, np.sqrt(both * l) if cell in P else l)
            o[f"{cell[0]},{cell[1]}"] = {"active": cell in P, **{n: measures(x, y) for n, x in zip(NAMES, v)}}
    json.dump(out, open(ROOT / f"results/sota_{what}.json", "w"), indent=1)
    for k in sorted({c.split(",")[0] for o in out.values() for c in o}):
        print(f"\n{what}, {k} foto: AUROC medio delle estrazioni   " + " | ".join(NAMES))
        act = []
        for c, o in out.items():
            cells = [v for e, v in o.items() if e.startswith(k + ",")]
            n = sum(v["active"] for v in cells)
            act += [c] if n else []
            print(f"  {c:12s} attiva {n}/{len(cells)}  " + "  ".join(f"{np.mean([v[m][0] for v in cells]):5.1f}" for m in NAMES))
        for label, cs in (("tutti", list(out)), ("dove attiva", act)):
            for m in NAMES:
                a = np.array([[out[c][f"{k},{s}"][m] for s in range(3)] for c in cs])           # prodotti, estrazioni, misure
                print(f"  {label:12s}{m:26s} AUROC {a[..., 0].mean():.2f} ±{a[..., 0].mean(0).std(ddof=1):.2f}  AP {a[..., 1].mean():.2f}  persi {a[..., 2].mean():.1f}  scartati {a[..., 3].mean():.1f}")


if __name__ == "__main__":
    main()
