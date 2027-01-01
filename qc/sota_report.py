"""Confronto sui 12 prodotti VisA: LoupeAD rifatto da noi, e con i pezzi vicini dove la regola si attiva.

  python -m qc.sota_report
"""
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import ROOT
from .fewshot import N_CAL, OUT, draws
from .fewshot_report import PUBLISHED4


def measures(s, y):
    """AUROC, AP, difettosi persi e buoni scartati con la soglia al 95% delle 20 foto di calibrazione."""
    q, t, l = np.quantile(s[:N_CAL], 0.95), s[N_CAL:], y[N_CAL:]
    return [100 * x for x in (roc_auc_score(l, t), average_precision_score(l, t), (t[l] <= q).mean(), (t[~l] > q).mean())]


def main():
    out = {}
    for cat in json.load(open(ROOT / "benchmarks/visa_loupead_draws.json"))["classes"]:
        z = np.load(OUT / f"loupe_{cat}.npz")
        L = {tuple(c): z["parts"][:, i, 4] for i, c in enumerate(z["cells"])}
        out[cat] = {"LoupeAD": {f"{k},{s}": measures(v, z["y"]) for (k, s), v in L.items()}}
        f = OUT / f"multi_{cat}.npz"
        if f.exists():
            m = np.load(f)
            assert list(m["path"]) == list(z["path"]), cat
            for j, name in enumerate(("finestre", "finestre e vicini")):
                out[cat][name] = {f"{k},{s}": measures(m["score"][i][:, j], m["y"]) for i, (k, s) in enumerate(m["cells"])}
    json.dump(out, open(ROOT / "results/sota_visa.json", "w"), indent=1)
    mean = lambda d, k: np.mean([v for c, v in d.items() if c.startswith(f"{k},")], 0)
    print("LoupeAD rifatto, AUROC medio:", {k: round(np.mean([mean(o["LoupeAD"], k)[0] for o in out.values()]), 2) for k in (1, 2, 4, 8)})
    print(f"{'4 foto':12s} pubbl. rifatto finestre vicini")
    for c, o in out.items():
        print(f"{c:12s} {PUBLISHED4[c]:5.1f}  " + "  ".join(f"{mean(o[n], 4)[0]:5.1f}" for n in o))
    for n in ("LoupeAD", "finestre", "finestre e vicini"):
        full = np.array([mean(o.get(n, o["LoupeAD"]), 4) for o in out.values()])
        per = [np.mean([o.get(n, o["LoupeAD"])[f"4,{s}"][0] for o in out.values()]) for s in range(3)]
        print(f"{n:18s} AUROC {full[:, 0].mean():.2f} ±{np.std(per, ddof=1):.2f}  AP {full[:, 1].mean():.2f}  persi {full[:, 2].mean():.1f}  scartati {full[:, 3].mean():.1f}")


if __name__ == "__main__":
    main()
