"""Salva in results/figure_peers.npz i ritagli e le mappe di distanza di una foto, per la figura del metodo.

  python -m paper.export_peers macaroni2 050     numeri dei file difettosi
"""
import sys

import numpy as np

from qc import fewshot as fs
from qc.data import ROOT
from qc.peers_report import scores
from qc.pieces import crops

cat, names = sys.argv[1], sys.argv[2:]
p = np.load(fs.OUT / f"peers_{cat}.npz", allow_pickle=True)
ix = [list(p["refs"]).index(r) for r in fs.draws(cat, [4])[(4, 0)]]
b, root, out = list(p["blocks"]).index(9), fs.photo_root(cat), {}
n0 = np.bincount(p["npieces"]).argmax()
cal = [d for d in p["dist"][:fs.N_CAL] if d is not None and d.shape[3] == n0]
out["thresholds"] = [np.quantile([scores(d, ix, (9,), u, "semplice", [0.01], list(p["blocks"]))[0] for d in cal], 0.95) for u in ("riferimenti", "minimo")]
for n in names:
    i = next(i for i, q in enumerate(p["path"]) if q.endswith(f"Anomaly/{n}.JPG"))
    d = p["dist"][i][:, b, 0].astype(np.float32)                        # riferimenti + vicini, pezzi, patch
    im = fs.open_rgb(root / p["path"][i])
    out[f"{n}_crops"] = np.stack([np.asarray(fs.cut(im, q).resize((320, 320))) for q in crops(root / p["path"][i], float(p["side"]))])
    out[f"{n}_photo"] = np.asarray(im.resize((640, round(640 * im.height / im.width))))
    g = int(d.shape[-1] ** 0.5)
    out[f"{n}_refs"], out[f"{n}_peers"] = d[ix].min(0).reshape(-1, g, g), d[-1].reshape(-1, g, g)
np.savez_compressed(ROOT / "results/figure_peers.npz", **out)
