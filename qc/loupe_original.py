"""LoupeAD con il codice originale degli autori (commit 07a9064) e le impostazioni del loro benchmark.

  python -m qc.loupe_original macaroni2 ad2:walnuts --shots 1 2 4

Salva il punteggio di ogni foto, per ogni estrazione, in cache/fewshot/original_<prodotto>.npz.
"""
import argparse
import sys
import time

import numpy as np

from . import fewshot as fs
from .data import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int, default=[4])
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "external/LoupeAD"))
    from loupead.backbone import DINOv3Backbone
    from loupead.detector import LoupeADDetector
    enc = DINOv3Backbone(timm_name="vit_base_patch16_dinov3.lvd1689m", precision="fp32")
    for cat in a.categories:
        root = fs.photo_root(cat)
        train, test = fs.official(cat)
        D = fs.draws(cat, a.shots)
        refs = sorted({r for v in D.values() for r in v})
        det = LoupeADDetector(enc, mode="foveated", rotation="opencv_reflect", batch_size=16)
        det.fit_episodes([root / r for r in refs], [[refs.index(r) for r in v] for v in D.values()])
        queries = train[:fs.N_CAL] + [t[0] for t in test]
        t, rows = time.time(), []
        for i, q in enumerate(queries):
            rows.append([p.image_score for p in det.predict_episodes(root / q, return_map=False)])
            if i % 50 == 4:
                print(f"{cat} {i + 1}/{len(queries)} {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
        fs.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(fs.OUT / f"original_{cat.replace(':', '_')}.npz", score=np.array(rows).T, cells=list(D), path=queries,
                 y=np.array([False] * fs.N_CAL + [x[1] for x in test]), refs=np.array([" ".join(v) for v in D.values()]))
        del det


if __name__ == "__main__":
    main()
