"""Piu' pezzi uguali nella foto, anche se si toccano o cambiano di numero: finestre grandi quanto un pezzo.

  python -m qc.multi macaroni2 candle            VisA (sviluppo)
  python -m qc.multi ad2:walnuts ad2:wallplugs   MVTec AD 2 (verifica, una volta sola)

Regole fissate su VisA:
  lato      = 1,16 x lato mediano dei pezzi interi e isolati nelle foto di riferimento (almeno 2, simili fra loro)
  finestre  = griglia che copre tutta la foto, passo al massimo 3/4 del lato
  confronto = blocco 9; per ogni patch il piu' vicino fra i riferimenti e le finestre NON sovrapposte della stessa foto
  foto      = finestra peggiore, media dell'1% di patch piu' anomale
"""
import argparse
import time

import numpy as np
import torch

from . import fewshot as fs
from .pieces import find_pieces, size_of

SIMILAR, MAX_SIDE, STRIDE, EDGE = 0.6, 0.5, 0.75, 0.01


def piece_side(paths):
    """Lato della finestra come quota del lato lungo, oppure None se le foto non mostrano piu' pezzi simili."""
    out = []
    for p in paths:
        w, h = size_of(p)
        for x0, y0, x1, y1 in find_pieces(p):
            s = max((x1 - x0) * w, (y1 - y0) * h) / max(w, h)
            if min(x0, y0) > EDGE and max(x1, y1) < 1 - EDGE and s <= MAX_SIDE:
                out.append(s)
    m = np.median(out) if out else 0
    alike = [s for s in out if min(s, m) / max(s, m) >= SIMILAR]
    return 1.16 * float(np.median(alike)) if len(alike) >= 2 * len(paths) and len(alike) >= 0.5 * len(out) else None


def grid(w, h, side):
    s = min(side * max(w, h), w, h)
    at = lambda n: np.linspace(0, n - s, int(np.ceil((n - s) / (STRIDE * s))) + 1) if n > s else np.zeros(1)
    return [(x, y, x + s, y + s) for y in at(h) for x in at(w)]


def apart(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def run(enc, cat, k, limit=None, seeds=(0, 1, 2), fast=False):
    root = fs.photo_root(cat)
    train, test = fs.official(cat)
    D = {c: v for c, v in fs.draws(cat, [k]).items() if c[1] in seeds}
    tag = "" if len(seeds) == 3 else "_s" + "".join(map(str, seeds))
    queries = train[:fs.N_CAL] + [t[0] for t in test]
    y = np.array([False] * fs.N_CAL + [t[1] for t in test])
    if limit:
        keep = np.linspace(0, len(queries) - 1, limit).astype(int)
        queries, y = [queries[i] for i in keep], y[keep]
    cells, sides, rows = [], [], []
    for cell, refs in D.items():
        side = piece_side([root / r for r in refs])
        print(f"{cat} {cell}: lato {side}", flush=True)
        if side is None:
            continue
        def look(p):
            im = fs.open_rgb(root / p)
            b = grid(*im.size, side)
            f = enc([v for q in b for v in fs.rotations(fs.cut(im, q))])[0]
            return b, f.unflatten(0, (len(b), 8))                       # finestre, 8, 1024, d
        bank = torch.cat([look(r)[1].flatten(0, 2) for r in refs])
        t, out = time.time(), []
        def score(b, f, near):
            ref = near(f[:, 0].flatten(0, 1), bank).view(len(b), -1)
            both = ref.clone()
            for j in range(len(b)):
                far = [m for m in range(len(b)) if apart(b[j], b[m])]
                if far:
                    both[j] = torch.minimum(ref[j], near(f[j, 0], f[far].flatten(0, 2)))
            return [x.topk(10, -1).values.mean(-1).max().item() for x in (ref, both)]
        for i, p in enumerate(queries):
            b, f = look(p)
            out.append(score(b, f, fs.nearest_fast if fast else fs.nearest))
            if fast and i < 3:                                          # stessi punteggi del calcolo esatto, altrimenti si ferma
                gap = np.abs(np.subtract(out[-1], score(b, f, fs.nearest))).max()
                print(f"  {cat} {cell} scarto dal calcolo esatto {gap:.1e}", flush=True)
                assert gap < 2e-4, gap
            if i in (4, 49) or i % 100 == 99:
                print(f"  {cat} {cell} {i + 1}/{len(queries)} {len(b)} finestre {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
        cells.append(cell), sides.append(side), rows.append(out)
        fs.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(fs.OUT / f"multi_{cat.replace(':', '_')}{tag}{'_prova' if limit else ''}.npz", score=np.array(rows), y=y, path=queries, cells=cells, side=sides,
                 names=["solo riferimenti", "con i vicini"])
        del bank


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--fast", action="store_true", help="vicino cercato in mezza precisione, distanza esatta")
    a = ap.parse_args()
    fs.BLOCKS = (9,)
    enc = fs.Encoder(fast=True)
    for cat in a.categories:
        run(enc, cat, a.shots, a.limit, tuple(a.seeds), a.fast)


if __name__ == "__main__":
    main()
