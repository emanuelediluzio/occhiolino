"""Pezzi separati: confronto con i riferimenti E con gli altri pezzi della stessa foto ("vicini di foto").

  python -m qc.peers macaroni2 macaroni1 candle

Se in una foto ci sono piu' pezzi uguali, quelli accanto sono riferimenti gratuiti: stessa luce, stesso lotto.
Salva, per ogni patch e ogni blocco, la distanza da ogni foto di riferimento e dai vicini, e la variabilita'
del punto buono a cui somiglia di piu' (quanto dista, a sua volta, dagli altri pezzi della sua foto).
"""
import argparse
import time

import numpy as np
import torch

from . import fewshot as fs
from .pieces import crops, piece_sides

BLOCKS = (6, 7, 8, 9, 10, 11, 12)


@torch.inference_mode()
def nearest_at(q, bank, chunk=65536):
    """Distanza dal piu' vicino e sua posizione nella banca."""
    q = q.float()
    best = torch.full((len(q),), -1.0, device=q.device)
    at = torch.zeros(len(q), dtype=torch.long, device=q.device)
    for i in range(0, len(bank), chunk):
        v, j = (q @ bank[i:i + chunk].float().T).max(1)
        up = v > best
        best, at = torch.where(up, v, best), torch.where(up, j + i, at)
    return (1 - best).clamp_min(0), at


def spread(views):
    """views (pezzi, rotazioni, patch, d): distanza di ogni patch dagli altri pezzi della stessa foto."""
    out = []
    for i in range(len(views)):
        others = torch.cat([views[j] for j in range(len(views)) if j != i]).flatten(0, 1)
        out.append(fs.nearest(views[i].flatten(0, 1), others))
    return torch.cat(out)


def run(enc, cat, shots, limit=None):
    root = fs.visa_root()
    train, test = fs.official(cat)
    refs = sorted({r for v in fs.draws(cat, shots).values() for r in v})
    queries = train[:fs.N_CAL] + [t[0] for t in test]
    y = np.array([False] * fs.N_CAL + [t[1] for t in test])
    if limit:
        keep = np.linspace(0, len(queries) - 1, limit).astype(int)
        queries, y = [queries[i] for i in keep], y[keep]
    side = 1.16 * max(x for r in refs for x in piece_sides(root / r))
    t, banks, spreads = time.time(), [], []
    look = lambda p: [v for b in crops(root / p, side) for v in fs.rotations(fs.cut(fs.open_rgb(root / p), b))]
    for r in refs:
        f = enc(look(r))                                                # blocchi, pezzi * 8, 1024, d
        f = f.unflatten(1, (-1, 8))
        banks.append(f.flatten(1, 3))
        spreads.append(torch.stack([spread(x) for x in f]))
    print(f"{cat}: {len(refs)} riferimenti, {time.time() - t:.0f}s", flush=True)
    t, dist, npieces = time.time(), [], []
    for i, p in enumerate(queries):
        v = look(p)
        npieces.append(len(v) // 8)
        if len(v) < 16:
            dist.append(None)
            continue
        f = enc(v).unflatten(1, (-1, 8))
        n, rows = f.shape[1], []
        for bank, sp in zip(banks, spreads):
            got = [nearest_at(f[b, :, 0].flatten(0, 1), bank[b]) for b in range(len(BLOCKS))]
            rows.append(torch.stack([torch.stack([d, sp[b][at]]) for b, (d, at) in enumerate(got)]))
        peer = torch.stack([torch.cat([fs.nearest(x[k, 0], torch.cat([x[:k], x[k + 1:]]).flatten(0, 2)) for k in range(n)]) for x in f])
        rows.append(torch.stack([peer, peer], 1))
        dist.append(torch.stack(rows).view(len(refs) + 1, len(BLOCKS), 2, n, -1).half().cpu().numpy())
        if i in (4, 49) or i % 100 == 99:
            print(f"  {cat} {i + 1}/{len(queries)} {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
    fs.OUT.mkdir(parents=True, exist_ok=True)
    a = np.empty(len(dist), dtype=object)
    a[:] = dist
    np.savez(fs.OUT / f"peers_{cat}{'_prova' if limit else ''}.npz", dist=a, npieces=npieces, y=y, refs=refs, path=queries, side=side, blocks=BLOCKS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    fs.BLOCKS = BLOCKS
    enc = fs.Encoder()
    for cat in a.categories:
        run(enc, cat, a.shots, a.limit)


if __name__ == "__main__":
    main()
