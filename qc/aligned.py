"""Pezzi rigidi (schede): raddrizza la foto sul primo riferimento e confronta ogni zona solo con la stessa zona.

  python -m qc.aligned pcb1 pcb2 --shots 4 [--limit 12]

L'allineamento (SIFT + omografia) annulla anche le rotazioni: in VisA molte schede difettose sono girate di 180 gradi,
e un confronto per posizione senza raddrizzare premierebbe l'orientamento invece del difetto.
Salva per ogni foto il punteggio (media delle patch peggiori) per gruppo di blocchi, raggio in patch e quota di patch.
"""
import argparse
import itertools
import time

import cv2
import numpy as np
import torch

from . import fewshot as fs
from .pieces import find_pieces

BLOCKS = (6, 7, 8, 9, 10, 11, 12)                                       # per DINOv3-L: il doppio
GROUPS = ((6,), (7,), (8,), (9,), (10,), (11,), (12,), (8, 9, 10), (9, 10, 11), (10, 12), (6, 7, 8, 9, 10, 11, 12))
TOP = (0.0005, 0.001, 0.003, 0.01, 0.03)
RADII = (0, 1, 2, 4, 8, None)                                           # None = tutta la foto
LONG, MARGIN, MIN_INLIERS, RIGID = 1280, 0.06, 25, 50


def sift(im):
    g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    k, d = cv2.SIFT_create(6000, contrastThreshold=0.02).detectAndCompute(g, None)
    return np.float32([p.pt for p in k]), d


def homography(a, b):
    """Omografia che porta i punti di a su b, con il numero di corrispondenze coerenti e la rotazione in gradi."""
    if a[1] is None or b[1] is None or min(len(a[0]), len(b[0])) < 8:
        return None, 0, 0.0
    m = [x[0] for x in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(m) < 8:
        return None, 0, 0.0
    p, q = a[0][[x.queryIdx for x in m]], b[0][[x.trainIdx for x in m]]
    S, ok = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=12, maxIters=5000)
    if S is None or ok.sum() < 8:
        return None, 0, 0.0
    ok = ok.ravel() > 0
    H, ok2 = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 5)
    return H, int(ok2.sum()) if H is not None else 0, float(np.degrees(np.arctan2(S[1, 0], S[0, 0])))


def rigid(refs, cal, keys):
    """Pezzo rigido se le foto buone si sovrappongono: mediana delle corrispondenze coerenti fra le coppie di riferimenti
    (con un solo riferimento: fra lui e le foto di calibrazione) almeno RIGID."""
    pairs = list(itertools.combinations(refs, 2)) or [(c, refs[0]) for c in cal]
    return float(np.median([homography(keys[a], keys[b])[1] for a, b in pairs]))


def frame(path):
    """Riquadro del pezzo nel riferimento modello e trasformazione che lo porta a LONG pixel, multipli di 16."""
    w, h = fs.open_rgb(path).size
    b = np.array(find_pieces(path) or [(0, 0, 1, 1)])
    x0, y0, x1, y1 = (b[:, :2].min(0) * (w, h)).tolist() + (b[:, 2:].max(0) * (w, h)).tolist()
    m = MARGIN * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, w), min(y1 + m, h)
    s = LONG / max(x1 - x0, y1 - y0)
    size = tuple(max(16, round(v * s / 16) * 16) for v in (x1 - x0, y1 - y0))
    return np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1.0]]), size


def local(q, refs, shape):
    """q (n, d), refs (k, n, d): minima distanza coseno entro ogni raggio -> (raggi, n)."""
    h, w = shape
    yx = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"), -1).view(-1, 2).to(q.device)
    cheb = (yx[:, None] - yx[None]).abs().amax(-1)
    sim = torch.stack([q.float() @ r.float().T for r in refs]).amax(0)
    return torch.stack([1 - (sim if r is None else sim.masked_fill(cheb > r, -1)).amax(1) for r in RADII])


def summary(d):
    """d (blocchi, raggi, n) -> (gruppi, raggi, quote)."""
    m = torch.stack([d[[BLOCKS.index(b) for b in g]].mean(0) for g in GROUPS]).sort(-1, descending=True).values
    return torch.stack([m[..., :max(1, round(t * m.shape[-1]))].mean(-1) for t in TOP], -1).cpu().numpy()


@torch.inference_mode()
def run(enc, cat, shots, limit=None, name="aligned"):
    root = fs.photo_root(cat)
    train, test = fs.official(cat)
    queries = train[:fs.N_CAL] + [t[0] for t in test]
    y = np.array([False] * fs.N_CAL + [t[1] for t in test])
    if limit:
        keep = np.linspace(0, len(queries) - 1, limit).astype(int)
        queries, y = [queries[i] for i in keep], y[keep]
    D = fs.draws(cat, shots)
    keys = {p: sift(fs.open_rgb(root / p)) for p in {r for v in D.values() for r in v} | set(queries)}
    dist, inl, rot, shapes, done = [], [], [], [], []
    for cell, refs in D.items():
        m = rigid(refs, [p for p in train[:fs.N_CAL] if p in keys], keys)
        print(f"{cat} {cell}: corrispondenze {m:.0f}, {'rigido' if m >= RIGID else 'non attiva'}", flush=True)
        if m < RIGID:
            continue
        T, size = frame(root / refs[0])
        def warped(p):
            H, n, a = (np.eye(3), 9999, 0.0) if p == refs[0] else homography(keys[p], keys[refs[0]])
            return (None if H is None or n < MIN_INLIERS else cv2.warpPerspective(np.asarray(fs.open_rgb(root / p)), T @ H, size, flags=cv2.INTER_AREA if T[0, 0] < 1 else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101)), n, a
        ok = [(v, n) for v, n, _ in map(warped, refs) if v is not None]
        bank, shape = torch.cat([enc([v]) for v, _ in ok], 1), (size[1] // 16, size[0] // 16)
        print(f"{cat} {cell}: {len(ok)}/{len(refs)} riferimenti allineati {[n for _, n in ok]}, griglia {shape}", flush=True)
        t, D_, I_, R_ = time.time(), [], [], []
        for i, p in enumerate(queries):
            v, n, a = warped(p)
            I_.append(n), R_.append(a)
            D_.append(np.full((len(GROUPS), len(RADII), len(TOP)), np.nan, np.float32) if v is None else
                      summary(torch.stack([local(f[0], b, shape) for f, b in zip(enc([v]), bank)])))
            if i in (4, 49) or i % 100 == 99:
                print(f"  {i + 1}/{len(queries)} {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
        dist.append(np.stack(D_)), inl.append(I_), rot.append(R_), shapes.append(shape), done.append(cell)
        fs.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(fs.OUT / f"{name}_{cat.replace(':', '_')}{'_prova' if limit else ''}.npz", score=np.stack(dist), inliers=inl, rotation=rot, shape=shapes, y=y, path=queries,
                 cells=done, groups=[str(g) for g in GROUPS], top=TOP, radii=[-1 if r is None else r for r in RADII])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int, default=[4])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--large", action="store_true", help="DINOv3-L")
    a = ap.parse_args()
    fs.BLOCKS = tuple(2 * b for b in BLOCKS) if a.large else BLOCKS
    if a.large:
        fs.BACKBONE = "vit_large_patch16_dinov3.lvd1689m"
    enc = fs.Encoder(fast=True)
    for cat in a.categories:
        run(enc, cat, a.shots, a.limit, "alignedL" if a.large else "aligned")


if __name__ == "__main__":
    main()
