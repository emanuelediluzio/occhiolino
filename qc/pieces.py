"""Trova i pezzi ben separati su uno sfondo uniforme, per ingrandirli uno a uno."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

SMALL = 375  # lato lungo su cui si cercano i pezzi


def otsu(v):
    hist, edges = np.histogram(v, 256)
    mid, w = (edges[1:] + edges[:-1]) / 2, np.cumsum(hist)
    m = np.cumsum(hist * mid)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return mid[np.nanargmax(np.where(np.isfinite(between), between, np.nan))]


def find_pieces(path, min_area=0.004):
    """Riquadri (x0, y0, x1, y1), da 0 a 1, dei pezzi. Le ombre contano come sfondo."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((SMALL, SMALL))
    a = ndimage.gaussian_filter(np.asarray(im, np.float32) / 255, (1, 1, 0))
    b = 6
    edge = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    bg = np.median(edge, 0)
    chroma = lambda x: x / (x.sum(-1, keepdims=True) + 0.15)
    d = 1.5 * np.abs(chroma(a) - chroma(bg)).sum(-1) + np.clip(a.mean(-1) - bg.mean(), 0, None)
    if d.max() < 0.05:  # solo sfondo
        return []
    fg = ndimage.binary_fill_holes(ndimage.binary_closing(d > otsu(d), iterations=2))
    lab, n = ndimage.label(fg)
    h, w = fg.shape
    out = []
    for i, (r, c) in enumerate(ndimage.find_objects(lab), 1):
        if (lab[r, c] == i).sum() >= min_area * h * w:
            out.append((c.start / w, r.start / h, c.stop / w, r.stop / h))
    return out


GRID = (32, 32)  # patch per ogni pezzo ingrandito


def size_of(path):
    return ImageOps.exif_transpose(Image.open(path)).size


def piece_sides(path):
    w, h = size_of(path)
    return [max((x1 - x0) * w, (y1 - y0) * h) / max(w, h) for x0, y0, x1, y1 in find_pieces(path)]


def zoom_side(good, max_side=0.5, agree=0.95):
    """(lato del ritaglio come quota del lato lungo, numero di pezzi); lato None se non conviene ingrandire.

    Conviene se quasi tutte le foto buone hanno lo stesso numero di pezzi (almeno 2) e i pezzi sono piccoli.
    """
    sides = [piece_sides(p) for p in good]
    counts = [len(s) for s in sides]
    n = max(set(counts), key=counts.count)
    if n < 2 or n > 12 or counts.count(n) < agree * len(counts) or np.median([max(s, default=0) for s in sides]) > max_side:
        return None, n
    return float(1.16 * np.percentile([x for s in sides for x in s], 98)), n


def crops(path, side):
    """Un ritaglio quadrato in pixel per pezzo, tutti alla stessa scala salvo pezzi piu' grandi del previsto."""
    w, h = size_of(path)
    out = []
    for x0, y0, x1, y1 in find_pieces(path):
        s = min(max(side * max(w, h), 1.16 * (x1 - x0) * w, 1.16 * (y1 - y0) * h), w, h)
        x = min(max((x0 + x1) / 2 * w - s / 2, 0), w - s)
        y = min(max((y0 + y1) / 2 * h - s / 2, 0), h - s)
        out.append((x, y, x + s, y + s))
    return out


def crop_items(items, side):
    """Da foto a pezzi: (foto, maschera se il difetto cade nel pezzo, riquadro) e indice della foto."""
    out, owner = [], []
    for i, (p, m) in enumerate(items):
        a = np.asarray(Image.open(m)) > 0 if m else None
        for b in crops(p, side):
            x0, y0, x1, y1 = map(int, b)
            out.append((p, m if m and a[y0:y1 + 1, x0:x1 + 1].any() else None, b))
            owner.append(i)
    return out, np.array(owner)


def photo_scores(z, owner, n_photos, n_pieces):
    """Punteggio di una foto = pezzo peggiore; infinito (NOK) se il numero di pezzi non e' quello atteso."""
    return np.array([z[owner == i].max() if (owner == i).sum() == n_pieces else np.inf for i in range(n_photos)])
