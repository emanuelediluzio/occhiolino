"""Pochi esempi buoni (1-8) sul test ufficiale di VisA, con gli stessi riferimenti pubblicati da LoupeAD.

  python -m qc.fewshot pieces macaroni2 --shots 4      distanze dei pezzi ingranditi
  python -m qc.fewshot loupe macaroni2 --shots 4       distanze di LoupeAD (finestre fisse), nostra riesecuzione

Per ogni foto salva la distanza di ogni patch da OGNI foto di riferimento: qualunque estrazione (K, seme)
si ottiene poi con un minimo, senza ricalcolare nulla.
"""
import argparse
import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .data import ROOT, visa_root
from .features import device
from .pieces import crops, piece_sides

BACKBONE = "vit_base_patch16_dinov3.lvd1689m"
BLOCKS = (10, 12)
SIZE = 512
N_CAL = 20
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUT = ROOT / "cache/fewshot"


def photo_root(cat):
    return ROOT / "data/ad2" / cat[4:] if cat.startswith("ad2:") else ROOT / "data/mvtec" if cat.startswith("mv:") else ROOT / "data/realiad" if cat.startswith("ri:") else visa_root()


def official(cat):
    """(buone di addestramento, foto di test, etichette): split 1cls di VisA, MVTec AD (mv:), oppure train e test_public di MVTec AD 2 (ad2:)."""
    if cat.startswith("ri:"):                                           # Real-IAD, vista C1, elenchi ufficiali realiad_jsons_sv
        d = json.load(open(photo_root(cat) / "lists" / f"{cat[3:]}.json"))
        full = lambda e: f"{cat[3:]}/{e['image_path']}"
        return sorted(full(e) for e in d["train"] if e["anomaly_class"] == "OK"), [(full(e), e["anomaly_class"] != "OK", "") for e in d["test"]]
    if cat.startswith("mv:"):
        root, c = photo_root(cat), cat[3:]
        ls = lambda d: sorted(str(p.relative_to(root)) for p in (root / c / d).rglob("*.png"))
        return ls("train/good"), [(p, not p.startswith(f"{c}/test/good/"), "") for p in ls("test")]
    if cat.startswith("ad2:"):
        root = photo_root(cat)
        ls = lambda d: sorted(str(p.relative_to(root)) for p in (root / d).glob("*.png"))
        return ls("train/good"), [(p, False, "") for p in ls("test_public/good")] + [(p, True, "") for p in ls("test_public/bad")]
    rows = [r for r in csv.DictReader(open(visa_root() / "split_csv/1cls.csv")) if r["object"] == cat]
    train = sorted(r["image"] for r in rows if r["split"] == "train")
    test = [(r["image"], r["label"] != "normal", r["mask"]) for r in rows if r["split"] == "test"]
    assert not set(train) & {t[0] for t in test}
    return train, test


def draws(cat, shots):
    if cat.startswith(("ad2:", "ri:")):                                 # stesse regole: mai le 20 foto di calibrazione
        pool = official(cat)[0][N_CAL:]
        return {(k, s): random.Random(f"{cat} {k} {s}").sample(pool, k) for k in shots for s in range(3)}
    d = json.load(open(ROOT / f"benchmarks/{'mvtec' if cat.startswith('mv:') else 'visa'}_loupead_draws.json"))
    refs = d["classes"][cat.removeprefix("mv:")]["references"]
    return {(k, s): r for (k, s), r in zip(map(tuple, d["cells"]), refs) if k in shots}


class Encoder:
    """DINOv3-B/16 congelato, con lo stesso caricamento di LoupeAD (timm)."""

    def __init__(self, dev=None, fast=False):
        """fast: calcolo in mezza precisione (solo su GPU NVIDIA)."""
        import timm
        self.fast = fast
        self.dev = torch.device(dev or device())
        self.model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, dynamic_img_size=True).eval().requires_grad_(False).to(self.dev)

    @torch.inference_mode()
    def __call__(self, images, batch=8):
        """Patch normalizzate dei blocchi scelti: (blocchi, foto, 1024, 768) in mezza precisione."""
        out = []
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.stack([np.asarray(im, np.float32) for im in images[i:i + batch]]) / 255).permute(0, 3, 1, 2)
            with torch.autocast(self.dev.type, torch.float16, enabled=self.fast and self.dev.type == "cuda"):
                f = self.model.forward_intermediates(((x - MEAN) / STD).to(self.dev), indices=[b - 1 for b in BLOCKS], norm=True, stop_early=True,
                                                     return_prefix_tokens=False, output_fmt="NLC", intermediates_only=True)
            out.append(torch.stack([F.normalize(t.float(), dim=-1) for t in f]).half())
        return torch.cat(out, 1)


def open_rgb(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def cut(im, box):
    return im.resize((SIZE, SIZE), Image.BILINEAR, box)


def rotations(im):
    """Otto viste a 45 gradi, con i bordi riflessi."""
    import cv2
    a, c = np.asarray(im), (im.width / 2, im.height / 2)
    return [im] + [Image.fromarray(cv2.warpAffine(a, cv2.getRotationMatrix2D(c, g, 1.0), im.size, flags=cv2.INTER_LINEAR,
                                                  borderMode=cv2.BORDER_REFLECT_101)) for g in range(45, 360, 45)]


@torch.inference_mode()
def nearest(q, bank, chunk=65536, rows=8192):
    """q (n, d), bank (m, d) normalizzati: distanza coseno dal piu' vicino, in piena precisione."""
    if len(q) > rows:
        return torch.cat([nearest(x, bank, chunk) for x in q.split(rows)])
    q, best = q.float(), torch.full((len(q),), -1.0, device=q.device)
    for i in range(0, len(bank), chunk):
        best = torch.maximum(best, (q @ bank[i:i + chunk].float().T).amax(1))
    return (1 - best).clamp_min(0)


@torch.inference_mode()
def nearest_fast(q, bank, chunk=65536, rows=8192):
    """Come nearest, ma cerca il vicino in mezza precisione e ne ricalcola la distanza in piena precisione (GPU NVIDIA)."""
    out = []
    for x in q.split(rows):
        full, best = x.float(), torch.full((len(x),), -1.0, device=q.device)
        for i in range(0, len(bank), chunk):
            b = bank[i:i + chunk].half()
            j = (x.half() @ b.T).argmax(1)
            best = torch.maximum(best, (full * bank[i:i + chunk][j].float()).sum(1))
        out.append(best)
    return (1 - torch.cat(out)).clamp_min(0)


def run_pieces(enc, cat, shots, limit=None):
    root = visa_root()
    train, test = official(cat)
    D = draws(cat, shots)
    refs = sorted({r for v in D.values() for r in v})
    assert set(refs) <= set(train[N_CAL:]) or set(refs) <= set(train), "riferimenti fuori dalle foto di addestramento"
    queries = train[:N_CAL] + [t[0] for t in test]
    y = np.array([False] * N_CAL + [t[1] for t in test])
    if limit:
        keep = np.linspace(0, len(queries) - 1, limit).astype(int)
        queries, y = [queries[i] for i in keep], y[keep]
    side = {r: piece_sides(root / r) for r in refs}
    counts = {r: len(s) for r, s in side.items()}
    print(cat, "pezzi nei riferimenti:", sorted(counts.values()), "lato", {k: round(max(v), 2) for k, v in list(side.items())[:3]}, flush=True)
    n = max(set(counts.values()), key=list(counts.values()).count)
    s = 1.16 * max(x for v in side.values() for x in v if len(v) == n)
    t, banks = time.time(), []
    for r in refs:
        im = open_rgb(root / r)
        views = [v for b in crops(root / r, s) for v in rotations(cut(im, b))]
        banks.append(enc(views).flatten(1, 2))
    print(f"banca: {len(refs)} foto, {sum(b.shape[1] for b in banks)} patch, {time.time() - t:.0f}s", flush=True)
    t, dist, npieces = time.time(), [], []
    for i, p in enumerate(queries):
        im = open_rgb(root / p)
        boxes = crops(root / p, s)
        npieces.append(len(boxes))
        if boxes:
            q = enc([cut(im, b) for b in boxes])                       # blocchi, pezzi, 1024, d
            d = torch.stack([torch.stack([nearest(q[b].flatten(0, 1), bank[b]) for b in range(len(BLOCKS))]) for bank in banks])
            dist.append(d.view(len(refs), len(BLOCKS), len(boxes), -1).cpu().numpy())
        else:
            dist.append(None)
        if i in (4, 49) or i % 100 == 99:
            print(f"  {i + 1}/{len(queries)} {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"pieces_{cat}{'_prova' if limit else ''}.npz", dist=np.array(dist + [None], dtype=object)[:-1], npieces=npieces, y=y, refs=refs, n=n,
             counts=[counts[r] for r in refs], path=queries, side=s, n_cal=N_CAL if not limit else 0)


def run_loupe(enc, cat, shots, limit=None):
    """LoupeAD (Liang e Zhang, 2612.35470) con le sue funzioni di geometria e punteggio e il nostro ciclo di calcolo."""
    import sys
    sys.path.insert(0, str(ROOT / "external/LoupeAD"))
    from loupead.geometry import fine_boxes, four_corner_windows, rotate8, select_peak_fine_index, stitch_four_windows
    from loupead.routing import concentration_index, foveated_nested_score, top_mean
    root = photo_root(cat)
    train, test = official(cat)
    D = draws(cat, shots)
    refs = sorted({r for v in D.values() for r in v})
    sets = [[refs.index(r) for r in v] for v in D.values()]
    queries = train[:N_CAL] + [t[0] for t in test]
    y = np.array([False] * N_CAL + [t[1] for t in test])
    if limit:
        keep = np.linspace(0, len(queries) - 1, limit).astype(int)
        queries, y = [queries[i] for i in keep], y[keep]
    rot = lambda im: rotate8(im, rotation="opencv_reflect")
    t, coarse, fine, summary = time.time(), [], [], []
    for r in refs:
        with Image.open(root / r) as im:
            im = im.convert("RGB")
        coarse.append(enc([v for w in four_corner_windows(im, SIZE) for v in rot(w)]).flatten(1, 2))
        f = enc([v for b in fine_boxes(*im.size) for v in rot(im.crop(b).resize((SIZE, SIZE), Image.BILINEAR))])[0]
        fine.append(f)
        summary.append(F.normalize(f.float().mean(1), dim=-1))
    print(f"{cat}: banca {len(refs)} foto, {time.time() - t:.0f}s", flush=True)
    t, parts, grids = time.time(), [], []
    for i, p in enumerate(queries):
        with Image.open(root / p) as im:
            im = im.convert("RGB")
        q = enc(four_corner_windows(im, SIZE))
        d = np.stack([[nearest(q[b].flatten(0, 1), bank[b]).cpu().numpy() for b in range(2)] for bank in coarse])
        done, row, g2 = {}, [], []
        for ix in sets:
            early, late = (stitch_four_windows(d[ix, b].min(0).reshape(4, 32, 32)) for b in range(2))
            k = select_peak_fine_index(early, *im.size)
            if k not in done:
                f = enc([im.crop(fine_boxes(*im.size)[k]).resize((SIZE, SIZE), Image.BILINEAR)])[0, 0]
                sm = F.normalize(f.float().mean(0, keepdim=True), dim=-1)
                done[k] = np.stack([nearest(f, bank[(sm @ v.T).topk(4).indices[0]].flatten(0, 1)).cpu().numpy()
                                    for bank, v in zip(fine, summary)])
            b10, b12, ff, g = top_mean(early, 31), top_mean(late, 31), top_mean(done[k][ix].min(0), 10), concentration_index(early)
            row.append((b10, b12, ff, g, foveated_nested_score(b10, ff, b12, g)))
            g2.append(np.stack([early, late]).astype(np.float32))
        parts.append(row)
        grids.append(g2)
        if i in (4, 49) or i % 100 == 99:
            print(f"  {i + 1}/{len(queries)} {(time.time() - t) / (i + 1):.2f} s/foto", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"loupe_{cat.replace(':', '_')}{'_prova' if limit else ''}.npz", parts=np.array(parts), grids=np.array(grids), y=y, path=queries,
             cells=np.array(list(D)), n_cal=N_CAL if not limit else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pieces", "loupe"])
    ap.add_argument("categories", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device")
    a = ap.parse_args()
    enc = Encoder(a.device)
    for cat in a.categories:
        {"pieces": run_pieces, "loupe": run_loupe}[a.what](enc, cat, a.shots, a.limit)


if __name__ == "__main__":
    main()
