"""Crea il modello di un prodotto e ispeziona foto.

  python -m qc.inspect fit mio_prodotto/     cartella con buoni/ (e, se ci sono, difettosi/ e maschere/)
  python -m qc.inspect fit pcb1              uno dei prodotti VisA
  python -m qc.inspect run mio_prodotto foto.jpg [altre...] --out risultati/

Oltre alla memoria dei pezzi buoni usa una testa: quella generica (base/base.pt) se ci sono meno
di 5 foto difettose segnate, altrimenti una addestrata su quel prodotto. Se ogni foto contiene
sempre lo stesso numero di pezzi piccoli e separati, li ingrandisce uno a uno.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .data import ROOT, grid_for, load_folder, load_image, load_split
from .features import DEFAULT_MODEL, device, extract, load_backbone
from .generic import base_head, load_base, residuals, zsum
from .models import DefectHead, MemoryBank
from .pieces import GRID, crop_items, crops, photo_scores, size_of, zoom_side
from .train import load_features, train_product


MIN_BAD = 5
MAX_GOOD = 250


def product_photos(product, log=print):
    """(addestramento, buoni per la soglia) di una cartella propria o di un prodotto VisA."""
    if not Path(product).is_dir():
        split = load_split(product)
        return split["train"], [it for it in split["val"] if it[1] is None]
    d = load_folder(product)
    n = len(d["train_good"]) + len(d["cal_good"])
    if n < 15:
        raise SystemExit(f"Servono almeno 15 foto in {Path(product) / 'buoni'} (trovate {n}); meglio 75 o più.")
    if n < 75:
        log(f"Attenzione: {n} foto buone. La soglia sarà approssimativa, meglio 75 o più.")
    if d["unmarked"]:
        log(f"Foto difettose ignorate perché il difetto non è segnato: {d['unmarked']}")
    if len({grid_for(p) for p in d["train_good"] + d["cal_good"]}) > 1:
        log("Attenzione: le foto hanno proporzioni diverse e verranno deformate. Scattale tutte uguali.")
    return [(p, None) for p in d["train_good"]] + d["bad"], [(p, None) for p in d["cal_good"]]


def cap_good(items, limit=MAX_GOOD, seed=0):
    """Non piu' di `limit` esempi buoni, per non esaurire la memoria del computer."""
    good, bad = [it for it in items if it[1] is None], [it for it in items if it[1] is not None]
    keep = np.random.default_rng(seed).permutation(len(good))[:limit]
    return [good[i] for i in sorted(keep)] + bad


def calibrate(s, owner, n_photos, n_pieces):
    """Scala dei punteggi (una riga per foto o pezzo buono) e soglia che scarta circa il 5% dei buoni."""
    stats = [(float(c.mean()), float(max(c.std(), 1e-6))) for c in s.T]
    total = photo_scores(zsum(s.T, stats), owner, n_photos, n_pieces)
    return stats, float(np.quantile(total[np.isfinite(total)], 0.95, method="higher"))


def fit(product, name=DEFAULT_MODEL, out=None, log=print):
    """Crea il modello e lo salva in `out` (se manca, in models/<prodotto>.pt)."""
    log("Leggo le foto")
    train, cal = product_photos(product, log)
    model, n_bad = load_backbone(name), sum(m is not None for _, m in train)
    side, n_pieces = zoom_side([p for p, m in train if m is None])
    if side:
        grid, zoom = GRID, (side, n_pieces)
        log(f"{n_pieces} pezzi per foto: li ingrandisco uno a uno")
        train, (cal_items, owner) = crop_items(train, side)[0], crop_items(cal, side)
    else:
        grid, zoom, cal_items, owner = grid_for(train[0][0]), None, cal, np.arange(len(cal))
    train = cap_good(train)
    log("Imparo com'è fatto un pezzo buono" + (" e come sono i difetti" if n_bad >= MIN_BAD else ""))
    generic = head = None
    if n_bad >= MIN_BAD:
        bank, (head,) = train_product(model, train, grid)
        generic = False
    else:
        bank = MemoryBank(load_features(model, [it for it in train if it[1] is None], grid)[0])
        if not zoom and not name.endswith("+lora"):  # la base e' stata addestrata su DINOv3 congelato e foto intere
            head, generic = load_base(), True
    log("Scelgo la soglia")
    last = None if zoom else bank.last_layer()  # sui pezzi ingranditi l'ultimo strato peggiora
    s = np.concatenate([np.array([scores(bank, last, head, generic, f[None], grid)[0] for f in
                                  load_features(model, cal_items[i:i + 100], grid)[0]]) for i in range(0, len(cal_items), 100)])
    stats, thr = calibrate(s, owner, len(cal), zoom[1] if zoom else 1)
    out = Path(out or ROOT / f"models/{Path(product).resolve().name if Path(product).is_dir() else product}.pt")
    tmp = out.with_suffix(".tmp")
    torch.save({"model": name, "grid": grid, "bank": bank.bank.half().cpu(), "generic": bool(generic), "zoom": zoom, "last": last is not None,
                "head": head.cpu().state_dict() if head else None, "stats": stats, "threshold": thr}, tmp)
    tmp.replace(out)
    how = f"testa addestrata su {n_bad} difettosi" if n_bad >= MIN_BAD else \
        ("base generica" if generic else "sola memoria") + f" (servono {MIN_BAD} difettosi segnati per una testa specifica)"
    log(f"Salvato {out.name}: soglia su {len(cal)} foto buone, {how}")


@torch.inference_mode()
def scores(bank, last, head, generic, f, grid):
    """Punteggi (memoria, eventuale ultimo strato, eventuale testa) e mappe (novita', difetto) di una foto o di un pezzo."""
    extra = [float(last.score(last.maps(f)))] if last else []
    if generic:
        f, nov = residuals(bank, f)
    else:
        nov = bank.maps(f)
    s = [float(bank.score(nov))] + extra
    if head is None:
        return s, nov.unflatten(1, grid), None
    m = head(f, grid)
    return s + [float(head.score(m))], nov.unflatten(1, grid), m


class Inspector:
    def __init__(self, name):
        """name: un modello in models/ oppure il percorso di un file .pt"""
        c = torch.load(name if Path(name).suffix == ".pt" else ROOT / f"models/{name}.pt", weights_only=True)
        self.dev, self.grid, self.stats, self.thr = device(), tuple(c["grid"]), c["stats"], c["threshold"]
        self.backbone = load_backbone(c["model"])
        self.patch = self.backbone.config.patch_size
        self.bank = MemoryBank.__new__(MemoryBank)
        self.bank.bank = c["bank"].float().to(self.dev)
        self.last = self.bank.last_layer() if c.get("last") else None  # i modelli vecchi non lo usano
        self.generic, self.zoom, self.head = c.get("generic", False), c.get("zoom"), None
        if c["head"]:
            self.head = (base_head() if self.generic else DefectHead()).to(self.dev).eval()
            self.head.load_state_dict(c["head"])

    @torch.inference_mode()
    def __call__(self, path):
        """Verdetto, punteggio, nota e mappa del difetto (da 0 a 1) grande come la foto ridotta."""
        w, h = size_of(path)
        boxes = crops(path, self.zoom[0]) if self.zoom else [(0, 0, w, h)]
        k = 640 / max(w, h)
        heat, best, note = np.zeros((round(h * k), round(w * k)), np.float32), -np.inf, ""
        for box in boxes:
            x = torch.from_numpy(load_image(path, self.grid, self.patch, box))[None].to(self.dev)
            s, nov, m = scores(self.bank, self.last, self.head, self.generic, extract(self.backbone, x), self.grid)
            best = max(best, zsum(s, self.stats))
            mean, std = self.stats[0]
            m = ((nov[0] - mean) / (8 * std)).clamp(0, 1) if m is None else m[0].sigmoid()
            x0, y0, x1, y1 = (round(v * k) for v in box)
            m = np.asarray(Image.fromarray(m.cpu().numpy()).resize((max(1, x1 - x0), max(1, y1 - y0)), Image.BILINEAR))
            view = heat[y0:y1, x0:x1]
            np.maximum(view, m[:view.shape[0], :view.shape[1]], out=view)
        if self.zoom and len(boxes) != self.zoom[1]:
            best, note = np.inf, f"trovati {len(boxes)} pezzi invece di {self.zoom[1]}"
        return {"verdict": "NOK" if best > self.thr else "OK", "score": best, "note": note, "defect": heat}


def overlay(path, heat, width=640):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    h = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR), np.float32)[..., None] / 255
    a = np.asarray(im, np.float32)
    return Image.fromarray((a * (1 - 0.6 * h) + np.array([255, 30, 30]) * 0.6 * h).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "run"])
    ap.add_argument("product")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    if a.cmd == "fit":
        return fit(a.product, a.model)
    insp = Inspector(Path(a.product).name)
    for p in a.images:
        t = time.time()
        r = insp(p)
        print(f"{r['verdict']:3s} punteggio {r['score']:7.2f} (soglia {insp.thr:.2f}) {1000 * (time.time() - t):.0f} ms  {p}  {r['note']}".rstrip())
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            overlay(p, r["defect"]).save(a.out / f"{r['verdict']}_{Path(p).stem}.jpg")


if __name__ == "__main__":
    main()
