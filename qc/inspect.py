"""Crea il modello di un prodotto e ispeziona foto.

  python -m qc.inspect fit mio_prodotto/     cartella con buoni/ (e, se ci sono, difettosi/ e maschere/)
  python -m qc.inspect fit pcb1              uno dei prodotti VisA
  python -m qc.inspect run mio_prodotto foto.jpg [altre...] --out risultati/

Oltre alla memoria dei pezzi buoni usa una testa: quella generica (base/base.pt) se ci sono meno
di 5 foto difettose segnate, altrimenti una addestrata su quel prodotto.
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
from .train import load_features, train_product


MIN_BAD = 5


def product_photos(product):
    """(addestramento, buoni per la soglia) di una cartella propria o di un prodotto VisA."""
    if not Path(product).is_dir():
        split = load_split(product)
        return split["train"], [it for it in split["val"] if it[1] is None]
    d = load_folder(product)
    n = len(d["train_good"]) + len(d["cal_good"])
    if n < 15:
        raise SystemExit(f"Servono almeno 15 foto in {Path(product) / 'buoni'} (trovate {n}); meglio 75 o piu'.")
    if n < 75:
        print(f"Attenzione: {n} foto buone. La soglia sara' approssimativa, meglio 75 o piu'.")
    if d["unmarked"]:
        print(f"Ignoro {d['unmarked']} foto difettose senza maschera: segnale con python -m qc.segna {product}")
    if len({grid_for(p) for p in d["train_good"] + d["cal_good"]}) > 1:
        print("Attenzione: le foto hanno proporzioni diverse e verranno deformate. Scattale tutte uguali.")
    return [(p, None) for p in d["train_good"]] + d["bad"], [(p, None) for p in d["cal_good"]]


def fit(product, name):
    train, cal = product_photos(product)
    model = load_backbone(name)
    grid, n_bad = grid_for(train[0][0]), sum(m is not None for _, m in train)
    if n_bad >= MIN_BAD:
        bank, (head,) = train_product(model, train, grid)
        generic = False
    else:
        bank = MemoryBank(load_features(model, [it for it in train if it[1] is None], grid)[0])
        head, generic = load_base(), True
    s = np.array([scores(bank, head, generic, f[None], grid)[0] for f in load_features(model, cal, grid)[0]])
    stats = [(float(c.mean()), float(max(c.std(), 1e-6))) for c in s.T]
    thr = float(np.quantile(zsum(s.T, stats), 0.95, method="higher"))
    out = ROOT / f"models/{Path(product).resolve().name if Path(product).is_dir() else product}.pt"
    torch.save({"model": name, "grid": grid, "bank": bank.bank.half().cpu(), "generic": generic,
                "head": head.cpu().state_dict(), "stats": stats, "threshold": thr}, out)
    print(f"Salvato {out}: {len(train) - n_bad} buoni in memoria, {len(cal)} per la soglia, "
          + ("base generica (servono 5 difettosi segnati per una testa specifica)" if generic else f"testa addestrata su {n_bad} difettosi"))


@torch.inference_mode()
def scores(bank, head, generic, f, grid):
    """Punteggi (memoria, testa) e mappa del difetto di una foto."""
    if generic:
        f, nov = residuals(bank, f)
    else:
        nov = bank.maps(f)
    m = head(f, grid)
    return [float(bank.score(nov)), float(head.score(m))], m


class Inspector:
    def __init__(self, name):
        c = torch.load(ROOT / f"models/{name}.pt", weights_only=True)
        self.dev, self.grid, self.stats, self.thr = device(), tuple(c["grid"]), c["stats"], c["threshold"]
        self.backbone = load_backbone(c["model"])
        self.patch = self.backbone.config.patch_size
        self.bank = MemoryBank.__new__(MemoryBank)
        self.bank.bank = c["bank"].float().to(self.dev)
        self.generic = c.get("generic", False)
        self.head = (base_head() if self.generic else DefectHead()).to(self.dev).eval()
        self.head.load_state_dict(c["head"])

    @torch.inference_mode()
    def __call__(self, path):
        x = torch.from_numpy(load_image(path, self.grid, self.patch))[None].to(self.dev)
        s, m = scores(self.bank, self.head, self.generic, extract(self.backbone, x), self.grid)
        score = zsum(s, self.stats)
        return {"verdict": "NOK" if score > self.thr else "OK", "score": score, "defect": m[0].sigmoid().cpu().numpy()}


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
        print(f"{r['verdict']:3s} punteggio {r['score']:7.2f} (soglia {insp.thr:.2f}) {1000 * (time.time() - t):.0f} ms  {p}")
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            overlay(p, r["defect"]).save(a.out / f"{r['verdict']}_{Path(p).stem}.jpg")


if __name__ == "__main__":
    main()
