"""Addestra il modello finale di un prodotto e ispeziona foto.

  python -m qc.inspect fit pcb1
  python -m qc.inspect run pcb1 foto.jpg [altre...] --out risultati/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import ROOT, load_image
from .features import DEFAULT_MODEL, device, extract, load_backbone
from .models import DefectHead, MemoryBank, train_head

BANK_PATCHES = 60000


def fit(cat, model):
    z = np.load(ROOT / f"cache/{cat}_{model}.npz")
    dev, part, y = device(), z["part"], z["label"]
    grid = tuple(int(g) for g in z["masks"].shape[1:])
    t = lambda k, sel: torch.from_numpy(z[k][sel]).to(dev)
    bank = MemoryBank(t("feats", (part == "train") & ~y), BANK_PATCHES)
    head = train_head(t("feats", part == "train"), t("masks", part == "train"), grid)
    good = t("feats", (part == "val") & ~y)
    with torch.inference_mode():
        s = [bank.score(bank.maps(good)), head.score(head(good, grid))]
    stats = [(float(x.mean()), float(x.std())) for x in s]
    total = sum((x - m) / d for x, (m, d) in zip(s, stats))
    thr = float(np.quantile(total.cpu().numpy(), 0.95, method="higher"))
    out = ROOT / f"models/{cat}.pt"
    torch.save({"model": model, "grid": grid, "bank": bank.bank.half().cpu(), "head": head.cpu().state_dict(),
                "stats": stats, "threshold": thr}, out)
    print(f"salvato {out}, soglia {thr:.2f}")


class Inspector:
    def __init__(self, cat):
        c = torch.load(ROOT / f"models/{cat}.pt", weights_only=True)
        self.dev, self.grid, self.stats, self.thr = device(), tuple(c["grid"]), c["stats"], c["threshold"]
        self.backbone = load_backbone(c["model"])
        self.patch = self.backbone.config.patch_size
        self.bank = MemoryBank.__new__(MemoryBank)
        self.bank.bank = c["bank"].float().to(self.dev)
        self.head = DefectHead().to(self.dev).eval()
        self.head.load_state_dict(c["head"])

    @torch.inference_mode()
    def __call__(self, path):
        x = torch.from_numpy(load_image(path, self.grid, self.patch))[None].to(self.dev)
        f = extract(self.backbone, x)
        bm, hm = self.bank.maps(f), self.head(f, self.grid)
        s = [float(self.bank.score(bm)), float(self.head.score(hm))]
        score = sum((v - m) / d for v, (m, d) in zip(s, self.stats))
        return {"verdict": "NOK" if score > self.thr else "OK", "score": score,
                "novelty": bm[0].cpu().numpy(), "defect": hm[0].sigmoid().cpu().numpy()}


def overlay(path, heat, width=640):
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    h = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR), np.float32)[..., None] / 255
    a = np.asarray(im, np.float32)
    return Image.fromarray((a * (1 - 0.6 * h) + np.array([255, 30, 30]) * 0.6 * h).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "run"])
    ap.add_argument("category")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    if a.cmd == "fit":
        return fit(a.category, a.model)
    insp = Inspector(a.category)
    for p in a.images:
        t = time.time()
        r = insp(p)
        print(f"{r['verdict']:3s} punteggio {r['score']:7.2f} (soglia {insp.thr:.2f}) {1000 * (time.time() - t):.0f} ms  {p}")
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            overlay(p, r["defect"]).save(a.out / f"{r['verdict']}_{Path(p).stem}.jpg")


if __name__ == "__main__":
    main()
