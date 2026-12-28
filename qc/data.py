"""VisA: suddivisione fissa e senza sovrapposizioni tra addestramento, validazione e test."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["pcb1", "pcb3", "cashew", "capsules"]
# numero di immagini per (parte, buone/difettose); il resto delle buone non viene usato
SPLIT = {"train": (50, 20), "val": (50, 20), "test": (150, 60)}
TOKENS = 48  # patch sul lato lungo, uguale per tutti i modelli


def visa_root():
    hits = sorted((ROOT / "data/visa").glob("**/pcb1/image_anno.csv"))
    if not hits:
        raise FileNotFoundError("VisA non trovato in data/visa")
    return hits[0].parent.parent


def load_split(category, seed=0):
    root = visa_root()
    rows = list(csv.DictReader(open(root / category / "image_anno.csv")))
    good = sorted(r["image"] for r in rows if r["label"] == "normal")
    bad = sorted((r["image"], r["mask"]) for r in rows if r["label"] != "normal")
    rng = np.random.default_rng(seed)
    good = [good[i] for i in rng.permutation(len(good))]
    bad = [bad[i] for i in rng.permutation(len(bad))]
    out, g, b = {}, 0, 0
    for part, (ng, nb) in SPLIT.items():
        assert g + ng <= len(good) and b + nb <= len(bad), (category, part)
        out[part] = [(root / p, None) for p in good[g:g + ng]]
        out[part] += [(root / p, root / m) for p, m in bad[b:b + nb]]
        g, b = g + ng, b + nb
    return out


def grid_for(path, tokens=TOKENS):
    """Griglia di patch (righe, colonne) che rispetta le proporzioni della foto."""
    w, h = ImageOps.exif_transpose(Image.open(path)).size
    s = tokens / max(w, h)
    return max(1, round(h * s)), max(1, round(w * s))


def load_image(path, grid, patch, box=None):
    """box: riquadro in pixel da ingrandire, altrimenti la foto intera."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((grid[1] * patch, grid[0] * patch), Image.BICUBIC, box)
    x = np.asarray(im, np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.transpose(2, 0, 1).astype(np.float32)


def load_mask(path, grid, box=None):
    """Frazione di ogni patch coperta dal difetto (0 se la foto e' buona)."""
    if path is None:
        return np.zeros(grid, np.float32)
    m = Image.fromarray(((np.asarray(Image.open(path)) > 0) * 255).astype(np.uint8))
    return np.asarray(m.resize((grid[1], grid[0]), Image.BOX, box), np.float32) / 255


def list_photos(folder):
    ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in ext) if Path(folder).is_dir() else []


def mask_path(folder, photo):
    return Path(folder) / "maschere" / f"{Path(photo).stem}.png"


def load_folder(folder, seed=0):
    """Foto proprie: buoni/ obbligatoria, difettosi/ + maschere/ facoltative.

    Un terzo dei buoni resta fuori dalla memoria e serve a fissare la soglia.
    """
    good = list_photos(Path(folder) / "buoni")
    bad = [(p, mask_path(folder, p)) for p in list_photos(Path(folder) / "difettosi")]
    good = [good[i] for i in np.random.default_rng(seed).permutation(len(good))]
    n_cal = len(good) // 3
    marked = [(p, m) for p, m in bad if m.exists()]
    return {"train_good": good[n_cal:], "cal_good": good[:n_cal], "bad": marked, "unmarked": len(bad) - len(marked)}
