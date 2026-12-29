"""Esperimento: quale configurazione della memoria separa meglio, senza mai toccare il test.

Sviluppo = validazione + difettose di addestramento + 100 foto buone mai usate altrove.
"""
import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import grid_for, load_image, load_split, visa_root
from .features import device, extract, load_backbone


def dev_split(cat, extra=100):
    s = load_split(cat)
    used = {p for part in s.values() for p, _ in part}
    root = visa_root()
    free = sorted(root / r["image"] for r in csv.DictReader(open(root / cat / "image_anno.csv")) if r["label"] == "normal")
    free = [p for p in free if p not in used]
    free = [free[i] for i in np.random.default_rng(1).permutation(len(free))][:extra]
    good = [p for p, m in s["train"] if m is None]
    dev = [(p, False) for p, m in s["val"] if m is None] + [(p, False) for p in free]
    dev += [(p, True) for part in ("train", "val") for p, m in s[part] if m is not None]
    assert not {p for p, _ in dev} & ({p for p, _ in s["test"]} | set(good))
    return good, dev


def feats(model, paths, grid, bs=2):
    ps, out = model.config.patch_size, []
    with ThreadPoolExecutor(4) as pool:
        ims = pool.map(lambda p: load_image(p, grid, ps), paths)
        for i in range(0, len(paths), bs):
            x = np.stack([next(ims) for _ in paths[i:i + bs]])
            out.append(extract(model, torch.from_numpy(x).to(device())).half())
    return torch.cat(out)


def bank_of(f, cap):
    x = f.flatten(0, 1).float()
    if cap and len(x) > cap:
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:cap].to(x.device)]
    return F.normalize(x, dim=-1).half()


@torch.inference_mode()
def novelty(bank, f):
    out = []
    for q in f:
        q = F.normalize(q.float(), dim=-1).half()
        out.append(torch.cat([1 - (c @ bank.T).amax(1).float() for c in q.split(1024)]))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["capsules"])
    ap.add_argument("--models", nargs="+", default=["dinov3-small", "dinov2-small"])
    ap.add_argument("--tokens", type=int, nargs="+", default=[48, 72])
    a = ap.parse_args()
    for name in a.models:
        model = load_backbone(name)
        for cat in a.categories:
            good, dev = dev_split(cat)
            y = np.array([b for _, b in dev])
            for tok in a.tokens:
                t, grid = time.time(), grid_for(good[0], tok)
                tr, de = feats(model, good, grid), feats(model, [p for p, _ in dev], grid)
                d = tr.shape[-1] // 3
                for lay, sl in {"6+9+12": slice(None), "9": slice(d, 2 * d), "12": slice(2 * d, None)}.items():
                    for cap in (60000, None):
                        m = novelty(bank_of(tr[..., sl], cap), de[..., sl])
                        r = [100 * roc_auc_score(y, m.topk(max(1, round(m.shape[1] * q)), 1).values.mean(1).cpu().numpy())
                             for q in (0.001, 0.01, 0.03)]
                        print(f"{name} {cat} {grid} strati {lay:6s} memoria {cap or 'tutta'}: "
                              f"AUROC top0.1% {r[0]:.1f} top1% {r[1]:.1f} top3% {r[2]:.1f} ({time.time() - t:.0f}s)", flush=True)
                del tr, de
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
