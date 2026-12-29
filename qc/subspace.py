"""Esperimento: sottospazi locali (LocalSubspaceAD, arXiv 2611.32424) al posto o accanto alla memoria.

Le patch buone si dividono in gruppi; ogni gruppo ha una sua PCA per strato. Una patch e' anomala se nessun
gruppo riesce a ricostruirla. Misura solo sulla validazione di VisA.
"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import ROOT, grid_for, load_split
from .features import DEFAULT_MODEL, load_backbone
from .generic import ALL
from .models import MemoryBank, topk_mean
from .train import load_features


class LocalSubspaces:
    def __init__(self, feats, k=30, tau=0.95, layers=3, max_patches=60000, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = feats.flatten(0, 1).float()
        x = x[torch.randperm(len(x), generator=g)[:max_patches].to(x.device)].unflatten(1, (layers, -1))
        c = x[:, -1][torch.randperm(len(x), generator=g)[:k].to(x.device)]  # k-means sull'ultimo strato
        for _ in range(20):
            a = torch.cdist(x[:, -1], c).argmin(1)
            n = torch.zeros(k, device=x.device).index_add_(0, a, torch.ones(len(a), device=x.device))
            s = torch.zeros_like(c).index_add_(0, a, x[:, -1])
            c = torch.where(n[:, None] > 0, s / n[:, None].clamp(min=1), c)
        a = a.cpu()
        self.parts, noise, free = [], np.zeros(layers), np.zeros(layers)
        for j in range(k):
            p = x[torch.where(a == j)[0].to(x.device)].cpu().double()
            if len(p) < 20:
                continue
            row = []
            for l in range(layers):
                mu = p[:, l].mean(0)
                w, V = torch.linalg.eigh((p[:, l] - mu).T @ (p[:, l] - mu) / (len(p) - 1))
                w, V = w.flip(0).clamp(min=0), V.flip(1)
                d = int((w.cumsum(0) / w.sum() < tau).sum()) + 1
                noise[l] += len(p) * float(w[d:].sum())
                free[l] += len(p) * max(1, min(len(w), len(p) - 1) - d)
                row.append((mu.float().to(x.device), V[:, :d].float().to(x.device)))
            self.parts.append(row)
        self.var = noise / free

    @torch.inference_mode()
    def maps(self, feats):
        out = []
        for f in feats:
            f = f.float().unflatten(1, (len(self.var), -1))
            best = None
            for row in self.parts:
                r = 0
                for l, (mu, V) in enumerate(row):
                    z = f[:, l] - mu
                    r = r + (z.square().sum(1) - (z @ V).square().sum(1)).clamp(min=0) / self.var[l]
                best = r if best is None else torch.minimum(best, r)
            out.append(best.sqrt())
        return torch.stack(out)


def main():
    model, out = load_backbone(DEFAULT_MODEL), {}
    for cat in sys.argv[1:] or ALL:
        split = load_split(cat)
        grid = grid_for(split["train"][0][0])
        good = load_features(model, [i for i in split["train"] if i[1] is None], grid)[0]
        f = load_features(model, split["val"], grid)[0]
        y = np.array([m is not None for _, m in split["val"]])
        bank = MemoryBank(good)
        last = bank.last_layer()
        S = {"memoria": bank.score(bank.maps(f)), "ultimo": last.score(last.maps(f))}
        for k, tau in ((1, .95), (30, .95), (30, .8)):
            m = LocalSubspaces(good, k, tau).maps(f)
            for top in (0.001, 0.01):
                S[f"sub{k}/{tau}/{top}"] = topk_mean(m, top)
        z = {n: (lambda v: (v - v[~y].mean()) / v[~y].std())(s.cpu().numpy()) for n, s in S.items()}
        z["app"] = z["memoria"] + z["ultimo"]
        for n in [n for n in z if n.startswith("sub")]:
            z["app+" + n] = z["app"] + z[n]
        out[cat] = {n: 100 * roc_auc_score(y, v) for n, v in z.items()}
        print(cat, " ".join(f"{n} {v:.1f}" for n, v in out[cat].items()), flush=True)
    print("\nMEDIA")
    for n in next(iter(out.values())):
        print(f"  {n:22s} {np.mean([r[n] for r in out.values()]):.2f}")
    if not sys.argv[1:]:
        (ROOT / "results/sottospazi_sviluppo.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
