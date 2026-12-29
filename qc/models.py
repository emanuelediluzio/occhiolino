"""I due rilevatori che lavorano sulle feature DINO.

- MemoryBank: vede solo pezzi buoni; misura quanto ogni patch e' lontana da quelle gia' viste.
- DefectHead: piccola testa addestrata con poche foto difettose e le loro maschere.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def topk_mean(maps, frac):
    flat = maps.flatten(1)
    return flat.topk(max(1, round(flat.shape[1] * frac)), dim=1).values.mean(1)


class MemoryBank:
    TOP = 0.01

    def __init__(self, feats, max_patches=60000, seed=0):
        x = feats.flatten(0, 1).float()
        if len(x) > max_patches:
            x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:max_patches].to(x.device)]
        self.bank = F.normalize(x, dim=-1)

    @torch.inference_mode()
    def maps(self, feats):
        out = []
        for f in feats:
            q = F.normalize(f.float(), dim=-1)
            out.append(torch.cat([1 - (c @ self.bank.T).max(1).values for c in q.split(1024)]))
        return torch.stack(out)

    def score(self, maps):
        return topk_mean(maps, self.TOP)

    def last_layer(self):
        """Stessi pezzi buoni, visti solo dall'ultimo strato: meno dettaglio, piu' forma. Si usa sulle foto intere."""
        out = LastLayerBank.__new__(LastLayerBank)
        out.bank = F.normalize(self.bank[:, -(self.bank.shape[1] // 3):], dim=-1)
        return out


class LastLayerBank(MemoryBank):
    TOP = 0.001

    def maps(self, feats):
        return super().maps(feats[..., -self.bank.shape[1]:])


class DefectHead(nn.Module):
    TOP = 0.002

    def __init__(self, dim=1152, hidden=128, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout2d(drop), nn.Conv2d(dim, hidden, 1), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, feats, grid):
        x = feats.float().transpose(1, 2).unflatten(2, grid)
        return self.net(x)[:, 0]

    def score(self, maps):
        return topk_mean(maps, self.TOP)


def train_head(feats, masks, grid, steps=300, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    head = DefectHead(feats.shape[-1]).to(feats.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y = (masks > 0.1).float()
    # una maschera minuscola resta comunque un difetto: tieni almeno la patch piu' coperta
    for i in range(len(y)):
        if masks[i].max() > 0 and y[i].sum() == 0:
            y[i][masks[i] == masks[i].max()] = 1
    has = masks.flatten(1).amax(1) > 0
    good, bad = torch.where(~has)[0], torch.where(has)[0]
    for _ in range(steps):
        idx = torch.cat([good[torch.randint(len(good), (4,), device=good.device)],
                         bad[torch.randint(len(bad), (4,), device=bad.device)]])
        logit, t = head(feats[idx], grid), y[idx]
        bce = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(5.0, device=t.device))
        p = logit.sigmoid()
        dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
        loss = bce + dice[4:].mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return head.eval()
