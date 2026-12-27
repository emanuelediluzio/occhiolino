"""Confronta memoria, testa supervisionata e la loro somma sul test mai usato.

La soglia si sceglie SOLO sulla validazione: scarta al massimo il 5% dei pezzi buoni.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import CATEGORIES, ROOT
from .features import DEFAULT_MODEL, device
from .models import MemoryBank, train_head


def report(val_s, val_y, te_s, te_y, max_reject=0.05):
    thr = np.quantile(val_s[~val_y], 1 - max_reject, method="higher")
    pred = te_s > thr
    return {"auroc": roc_auc_score(te_y, te_s), "missed": float((~pred[te_y]).mean()),
            "false_reject": float(pred[~te_y].mean())}


def run(cat, model, seeds, n_bads):
    z = np.load(ROOT / f"cache/{cat}_{model}.npz")
    dev, part, y = device(), z["part"], z["label"]
    grid = z["masks"].shape[1:]
    get = lambda p, k: torch.from_numpy(z[k][part == p]).to(dev)
    F_ = {p: get(p, "feats") for p in ("train", "val", "test")}
    M = {p: get(p, "masks") for p in ("train", "val", "test")}
    Y = {p: y[part == p] for p in F_}
    rows = []

    def add(name, n_bad, seed, sc, px):
        r = report(sc["val"], Y["val"], sc["test"], Y["test"])
        t = (M["test"].cpu().numpy() > 0.1).ravel()
        r["pixel_ap"] = average_precision_score(t, px.cpu().numpy().ravel())
        rows.append({"category": cat, "method": name, "n_bad": n_bad, "seed": seed, **r})

    bank = MemoryBank(F_["train"][torch.from_numpy(~Y["train"]).to(dev)])
    bm = {p: bank.maps(F_[p]) for p in ("val", "test")}
    bs = {p: bank.score(bm[p]).cpu().numpy() for p in bm}
    add("memoria", 0, 0, bs, bm["test"])
    norm = lambda s: {p: (s[p] - s["val"][~Y["val"]].mean()) / s["val"][~Y["val"]].std() for p in s}
    good, bad = np.where(~Y["train"])[0], np.where(Y["train"])[0]
    for n_bad in n_bads:
        for seed in seeds:
            pick = np.random.default_rng(seed).permutation(bad)[:n_bad]
            idx = torch.from_numpy(np.concatenate([good, pick])).to(dev)
            head = train_head(F_["train"][idx], M["train"][idx], grid, seed=seed)
            with torch.inference_mode():
                hm = {p: torch.cat([head(b, grid) for b in F_[p].split(16)]) for p in ("val", "test")}
            hs = {p: head.score(hm[p]).cpu().numpy() for p in hm}
            add("testa", n_bad, seed, hs, hm["test"])
            a, b = norm(bs), norm(hs)
            add("insieme", n_bad, seed, {p: a[p] + b[p] for p in a}, hm["test"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-bad", type=int, nargs="+", default=[5, 20])
    a = ap.parse_args()
    rows = []
    for c in a.categories:
        t = time.time()
        rows += run(c, a.model, range(a.seeds), a.n_bad)
        print(f"-- {c} ({time.time() - t:.0f}s)")
        for m, n in dict.fromkeys((r["method"], r["n_bad"]) for r in rows if r["category"] == c):
            s = [r for r in rows if (r["category"], r["method"], r["n_bad"]) == (c, m, n)]
            f = lambda k: f"{100 * np.mean([r[k] for r in s]):5.1f}±{100 * np.std([r[k] for r in s]):.1f}"
            print(f"{m:9s} difettosi={n:2d} AUROC {f('auroc')} persi {f('missed')} falsi scarti {f('false_reject')} pixelAP {f('pixel_ap')}", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for c in a.categories:
        (ROOT / f"results/{c}_{a.model}.json").write_text(json.dumps([r for r in rows if r["category"] == c], indent=1))


if __name__ == "__main__":
    main()
