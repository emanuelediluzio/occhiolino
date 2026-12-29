"""Estrae una sola volta le feature DINO (congelato) e le salva in cache."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from transformers import AutoModel

from .data import CATEGORIES, ROOT, grid_for, load_image, load_mask, load_split

LAYERS = (6, 9, 12)
DEFAULT_MODEL = "dinov3-small"


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_backbone(name=DEFAULT_MODEL):
    """name: una cartella di models/, con "+lora" in fondo per la versione rifinita da qc.lora."""
    if name.endswith("+lora"):
        from .lora import LORA, load_lora
        return load_lora(load_backbone(name.removesuffix("+lora")), torch.load(LORA, weights_only=True))
    return AutoModel.from_pretrained(ROOT / "models" / name).eval().to(device())


@torch.inference_mode()
def extract(model, x):
    hs = model(pixel_values=x, output_hidden_states=True).hidden_states
    assert len(hs) == model.config.num_hidden_layers + 1
    norm = model.layernorm if hasattr(model, "layernorm") else model.norm
    skip = 1 + getattr(model.config, "num_register_tokens", 0)  # CLS e registri non sono patch
    return torch.cat([norm(hs[l])[:, skip:] for l in LAYERS], -1)



def extract_tiled(model, x, max_tokens=48):
    """Come extract, ma divide le foto grandi in riquadri e ricompone la griglia intera."""
    p = model.config.patch_size
    rows, cols = x.shape[2] // p, x.shape[3] // p
    cut = lambda n: [round(i * n / k) for k in [-(-n // max_tokens)] for i in range(k + 1)]
    R, C = cut(rows), cut(cols)
    out = []
    for r0, r1 in zip(R, R[1:]):
        line = [extract(model, x[:, :, r0 * p:r1 * p, c0 * p:c1 * p]).unflatten(1, (r1 - r0, c1 - c0))
                for c0, c1 in zip(C, C[1:])]
        out.append(torch.cat(line, 2))
    return torch.cat(out, 1).flatten(1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--limit", type=int, help="solo per misurare la velocita'")
    a = ap.parse_args()
    model = load_backbone(a.model)
    patch = model.config.patch_size
    for cat in a.categories:
        split = load_split(cat)
        items = [(p, *it) for p in split for it in split[p]][: a.limit]
        grid = grid_for(items[0][1])
        t, F, M = time.time(), [], []
        with ThreadPoolExecutor(4) as pool:
            images = pool.map(lambda it: load_image(it[1], grid, patch), items)
            for i in range(0, len(items), 4):
                xs = np.stack([next(images) for _ in items[i:i + 4]])
                F.append(extract(model, torch.from_numpy(xs).to(device())).half().cpu().numpy())
                M += [load_mask(it[2], grid) for it in items[i:i + 4]]
        dt = time.time() - t
        print(f"{a.model} {cat}: {len(items)} foto, griglia {grid}, {len(items) / dt:.1f} foto/s", flush=True)
        if a.limit is None:
            (ROOT / "cache").mkdir(exist_ok=True)
            np.savez(ROOT / f"cache/{cat}_{a.model}.npz", feats=np.concatenate(F), masks=np.stack(M),
                     part=np.array([it[0] for it in items]), label=np.array([it[2] is not None for it in items]),
                     path=np.array([str(it[1]) for it in items]))


if __name__ == "__main__":
    main()
