"""Foglio riassuntivo: foto di test, difetto vero (verde) e zona indicata dal modello (rosso)."""
import numpy as np
from PIL import Image, ImageDraw

from .data import CATEGORIES, ROOT, load_split
from .inspect import Inspector, overlay

W, H = 420, 330


def main():
    sheet = Image.new("RGB", (W * 4, H * len(CATEGORIES)), "white")
    d = ImageDraw.Draw(sheet)
    for r, cat in enumerate(CATEGORIES):
        insp, test = Inspector(cat), load_split(cat)["test"]
        for k, (p, m) in enumerate((test[-1], test[-2])):  # stesse foto della prova, non scelte dopo
            res = insp(p)
            im = Image.open(p).convert("RGB")
            mask = np.asarray(Image.open(m)) > 0
            a = np.asarray(im).copy()
            a[mask] = (a[mask] * 0.3 + np.array([0, 255, 0]) * 0.7).astype(np.uint8)
            for j, x in enumerate((Image.fromarray(a), overlay(p, res["defect"]))):
                x.thumbnail((W - 8, H - 28))
                sheet.paste(x, ((2 * k + j) * W + 4, r * H + 24))
                d.text(((2 * k + j) * W + 6, r * H + 6), f"{cat}: difetto vero" if j == 0 else f"modello: {res['verdict']} {res['score']:.1f}", fill="black")
    sheet.save(ROOT / "results/esempi.jpg", quality=90)


if __name__ == "__main__":
    main()
