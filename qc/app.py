"""App locale nel browser: carica le foto, segna i difetti, crea il modello, controlla i pezzi.

  python -m qc.app        apre http://127.0.0.1:8778

Ogni prodotto e' una cartella in prodotti/ con buoni/, difettosi/, maschere/ e modello.pt.
Risponde solo a questo computer.
"""
import argparse
import base64
import gc
import io
import json
import re
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from scipy import ndimage

from .data import ROOT, list_photos, mask_path
from .inspect import MIN_BAD, Inspector, fit
from .pagella import evaluate, judge_report, photos_of
from .segna import save_mask

register_heif_opener()
PRODUCTS = ROOT / "prodotti"
PAGE = Path(__file__).with_name("app.html")
KINDS = ("buoni", "difettosi")
MIN_GOOD, MAX_BYTES = 15, 80_000_000

gpu = threading.Lock()  # un solo lavoro alla volta sulla GPU
files = threading.Lock()  # nomi unici durante i caricamenti in parallelo
job = {"prodotto": None, "stato": "fermo", "righe": [], "inizio": 0, "secondi": 0}
loaded = {}  # l'ultimo modello usato: {(percorso, data): Inspector}


class Problem(Exception):
    def __init__(self, text, code=400):
        super().__init__(text)
        self.code = code


def folder_of(name, must_exist=True):
    if not re.fullmatch(r"\w[\w -]{0,39}", name) or name != name.strip():
        raise Problem("Usa solo lettere, numeri, spazi e trattini, al massimo 40 caratteri.")
    d = PRODUCTS / name
    if must_exist and not d.is_dir():
        raise Problem("Questo prodotto non esiste.", 404)
    return d


def photo_of(folder, kind, name):
    hit = {p.name: p for p in list_photos(folder / kind)}.get(name) if kind in KINDS else None
    if not hit:
        raise Problem("Questa foto non esiste.", 404)
    return hit


def busy(name):
    return job["stato"] == "in corso" and job["prodotto"] == name


def check_free(name):
    if busy(name):
        raise Problem("Sto creando il modello: aspetta che finisca per cambiare le foto.", 409)


def read_photo(data):
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise Problem("Il file non è una foto leggibile. Usa JPG, PNG, HEIC, WebP o BMP.") from None


def add_photo(folder, kind, filename, data):
    im = read_photo(data)
    ext = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}.get(im.format)
    if ext is None:  # HEIC e altri formati diventano JPG
        buf = io.BytesIO()
        ImageOps.exif_transpose(im).convert("RGB").save(buf, "JPEG", quality=95)
        data, ext = buf.getvalue(), ".jpg"
    stem = re.sub(r"[^\w-]+", "_", Path(filename).stem).strip("_")[:80] or "foto"
    with files:
        used = {p.stem.lower() for p in list_photos(folder / kind)}  # la maschera ha lo stesso nome della foto
        name, n = stem, 2
        while name.lower() in used:
            name, n = f"{stem}_{n}", n + 1
        (folder / kind).mkdir(exist_ok=True)
        (folder / kind / (name + ext)).write_bytes(data)
    return name + ext


def read_report(folder):
    p = folder / "pagella.json"
    return json.loads(p.read_text()) if p.exists() else None


def make_report(folder):
    log = job["righe"].append
    log("Preparo la pagella, 2-4 minuti: rifaccio il modello più volte e lo provo su foto tenute da parte")
    try:
        r = evaluate(*photos_of(folder))
        tmp = folder / "pagella.tmp"
        tmp.write_text(json.dumps({**r, **judge_report(r)}))
        tmp.replace(folder / "pagella.json")
    except Exception as e:  # il modello e' gia' salvato e resta utilizzabile
        log(f"Pagella non riuscita: {e}")


def describe(folder):
    good, bad = (list_photos(folder / k) for k in KINDS)
    model = folder / "modello.pt"
    paths = [p for k in (*KINDS, "maschere") for p in [folder / k, *(folder / k).glob("[!.]*")] if p.exists()]
    return {"nome": folder.name, "buoni": [p.name for p in good],
            "difettosi": [{"nome": p.name, "segnata": mask_path(folder, p).exists()} for p in bad],
            "modello": model.exists(), "pagella": read_report(folder),
            "cambiato": model.exists() and max((p.stat().st_mtime for p in paths), default=0) > model.stat().st_mtime,
            "min_buoni": MIN_GOOD, "min_difettosi": MIN_BAD}


def boxes_of(folder, photo):
    m = mask_path(folder, photo)
    if not m.exists():
        return []
    a = np.asarray(Image.open(m).convert("L")) > 0
    h, w = a.shape
    return [[c.start / w, r.start / h, c.stop / w, r.stop / h] for r, c in ndimage.find_objects(ndimage.label(a)[0])]


def free_gpu():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def build(folder):
    try:
        with gpu:
            loaded.clear()
            fit(folder, out=folder / "modello.pt", log=job["righe"].append)
            (folder / "pagella.json").unlink(missing_ok=True)  # era del modello precedente
            free_gpu()
            make_report(folder)
        end = "finito"
    except (Exception, SystemExit) as e:
        job["righe"].append(str(e) or type(e).__name__)
        end = "errore"
    free_gpu()
    job["secondi"] = time.time() - job["inizio"]
    job["stato"] = end


def start_build(folder):
    with files:
        if job["stato"] == "in corso":
            raise Problem("Sto già creando un modello. Aspetta che finisca.", 409)
        job.update(prodotto=folder.name, stato="in corso", righe=[], inizio=time.time())
    threading.Thread(target=build, args=(folder,), daemon=True).start()


def data_url(im, kind, **kw):
    buf = io.BytesIO()
    im.save(buf, kind, **kw)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def inspect(folder, data):
    model = folder / "modello.pt"
    if not model.exists():
        raise Problem("Prima crea il modello di questo prodotto.", 409)
    if job["stato"] == "in corso":
        raise Problem("Sto creando un modello. Riprova quando ha finito.", 409)
    im = ImageOps.exif_transpose(read_photo(data)).convert("RGB")
    with gpu, tempfile.TemporaryDirectory() as tmp:
        key = (str(model), model.stat().st_mtime)
        if key not in loaded:
            loaded.clear()
            free_gpu()
            loaded[key] = Inspector(str(model))
        path = Path(tmp) / "foto.png"
        im.save(path, compress_level=1)
        t = time.time()
        r = loaded[key](path)
        ms = round(1000 * (time.time() - t))
        limit = loaded[key].thr
    im.thumbnail((1400, 1400))
    red = np.zeros((*r["defect"].shape, 4), np.uint8)
    red[..., 0], red[..., 1], red[..., 2] = 255, 30, 30
    red[..., 3] = (np.clip(r["defect"], 0, 1) * 165).astype(np.uint8)
    return {"esito": r["verdict"], "nota": r["note"], "punteggio": round(r["score"], 2) if np.isfinite(r["score"]) else None,
            "limite": round(limit, 2), "ms": ms, "foto": data_url(im, "JPEG", quality=88), "zona": data_url(Image.fromarray(red), "PNG")}


def handler(port):
    hosts = (f"127.0.0.1:{port}", f"localhost:{port}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json", code=200, cache="no-store"):
            if kind == "application/json":
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BYTES:
                self.close_connection = True
                raise Problem("La foto supera 80 MB.", 413)
            return self.rfile.read(n)

        def run(self, action):
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            try:
                # solo questa pagina, su questo computer: gli altri siti non possono aggiungere X-Occhiolino
                if self.headers.get("Host") not in hosts or (self.command != "GET" and self.headers.get("X-Occhiolino") != "1"):
                    raise Problem("Richiesta rifiutata.", 403)
                action(parts, {k: v[0] for k, v in parse_qs(url.query).items()})
            except Problem as e:
                self.reply({"errore": str(e)}, code=e.code)
            except (KeyError, ValueError, TypeError, IndexError):
                self.reply({"errore": "Richiesta non valida."}, code=400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.reply({"errore": f"Qualcosa non ha funzionato: {e}"}, code=500)

        def do_GET(self):
            self.run(self.get)

        def do_POST(self):
            self.run(self.post)

        def do_DELETE(self):
            self.run(self.delete)

        def get(self, parts, q):
            if parts == [""]:
                self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif parts == ["prodotti"]:
                dirs = sorted(d for d in PRODUCTS.glob("[!.]*") if d.is_dir())
                self.reply([{"nome": d.name, "modello": (d / "modello.pt").exists()} for d in dirs])
            elif parts == ["lavoro"]:
                sec = time.time() - job["inizio"] if job["stato"] == "in corso" else job["secondi"]
                self.reply({**job, "secondi": round(sec)})
            elif parts[0] == "prodotti" and len(parts) == 2:
                self.reply(describe(folder_of(parts[1])))
            elif parts[0] == "foto" and len(parts) == 4:
                side = 1600 if q.get("grande") else 260
                im = Image.open(photo_of(folder_of(parts[1]), parts[2], parts[3]))
                im.draft("RGB", (side, side))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((side, side))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=88)
                self.reply(buf.getvalue(), "image/jpeg", cache="private, max-age=600")
            elif parts[0] == "difetti" and len(parts) == 3:
                d = folder_of(parts[1])
                self.reply(boxes_of(d, photo_of(d, "difettosi", parts[2])))
            else:
                raise Problem("Pagina inesistente.", 404)

        def post(self, parts, q):
            data = self.body()
            if parts == ["prodotti"]:
                d = folder_of(json.loads(data)["nome"], must_exist=False)
                if d.exists():
                    raise Problem("Esiste già un prodotto con questo nome.", 409)
                for k in KINDS:
                    (d / k).mkdir(parents=True)
                return self.reply({"nome": d.name}, code=201)
            d = folder_of(parts[1])
            if parts[0] == "foto" and len(parts) == 3 and parts[2] in KINDS:
                check_free(d.name)
                self.reply({"nome": add_photo(d, parts[2], q["nome"], data)}, code=201)
            elif parts[0] == "difetti" and len(parts) == 3:
                check_free(d.name)
                boxes = [[min(1.0, max(0.0, float(v))) for v in b] for b in json.loads(data)]
                if not boxes or any(len(b) != 4 or b[2] <= b[0] or b[3] <= b[1] for b in boxes):
                    raise Problem("Segna almeno un difetto.")
                save_mask(d, photo_of(d, "difettosi", parts[2]).name, boxes)
                self.reply({})
            elif parts[0] == "crea" and len(parts) == 2:
                n = len(list_photos(d / "buoni"))
                if n < MIN_GOOD:
                    raise Problem(f"Servono almeno {MIN_GOOD} foto di pezzi buoni: ne hai {n}.")
                start_build(d)
                self.reply({}, code=202)
            elif parts[0] == "controlla" and len(parts) == 2:
                self.reply(inspect(d, data))
            else:
                raise Problem("Pagina inesistente.", 404)

        def delete(self, parts, q):
            if parts[0] != "foto" or len(parts) != 4:
                raise Problem("Pagina inesistente.", 404)
            d = folder_of(parts[1])
            check_free(d.name)
            p = photo_of(d, parts[2], parts[3])
            if parts[2] == "difettosi":
                mask_path(d, p).unlink(missing_ok=True)
            p.unlink()
            self.reply({})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--no-browser", action="store_true", help="non aprire il browser da solo")
    a = ap.parse_args()
    PRODUCTS.mkdir(exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.port))
    url = f"http://127.0.0.1:{a.port}"
    print(f"Occhiolino è aperto su {url}  (Ctrl+C per chiudere)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
