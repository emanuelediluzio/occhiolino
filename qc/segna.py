"""Segna i difetti sulle proprie foto, nel browser: si trascina un rettangolo sopra ogni difetto.

  python -m qc.segna mio_prodotto        apre http://127.0.0.1:8777

Legge mio_prodotto/difettosi/ e salva una maschera per foto in mio_prodotto/maschere/<nome>.png
"""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from PIL import Image, ImageDraw, ImageOps

from .data import list_photos, mask_path

PAGE = """<!doctype html><html lang="it"><meta charset="utf-8"><title>Segna i difetti</title>
<style>body{font:16px system-ui;margin:24px;background:#f6f6f4;color:#222}canvas{max-width:100%;max-height:72vh;cursor:crosshair;display:block;margin:12px 0}
button{font:inherit;padding:8px 16px;margin-right:8px}</style>
<h1>Segna i difetti</h1><p id="info" aria-live="polite"></p><canvas id="c"></canvas>
<button id="undo">Annulla ultimo</button><button id="save">Salva e prossima</button><button id="skip">Salta</button>
<script>
let names=[],i=0,boxes=[],start=null,cur=null;const im=new Image(),c=document.getElementById('c'),x=c.getContext('2d'),info=document.getElementById('info');
const pos=e=>{const r=c.getBoundingClientRect(),k=v=>Math.min(1,Math.max(0,v));return[k((e.clientX-r.left)/r.width),k((e.clientY-r.top)/r.height)]};
function draw(){x.drawImage(im,0,0);x.lineWidth=Math.max(2,c.width/300);x.strokeStyle='red';for(const b of cur?[...boxes,cur]:boxes)x.strokeRect(b[0]*c.width,b[1]*c.height,(b[2]-b[0])*c.width,(b[3]-b[1])*c.height)}
function show(){boxes=[];cur=null;if(i>=names.length){info.textContent='Finito: tutte le foto sono state viste.';c.hidden=true;return}
info.textContent=`Foto ${i+1} di ${names.length}: ${names[i]}. Trascina un rettangolo su ogni difetto.`;im.src='/foto/'+encodeURIComponent(names[i])}
im.onload=()=>{c.width=im.width;c.height=im.height;draw()};
c.onpointerdown=e=>{start=pos(e);c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{if(start){const p=pos(e);cur=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];draw()}};
c.onpointerup=()=>{if(cur&&cur[2]>cur[0]&&cur[3]>cur[1])boxes.push(cur);start=cur=null;draw()};
document.getElementById('undo').onclick=()=>{boxes.pop();draw()};
document.getElementById('skip').onclick=()=>{if(i<names.length){i++;show()}};
document.getElementById('save').onclick=async()=>{if(i>=names.length)return;if(!boxes.length){info.textContent='Segna almeno un difetto, oppure premi Salta.';return}
const r=await fetch('/salva',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nome:names[i],boxes})});
if(r.ok){i++;show()}else info.textContent='Salvataggio non riuscito.'};
fetch('/elenco').then(r=>r.json()).then(n=>{names=n;show()});
</script></html>"""


def save_mask(folder, name, boxes):
    photo = {p.name: p for p in list_photos(folder / "difettosi")}[name]
    w, h = ImageOps.exif_transpose(Image.open(photo)).size
    m = Image.new("L", (w, h))
    for x0, y0, x1, y1 in boxes:
        ImageDraw.Draw(m).rectangle([x0 * w, y0 * h, x1 * w, y1 * h], fill=255)
    out = mask_path(folder, photo)
    out.parent.mkdir(exist_ok=True)
    m.save(out)
    return out


def handler(folder, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def local(self):  # solo questa pagina, su questo computer
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            photos = {p.name: p for p in list_photos(folder / "difettosi")}
            name = unquote(self.path.removeprefix("/foto/"))
            if not self.local():
                self.reply(b"", "text/plain", 403)
            elif self.path == "/":
                self.reply(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/elenco":
                todo = [n for n, p in photos.items() if not mask_path(folder, p).exists()]
                self.reply(json.dumps(todo).encode(), "application/json")
            elif self.path.startswith("/foto/") and name in photos:
                im = ImageOps.exif_transpose(Image.open(photos[name])).convert("RGB")
                im.thumbnail((1600, 1600))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=92)
                self.reply(buf.getvalue(), "image/jpeg")
            else:
                self.reply(b"", "text/plain", 404)

        def do_POST(self):
            if not self.local() or self.path != "/salva" or self.headers.get("Content-Type") != "application/json":
                return self.reply(b"", "text/plain", 403)
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                save_mask(folder, d["nome"], d["boxes"])
                self.reply(b"{}", "application/json")
            except (KeyError, ValueError, TypeError):
                self.reply(b"", "text/plain", 400)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--port", type=int, default=8777)
    a = ap.parse_args()
    if not list_photos(a.folder / "difettosi"):
        ap.error(f"nessuna foto in {a.folder / 'difettosi'}")
    print(f"Apri http://127.0.0.1:{a.port}  (Ctrl+C per finire)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.folder, a.port)).serve_forever()


if __name__ == "__main__":
    main()
