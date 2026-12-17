"""Prueba sin kotekan: servidor REST falso que escribe crudos con el formato de BasebandWriter. Escenarios conocidos."""
import http.server, json, sys, threading, time, subprocess, csv
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from capturar_rfi import META
S = Path(sys.argv[1]); RAW, OUT = S / "raw", S / "out"; RAW.mkdir(parents=True, exist_ok=True)
NA, NF, SPF, NFR = 3, 336, 15360, 10; ev = []; rng = np.random.default_rng(1)
(RAW / "baseband_raw_7").mkdir(exist_ok=True); (RAW / "baseband_raw_7/ajeno").write_text("no borrar")
def escena(k): return ["base", "rapida", "micro", "lineas", "base"][min(k, 4)]
def crudo(i, k):
    d = RAW / f"baseband_raw_{i}"; d.mkdir(); (d / "antenna_selection.json").write_text(json.dumps({"schema_version": 1, "selected_antennas": [0, 8, 37]})); e = escena(k); n = SPF * NFR; t = np.arange(n)
    for f0 in (0, 336):
        with open(d / f"baseband_{i}_{f0}", "wb") as f:
            for q in range(NFR):
                x = rng.normal(0, 1.7, (SPF, NF, NA, 2)).astype(np.float32); tt = t[q * SPF:(q + 1) * SPF]
                if f0 == 0: x[:, 100, :, 0] += 4 * np.cos(2 * np.pi * tt * 5.5 / 32)[:, None]; x[:, 100, :, 1] += 4 * np.sin(2 * np.pi * tt * 5.5 / 32)[:, None]
                if e == "lineas" and f0 == 336: x[:, 50:120] *= 2.2
                if e == "micro" and q == 4: x[7000:7010] *= 1.6                                  # 33 us: casi invisible a 1 ms
                if e == "rapida" and f0 == 336 and q == 6: x[4800:8000, 200] *= 3                  # 10,7 ms en un canal de 0,3 MHz (536)
                if e == "impulso" and q == 5: x[3200:3520] *= 1.5
                c = np.clip(np.rint(x), -7, 7).astype(np.int8) & 15
                f.write(META.pack(i, f0, 0, 0, q * SPF, time.time(), 0, 0, q * SPF, SPF, 0, NA, 0)); f.write(((c[..., 0] << 4) | c[..., 1]).astype(np.uint8).tobytes())
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def r(s, o): b = json.dumps(o).encode(); s.send_response(200); s.end_headers(); s.wfile.write(b)
    def do_GET(s): s.r({"events": ev})
    def do_POST(s):
        q = json.loads(s.rfile.read(int(s.headers["Content-Length"]))); crudo(q["event_id"], len(ev)); ev.append({"event_id": q["event_id"], "status": "done"}); s.r({"ok": 1})
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
r = subprocess.run([sys.executable, str(Path(__file__).parent / "capturar_rfi.py"), "--raw", RAW, "--out", OUT, "--url", f"http://127.0.0.1:{srv.server_port}/x", "--cada", "1", "--horas", str(float(sys.argv[2]) / 3600), "--antenas", "0", "37", "--control", "0", "--larga-cada", "30", "--libre-gb", "1"], text=True, capture_output=True); print(r.stdout[-3500:], r.stderr[-1500:])
F = list(csv.DictReader(open(OUT / "indice.csv"))); print([(escena(i), f["estado"][-3:], f["cambio"], f["pixeles_rapidos"], f["impulsos_3us"], f["recortes"], f["fidelidad"], f["mb"], f["tipo"]) for i, f in enumerate(F)])
for i, f in enumerate(F[:4]):
    M = np.load(OUT / f"modelos/{f['evento']}.npz"); kb = (OUT / f"modelos/{f['evento']}.npz").stat().st_size / 1e3
    print(escena(i), f"modelo {kb:.0f} kB", "tono", int(M["r_p"].argmax()), "(3221)", "eventos 3us", M["eventos_3us"].round(1).tolist())
    e = np.zeros(M["forma"], np.float32); e[M["t"], M["f"]] = M["v"]; print("   pixeles rápidos por canal grueso máx:", int(e.reshape(len(e), -1, 32).sum((0, 2)).argmax()), "filas", np.flatnonzero(e.reshape(len(e), -1, 32).sum(2)[:, 536] > 20)[[0, -1]] if escena(i) == "rapida" else "")
    if (OUT / f"eventos/{f['evento']}.npz").exists(): E = np.load(OUT / f"eventos/{f['evento']}.npz"); print("   recortes", E["info"].round(1).tolist()[:3], E["x0"].shape)
print("crudos que quedan:", [p.name for p in RAW.iterdir()])
r = subprocess.run([sys.executable, str(Path(__file__).parent / "modelo_dia.py"), OUT, S / "dia"], text=True, capture_output=True); print(r.stdout, r.stderr[-1500:])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pirate/charts/05_site_rfi")); from site_rfi import SiteRfi
m = sorted((S / "dia").glob("siterfi_*"))[0]; R = SiteRfi(np.load(m)["frequencies_mhz"], model=m); print("SiteRfi acepta el modelo:", R.apply(np.full((256, 21504), 32, np.uint8), 0).shape, "canales con línea:", R.n_visible)
