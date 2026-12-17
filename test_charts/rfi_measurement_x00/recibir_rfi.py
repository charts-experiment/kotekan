#!/usr/bin/env python3
"""Recibe en ms-s00 los datos upcanalizados (4 bits, 21 504 canales, 1,0667 ms) que manda rfi_live.py desde ms-x00.
   python recibir_rfi.py SALIDA [--port 5600] [--horas 24] [--continuo-s 120]
Mira TODO el tiempo, en bloques de 4096 muestras (4,37 s). De la PRIMERA antena guarda:
  estadistica/HHH.npz   por bloque y canal de 0,3 MHz: media, varianza, fracción a fondo de escala y enmascarada; por canal fino, la suma de la hora
  eventos/*.npz         lo más fuerte de cada 10 min, --max-eventos por tipo: banda ancha (toda la banda, ~0,55 s) y angosta (7 canales de 0,3 MHz)
  continuo/HHH.i4       los primeros --continuo-s segundos de cada hora, completos en 4 bits (para pasarlos por pirate y FETCH)
  eventos.csv           todos los eventos, también los que no se guardan; 'antenas' = en cuántas de las otras también aparece
OJO: kotekan resta el nivel medio y divide por el ruido de cada canal (~1 s): una línea constante NO se ve aquí, sus cambios sí."""
import argparse, csv, json, queue, socket, struct, threading, time
from pathlib import Path
import numpy as np
MAGIC, NF, MC, NM = 0xF4BF4B02, 10752, 256, 16
DEC = np.array([[v - 16 if v > 7 else v for v in (b & 15, b >> 4)] for b in range(256)], np.int8)

def lee(c, m):
    k = 0
    while k < len(m):
        n = c.recv_into(m[k:])
        if not n: raise ConnectionError("cerrada")
        k += n

def conexion(c, cola):
    try:
        h = bytearray(12); lee(c, memoryview(h)); mg, _, n = struct.unpack("<III", h)
        if mg != MAGIC: raise ValueError("no es el protocolo de pirate")
        t = bytearray(n); lee(c, memoryview(t)); meta = json.loads(bytes(t).split(b"\0")[0]); s = meta["freq_channels"][0] // NF; nb = len(meta["beam_ids"]); cola.put(("meta", s, meta))
        while True:
            b = bytearray(12 + nb * NF * 132); lee(c, memoryview(b)); mg, seq = struct.unpack("<IQ", b[:12])
            if mg != MAGIC: raise ValueError(f"minichunk sin magic tras seq {seq}")
            cola.put(("dato", s, seq // 81920, np.frombuffer(b, np.uint8, offset=12 + nb * NF * 4).reshape(nb, NF, 128)))
    except Exception as e: cola.put(("fin", repr(e)))
    finally: c.close()

def decod(x): return DEC[x].reshape(*x.shape[:-1], -1)

class Analisis:
    C = ["utc", "tipo", "muestra", "canal_grueso", "ancho_muestras", "z", "antenas", "archivo"]
    def __init__(s, out, a):
        s.o, s.a = out, a; [(out / d).mkdir(parents=True, exist_ok=True) for d in ("estadistica", "eventos", "continuo")]; s.hora = None; s.top = {}; s.t0 = 0; s.f = open(out / "eventos.csv", "a", newline=""); s.w = csv.writer(s.f); s.est = []; s.fino = None; s.n = 0
        if not s.f.tell(): s.w.writerow(s.C)
    def utc(s, mu): return s.t0 / 1e9 + mu * 320 / 3e5
    def cierra_hora(s):
        if s.est: np.savez_compressed(s.o / f"estadistica/{s.hora}.npz", muestra=[e[0] for e in s.est], gruesos=np.array([e[1] for e in s.est], np.float16), finos=s.fino / len(s.est), columnas=["media", "varianza", "fondo_de_escala", "enmascarado"])
        s.est = []; s.fino = None
    def evento(s, mu, tipo, c, an, z, nant, corte):
        vent = int(s.utc(mu) // 600); L = s.top.setdefault((vent, tipo), []); nom = ""
        if len(L) < s.a.max_eventos or z > min(L)[0]:
            nom = f"eventos/{time.strftime('%m%d_%H%M%S', time.gmtime(s.utc(mu)))}_{tipo}_{c}_{mu}.npz"; np.savez(s.o / nom, **corte, muestra=mu, utc=s.utc(mu), z=z, antenas=nant); L.append((z, nom))
            if len(L) > s.a.max_eventos: x = min(L); L.remove(x); (s.o / x[1]).unlink()
        for k in [k for k in s.top if k[0] < vent - 1]: del s.top[k]
        s.w.writerow([time.strftime("%FT%TZ", time.gmtime(s.utc(mu))), tipo, mu, c, an, round(z, 1), nant, nom])
    def bloque(s, m0, X):
        """X [beam, canal, 2048 bytes]; m0: minichunk del primero."""
        mu0 = m0 * MC; h = time.strftime("%m%d_%HUTC", time.gmtime(s.utc(mu0)))
        if h != s.hora: s.cierra_hora(); s.hora = h; s.cont0 = mu0
        if (mu0 - s.cont0) * 320 / 3e5 < s.a.continuo_s:
            with open(s.o / f"continuo/{h}.i4", "ab") as f: f.write(X[0].tobytes())
            with open(s.o / f"continuo/{h}.txt", "a") as f: f.write(f"{mu0}\n")
        B, G = [], []
        for b in range(len(X)):
            bn = np.zeros(4096, np.float32); bm = np.zeros(4096, np.float32); g = np.zeros((672, 256), np.float32); e = np.zeros((672, 4)); fi = np.zeros((2 * NF, 4))
            for k in range(0, 672, 84):
                q = decod(X[b, k * 32:(k + 84) * 32]); ok = q != -8; y = np.where(ok, q, 0).astype(np.float32); n = ok.sum(1); bn += y.sum(0); bm += ok.sum(0)
                cs, cn = y.reshape(84, 32, 256, 16).sum((1, 3)), ok.reshape(84, 32, 256, 16).sum((1, 3)); g[k:k + 84] = cs / np.sqrt(np.maximum(cn, 1))
                if b == 0: nn = np.maximum(n, 1); md = y.sum(1) / nn; fi[k * 32:(k + 84) * 32] = np.stack([md, (y ** 2).sum(1) / nn - md ** 2, (np.abs(y) == 7).sum(1) / nn, 1 - n / 4096], 1)
            if b == 0: e = fi.reshape(672, 32, 4).mean(1); s.est.append((mu0, e)); s.fino = fi if s.fino is None else s.fino + fi
            B.append(bn / np.sqrt(np.maximum(bm, 1))); G.append(g)
        rob = lambda x, ax=None: (x - np.median(x, ax, keepdims=True)) / np.maximum(1.4826 * np.median(np.abs(x - np.median(x, ax, keepdims=True)), ax, keepdims=True), 1.)
        mejor = {}
        for an in (1, 4, 16):                                                                # banda ancha
            Z = [rob(b[:4096 // an * an].reshape(-1, an).sum(1) / np.sqrt(an)) for b in B]
            for i in np.flatnonzero(Z[0] > s.a.umbral):
                j = int(i * an) // 64; z = float(Z[0][i])
                if z > mejor.get(j, (0,))[0]: mejor[j] = (z, int(i * an), an, sum(int(x[i] > 4) for x in Z[1:]))
        ant = -9
        for j in sorted(mejor):
            if j == ant + 1: ant = j; continue                                               # el mismo impulso, en el trozo vecino
            ant = j; z, i, an, na = mejor[j]; i0 = min(max(0, i - 256), 4096 - 512) // 2; s.evento(mu0 + i, "ancha", -1, an, z, na, dict(i4=X[0][:, i0:i0 + 256], inicio=mu0 + 2 * i0))
        Z = [rob(g, 1) for g in G]; E = Z[0].copy()
        for _ in range(20):                                                                  # angosta, celdas de 17 ms x 0,3 MHz
            c, i = np.unravel_index(E.argmax(), E.shape); z = float(E[c, i])
            if z < s.a.umbral_angosta: break
            E[max(0, c - 3):c + 4] = 0; i0 = min(max(0, i * 16 - 64), 4096 - 144) // 2; c0 = max(0, c - 3)
            s.evento(mu0 + int(i) * 16, "angosta", int(c), 16, z, sum(int(x[c, i] > 4) for x in Z[1:]), dict(i4=X[0][c0 * 32:(c + 4) * 32, i0:i0 + 72], inicio=mu0 + 2 * i0, canal0=c0))
        s.f.flush(); s.n += 1

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("out", type=Path); p.add_argument("--ip", default="0.0.0.0"); p.add_argument("--port", type=int, default=5600); p.add_argument("--horas", type=float, default=24)
    p.add_argument("--continuo-s", type=float, default=120); p.add_argument("--max-eventos", type=int, default=5); p.add_argument("--umbral", type=float, default=7.); p.add_argument("--umbral-angosta", type=float, default=8.); p.add_argument("--espera", type=float, default=900, help="sin datos por tantos segundos: termina"); a = p.parse_args()
    cola = queue.Queue(400); srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20); srv.bind((a.ip, a.port)); srv.listen(4)
    def acepta():
        while True: threading.Thread(target=conexion, args=(srv.accept()[0], cola), daemon=True).start()
    threading.Thread(target=acepta, daemon=True).start(); A = Analisis(a.out, a); fin = time.time() + a.horas * 3600; B = {}; nb = None; perd = 0; listo = -1; t_log = 0; print("escuchando", a.port, flush=True)
    def procesa(b):
        nonlocal perd, listo
        X, v = B.pop(b); perd += int((~v).sum()); listo = b; A.bloque(b * NM, X)
    while time.time() < fin:
        try: m = cola.get(timeout=a.espera)
        except queue.Empty: print("sin datos; fin", flush=True); break
        if m[0] == "meta": A.t0 = m[2]["unix_ns_at_seq_0"]; nb = len(m[2]["beam_ids"]); (a.out / f"metadata_{m[1]}.json").write_text(json.dumps(m[2])); print("conectado shard", m[1], "antenas", nb, flush=True); continue
        if m[0] == "fin":
            print("conexión", m[1], flush=True); continue
        _, s, mc, x = m; b = mc // NM
        if b <= listo: perd += 1; continue
        if b not in B: B[b] = (np.full((nb, 2 * NF, 128 * NM), 0x88, np.uint8), np.zeros((2, NM), bool))
        X, v = B[b]; i = mc % NM; X[:, s * NF:(s + 1) * NF, i * 128:(i + 1) * 128] = x; v[s, i] = True
        while B and (B[min(B)][1].all() or max(B) > min(B) + 1): procesa(min(B))
        if time.time() > t_log + 60: t_log = time.time(); print(time.strftime("%F %T"), f"bloques {A.n}, minichunks perdidos {perd}, cola {cola.qsize()}", flush=True)
    for b in sorted(B): procesa(b)
    A.cierra_hora(); print(f"fin: bloques {A.n}, minichunks perdidos {perd}, {sum(q.stat().st_size for q in a.out.rglob('*') if q.is_file())/1e9:.2f} GB", flush=True)
if __name__ == "__main__": main()
