#!/usr/bin/env python3
"""Biblioteca de RFI del sitio para ms-x00: modelo compacto de cada captura + los eventos relevantes a 3,33 us.

Cada --cada segundos:
 1. Pide a kotekan (chartsTriggeredBasebandReadout) --dur segundos de voltajes y lee los crudos.
 2. Analiza a 3,33 us (672 canales) y a 1,0667 ms (21 504 canales, la resolución de la cadena pirate).
 3. modelos/<ev>.npz, SIEMPRE, en el formato de pirate/charts/05_site_rfi (promedio de las antenas, en potencia del sistema):
      r_p(f), sigma(f)   RFI persistente y ruido por canal (también r_p por antena)
      t, f, v            RFI rápida: solo los pixeles > 5 sigma y sus vecinos > 3 sigma
      lento(17 ms, 0,3 MHz), banda(1 ms)   lo débil que no llega a 5 sigma por pixel, y la potencia de toda la banda
      ocup_fina, eventos_3us               actividad de 3,3 us a 1,7 ms por canal, e impulsos de banda ancha
 4. eventos/<ev>.npz: datos UPCANALIZADOS a su resolución nativa (106,7 us x 9,375 kHz), una antena, alrededor de los
    --max-eventos impulsos de banda ancha (+-10 ms) y ráfagas angostas (+-25 ms) más fuertes.
 5. espectros/<ev>.npy: espectro completo upcanalizado a 1,0667 ms, una antena, de cada estado de RFI nuevo y de una fracción
    --control al azar (1 de 24; con --control 1 se guardan todos, ~85 MB cada uno). uint8: dB sobre el piso = x * 0,15 - 10.
Upcanalización: la de kotekan para la cadena FRB (cudaUpchannelizer_charts_U32_K4, julia/kernels/upchan.jl): PFB x32 de 4
tramos, ventana sinc-Hann. No se guardan voltajes. 'Una antena' = la primera de --antenas; las demás solo entran al modelo.
 6. Borra los crudos que pidió (nunca otros eventos). Si llega a --max-gb o a --libre-gb deja de guardar 4 y 5, no los modelos.
Al final del día: modelo_dia.py agrupa las capturas en estados representativos.
Solo numpy y biblioteca estándar.
  Ver estado sin capturar:    python3 capturar_rfi.py --raw DIR --out DIR --estado
  Procesar crudos que ya hay: python3 capturar_rfi.py --raw DIR --out DIR --evento ID   (no los borra)
"""
import argparse, csv, json, os, re, shutil, struct, sys, time, urllib.request
from pathlib import Path
import numpy as np

META = struct.Struct("<QQQQQdddqqQii")                         # BasebandMetadata, 96 bytes (convert_baseband_raw2h5.py)
NFFT, NINT, FS = 32, 10, 300000.0
LUT = np.array([v - 16 if v > 7 else v for v in range(16)], np.float32)
CLUT = (LUT[np.arange(256) >> 4] + 1j * LUT[np.arange(256) & 15]).astype(np.complex64)
_s = (2 * np.arange(4 * NFFT) - (4 * NFFT - 1)) / (8 * NFFT)                                     # ventana y centrado de canales de upchan.jl
PFB = (np.cos(np.pi * _s) ** 2 * np.sinc(4 * _s) * np.exp(2j * np.pi * (NFFT - 1) / 2 * np.arange(4 * NFFT) / NFFT)).astype(np.complex64)
FREC = (300 + .3 * np.arange(672)[:, None] + .3 / NFFT * (np.arange(NFFT) - (NFFT - 1) / 2)).ravel()           # MHz, centros de los canales finos

def upcanaliza(v):
    """v [canal, t] complejo -> potencia [canal, espectro, 32], uno cada 32 muestras (106,7 us), frecuencia ascendente."""
    n = v.shape[1] // NFFT; v = v[:, :n * NFFT].reshape(len(v), n, NFFT); y = sum(v[:, k:n - 3 + k] * PFB[k * NFFT:(k + 1) * NFFT] for k in range(4))
    z = np.fft.fft(y, axis=-1); return (z.real ** 2 + z.imag ** 2).astype(np.float32)

POT = (np.abs(CLUT) ** 2).astype(np.float32)
NOMBRE = re.compile(r"^baseband_(\d+)_(\d+)(?:\.data)?$")

def rest(url, payload=None):
    q = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=10) as r: return json.load(r)

def pedir(a, ev, dur):
    rest(a.url, {"event_id": ev, "duration_seconds": dur, "mode": "next"}); t = time.monotonic()
    while time.monotonic() - t < a.espera + 4 * dur:
        for e in rest(a.url).get("events", []):
            if e["event_id"] == ev and e["status"] in ("done", "error"):
                if e["status"] == "error": raise RuntimeError(f"kotekan: {e}")
                return
        time.sleep(1)
    raise RuntimeError("kotekan no terminó la captura a tiempo")

def leer_flujo(path, nf, spf):
    """(memmap [cuadros, tiempo, frec, ant], metadatos, válidas por cuadro) de un archivo de BasebandWriter."""
    with open(path, "rb") as f: m0 = META.unpack(f.read(META.size))
    na = m0[11]; reg = META.size + spf * nf * na; n, r = divmod(path.stat().st_size, reg)
    if r or not n: raise RuntimeError(f"{path}: tamaño no calza con {spf} espectros x {nf} canales x {na} antenas")
    d = np.memmap(path, np.uint8, "r").reshape(n, reg)
    return d[:, META.size:].reshape(n, spf, nf, na), m0, [META.unpack(d[i, :META.size].tobytes())[9] for i in range(n)]

def elegir(carpeta, antenas):
    """Columna de cada antena lógica pedida en los crudos (antenna_selection.json de BasebandWriter)."""
    j = next((p for p in (carpeta / "antenna_selection.json", carpeta.parent / "antenna_selection.json") if p.exists()), None)
    if j is None: print(f"aviso: sin antenna_selection.json; --antenas se toma como columnas", flush=True); return list(antenas)
    s = json.loads(j.read_text())["selected_antennas"]; f = [x for x in antenas if x not in s]
    if f: raise RuntimeError(f"antenas {f} no están en la captura; hay {s}")
    return [s.index(x) for x in antenas]

def espectro(carpeta, nf, spf, antenas):
    """Potencia [ant, tiempo, 21504] en 1,0667 ms y canales en frecuencia ascendente, más hora, saturación y relleno."""
    fl = sorted(((int(m.group(2)), p) for p in carpeta.iterdir() if (m := NOMBRE.match(p.name))))
    if not fl: raise RuntimeError(f"{carpeta}: sin crudos")
    D = {f0: leer_flujo(p, nf, spf) for f0, p in fl}
    ns = min(sum(v) for _, _, v in D.values()); nt = (ns // NFFT - 3) // NINT; col = elegir(carpeta, antenas); na = len(col)
    P = np.zeros((na, nt, len(fl) * nf * NFFT), np.float32); sat = np.zeros(na); cero = np.zeros(na); tot = 0
    for i, (f0, _) in enumerate(fl):
        X, _, val = D[f0]; x = np.concatenate([X[j, :v][:, :, col] for j, v in enumerate(val)])[: (nt * NINT + 3) * NFFT]      # [t, f, a]
        for a in range(na):
            y = x[:, :, a]; h, l = y >> 4, y & 15
            sat[a] += ((h == 7) | (h == 9) | (l == 7) | (l == 9)).mean(); cero[a] += (y == 0).mean()
            for k in range(0, nf, 28):                                                       # bloques: poca memoria
                p = upcanaliza(CLUT[y[:, k:k + 28]].T).reshape(-1, nt, NINT, NFFT).sum(2)                     # [f, nt, 32]
                P[a, :, (i * nf + k) * NFFT:(i * nf + k + p.shape[0]) * NFFT] = p.transpose(1, 0, 2).reshape(nt, -1)
        tot += 1
    return P, next(iter(D.values()))[1][5], sat / tot, cero / tot

def finas(carpeta, nf, spf, antenas, umbral_z=8.0, separa=300):
    """Análisis a la resolución nativa (3,33 us, 672 canales de 0,3 MHz). Devuelve:
    ocup  [ant, 4 anchos, canal]: fracción de ventanas de 1, 8, 64 y 512 muestras (3,3 us a 1,7 ms) sobre el nivel que el
          ruido gaussiano pasa 1 vez en 10^7. Con 4+4 bits la ventana de 1 muestra casi no puede llegar (satura en +-7).
    eventos: impulsos de banda ancha (suma de los 672 canales, mediana de antenas) a 3,33 us: muestra, ancho, z máximo."""
    fl = sorted(((int(m.group(2)), p) for p in carpeta.iterdir() if (m := NOMBRE.match(p.name)))); D = [leer_flujo(p, nf, spf) for _, p in fl]; col = elegir(carpeta, antenas)
    W = {1: 16.118, 8: 4.163, 64: 1.841, 512: 1.244}; n = min(len(d[2]) for d in D); oc = np.zeros((len(col), len(W), nf * len(D))); nv = 0; banda = []
    for j in range(n):
        v = min(d[2][j] for d in D) // 512 * 512; b = 0
        if not v: continue
        for i, (X, _, _) in enumerate(D):
            x = POT[X[j, :v][:, :, col]]; x /= np.median(x.reshape(-1, 512, nf, len(col)).mean(1), 0) + 1e-6; b = b + x.sum(1)      # [t, canal, ant]
            for k, (w, u) in enumerate(W.items()): oc[:, k, i * nf:(i + 1) * nf] += (x.reshape(-1, w, nf, len(col)).mean(1) > u).sum(0).T * w
        banda.append(b / (nf * len(D))); nv += v
        if v < spf: break                                                                    # último cuadro parcial: termina el tramo continuo
    B = np.median(np.concatenate(banda), 1); m = np.median(B); z = (B - m) / (1.4826 * np.median(np.abs(B - m)) + 1e-9)
    i = np.flatnonzero(z > umbral_z); ev = []
    for g in np.split(i, np.flatnonzero(np.diff(i) > separa) + 1) if len(i) else []: ev.append((int(g[0]), int(g[-1] - g[0] + 1), float(z[g].max())))
    return oc / max(nv, 1), np.array(ev, np.float64).reshape(-1, 3)

def resumen(P):
    """Por antena y canal: nivel (mediana), sigma robusto/nivel, curtosis y fracción de muestras > 5 sigma."""
    r = dict(nivel=[], sigma=[], curtosis=[], ocupacion=[])
    for p in P:                                                                              # de a una antena y por bloques: poca memoria
        for k in range(0, p.shape[1], 2688):
            x = p[:, k:k + 2688]; med = np.median(x, 0); s = 1.4826 * np.median(np.abs(x - med), 0) + 1e-9; z = (x - x.mean(0)) / (x.std(0) + 1e-9)
            for n, v in (("nivel", med), ("sigma", s / (med + 1e-9)), ("curtosis", (z ** 4).mean(0) - 3), ("ocupacion", (x > med + 5 * s).mean(0))): r[n].append(v)
    return {k: np.concatenate(v).reshape(len(P), -1) for k, v in r.items()}

def rasgos(R):
    """Vector para comparar capturas, por canal de 0,3 MHz (mediana de antenas): línea sobre la banda (dB), variación y
    actividad rápida. Unidades ~ dB; la ganancia común de la antena se resta."""
    na, nc = R["nivel"].shape; n = nc // NFFT
    db = 10 * np.log10(R["nivel"].reshape(na, n, NFFT).max(2) + 1e-6); db -= np.median(db, 1, keepdims=True)
    var = 10 * np.log10(np.median(R["sigma"].reshape(na, n, NFFT), 2) + 1e-6)
    oc = 10 * np.log10(R["ocupacion"].reshape(na, n, NFFT).mean(2) + 1e-3)
    return np.concatenate([np.median(x, 0) for x in (db, var - np.median(var, 1, keepdims=True), oc)]).astype(np.float32)

def distancia(v, L):
    """Canales de 0,3 MHz (de los 3 rasgos) que cambian más de 3 dB respecto de la captura guardada más parecida."""
    return min(((int((np.abs(v - x) > 3).sum()), k) for k, x in L.items()), default=(v.size, None))

def corre(x, w, fn):
    return fn(np.lib.stride_tricks.sliding_window_view(np.pad(x, w, mode="reflect"), 2 * w + 1), axis=-1)

def piso(med):
    """Nivel sin RFI de una antena: banda suave (mediana móvil sin los canales con líneas) x forma del canal de 0,3 MHz."""
    m = np.maximum(med, 1e-3).reshape(-1, NFFT); S = np.median(m / np.median(m, 1, keepdims=True), 0); L = np.median(m / S, 1); B = corre(L, 25, np.median)
    for _ in range(4):
        B = corre(np.where(L < 1.1 * B, L, np.nan), 25, np.nanmedian); B = np.where(np.isfinite(B), B, np.nanmin(B))
    return (corre(B, 5, np.mean)[:, None] * S).ravel().astype(np.float32)

def modelo(P, nivel):
    """Modelo compacto de P [ant, t, canal]: mismo algoritmo que 02_rfi_model.py, con lo rápido guardado disperso."""
    na, nt, nc = P.shape; rp_a = np.zeros((na, nc), np.float32); r = np.zeros((nt, nc), np.float32)
    for a in range(na): q = piso(nivel[a]); rp_a[a] = nivel[a] / q - 1; r += (P[a] / q - 1) / na
    rp = np.concatenate([np.median(r[:, k:k + 2688], 0) for k in range(0, nc, 2688)]); r -= rp
    sg = np.concatenate([1.4826 * np.median(np.abs(r[:, k:k + 2688]), 0) for k in range(0, nc, 2688)]) + 1e-6
    n = nt // 16 * 16; cel = lambda y: y[:n].reshape(-1, 16, nc // NFFT, NFFT).mean((1, 3)); real = cel(r)
    debil = r > 3 * sg; m = r > 5 * sg
    for _ in range(40):                                                                      # crece por vecinos (4) dentro de lo débil
        g = m.copy(); g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]; g &= debil
        if g.sum() == m.sum(): break
        m = g
    t, f = np.nonzero(m); v = r[t, f]; banda = r.mean(1); r[t, f] = 0; lento = cel(r); r[:] = 0; r[t, f] = np.minimum(v, 6e4).astype(np.float16)
    fid = np.corrcoef(real.ravel(), (cel(r) + lento.astype(np.float16)).ravel())[0, 1]                # lo guardado contra el espectro completo, a 17 ms x 0,3 MHz
    return dict(r_p=rp.astype(np.float32), sigma_r=sg.astype(np.float16), r_p_por_antena=rp_a.astype(np.float16), t=t.astype(np.uint16), f=f.astype(np.uint16), v=np.minimum(v, 6e4).astype(np.float16),
                lento=lento.astype(np.float16), banda=banda.astype(np.float16), forma=np.array([nt, nc]), fidelidad=fid)

def en_db(P, piso=None):
    piso = np.median(P, 0) if piso is None else piso
    return np.clip(np.rint((10 * np.log10(np.maximum(P, 1e-9) / np.maximum(piso, 1e-9)) + 10) / .15), 0, 255).astype(np.uint8)

def recortes(carpeta, nf, spf, antenas, ev3, M, maximo):
    """Lo más fuerte, upcanalizado a 106,7 us: banda ancha (toda la banda, +-10 ms) y ráfagas angostas (7 canales de 0,3 MHz,
    +-25 ms). Cada recorte: [espectro, canal fino], uint8 en pasos de 0,15 dB (dB = x * 0,15 - 10, sobre la mediana del canal)."""
    fl = sorted(((int(m.group(2)), p) for p in carpeta.iterdir() if (m := NOMBRE.match(p.name)))); D = [leer_flujo(p, nf, spf) for _, p in fl]; col = elegir(carpeta, antenas)
    ns = min(sum(d[2]) for d in D); sal = {}; info = []
    def corta(i0, i1, c0, c1):
        o = np.zeros((i1 - i0, c1 - c0, len(col)), np.uint8)
        for i, (X, _, _) in enumerate(D):
            a, b = max(c0, i * nf), min(c1, (i + 1) * nf)
            if a >= b: continue
            for q in range(i0 // spf, (i1 - 1) // spf + 1):
                u, w = max(i0, q * spf), min(i1, (q + 1) * spf); o[u - i0:w - i0, a - c0:b - c0] = X[q, u - q * spf:w - q * spf, a - i * nf:b - i * nf][:, :, col]
        return en_db(upcanaliza(CLUT[o[:, :, 0]].T).transpose(1, 0, 2).reshape((i1 - i0) // NFFT - 3, -1))
    def pone(tipo, i0, i1, c0, c1, fuerza): k = len(info); sal[f"x{k}"] = corta(i0, i1, c0, c1); info.append((tipo, i0, c0, fuerza))
    for i, ancho, z in sorted(ev3.tolist(), key=lambda e: -e[2])[:maximo]: pone(0, max(0, int(i) - 3000), min(ns, int(i + min(ancho, 3000)) + 3000), 0, nf * len(D), z)
    nt, nc = M["forma"]; b = (M["t"].astype(int) // 16) * (nc // NFFT) + M["f"].astype(int) // NFFT                                              # energía por celda de 17 ms x 0,3 MHz
    E = np.bincount(b, M["v"].astype(float), minlength=(nt // 16 + 1) * (nc // NFFT)).reshape(-1, nc // NFFT); E -= np.median(E, 0)               # lo que siempre está no es un evento
    for _ in range(maximo):
        q, c = np.unravel_index(E.argmax(), E.shape)
        if E[q, c] <= 5: break
        i = int((q + .5) * 16 * NFFT * NINT); pone(1, max(0, i - 7500), min(ns, i + 7500), max(0, c - 3), min(nc // NFFT, c + 4), float(E[q, c])); E[:, max(0, c - 3):c + 4] = 0
    return sal, np.array(info, np.float64).reshape(-1, 4)                                    # (0 banda ancha / 1 angosta, primera muestra, primer canal, fuerza)

class Biblioteca:
    C = ["evento", "utc", "tipo", "estado", "cambio", "pixeles_rapidos", "impulsos_3us", "recortes", "fidelidad", "saturacion", "ceros", "mb"]
    def __init__(s, out):
        s.d = out; [(out / x).mkdir(parents=True, exist_ok=True) for x in ("modelos", "eventos", "espectros")]; s.idx = out / "indice.csv"
        s.filas = list(csv.DictReader(open(s.idx))) if s.idx.exists() else []
        s.L = {f["evento"]: np.load(out / f"modelos/{f['evento']}.npz")["rasgos"] for f in s.filas if f["estado"] == f["evento"]}      # primera captura de cada estado
    def gb(s): return sum(p.stat().st_size for p in s.d.rglob("*.np[yz]")) / 1e9
    def cabe(s, falta, a): return s.gb() + falta <= a.max_gb and shutil.disk_usage(s.d).free / 1e9 - falta >= a.libre_gb
    def agrega(s, ev, P, hora, sat, cero, a, rng, tipo, crudo):
        R = resumen(P); v = rasgos(R); n, par = distancia(v, s.L); est = str(ev) if n >= a.umbral else par; oc, ev3 = finas(crudo, a.nf, a.spf, a.antenas); M = modelo(P, R["nivel"])
        if est == str(ev): s.L[est] = v
        np.savez_compressed(s.d / f"modelos/{ev}.npz", rasgos=v, hora=hora, antenas=a.antenas, nivel=R["nivel"][0].astype(np.float32), curtosis=R["curtosis"][0].astype(np.float16), ocup_fina=oc.astype(np.float32), eventos_3us=ev3, dt_ms=NFFT * NINT / FS * 1e3, **M)
        nr = 0
        if s.cabe(.1, a):
            x, info = recortes(crudo, a.nf, a.spf, a.antenas[:1], ev3, M, a.max_eventos); nr = len(info)
            if nr: np.savez(s.d / f"eventos/{ev}.npz", info=info, **x)
        if (est == str(ev) or rng.random() < a.control) and s.cabe(P[0].size / 1e9, a): np.save(s.d / f"espectros/{ev}.npy", en_db(P[0], piso(R["nivel"][0]))); tipo += "+espectro"
        mb = sum(p.stat().st_size for p in s.d.glob(f"*/{ev}.np[yz]")) / 1e6
        s.filas.append(dict(evento=str(ev), utc=time.strftime("%FT%TZ", time.gmtime(hora)), tipo=tipo, estado=est, cambio=n, pixeles_rapidos=round(len(M["t"]) / M["forma"].prod(), 5), impulsos_3us=len(ev3), recortes=nr, fidelidad=round(float(M["fidelidad"]), 4),
                            saturacion=" ".join(f"{x:.3f}" for x in sat), ceros=" ".join(f"{x:.3f}" for x in cero), mb=round(mb, 1)))
        t = s.idx.with_suffix(".tmp")
        with open(t, "w", newline="") as f: w = csv.DictWriter(f, s.C); w.writeheader(); w.writerows(s.filas)
        os.replace(t, s.idx); return s.filas[-1]

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True, help="root_path del BasebandWriter (output_dir de kotekan)"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", default="http://localhost:12048/charts/baseband"); p.add_argument("--cada", type=float, default=300); p.add_argument("--dur", type=float, default=4.2)
    p.add_argument("--horas", type=float, default=24); p.add_argument("--max-gb", type=float, default=100); p.add_argument("--libre-gb", type=float, default=100, help="nunca dejar menos que esto libre")
    p.add_argument("--umbral", type=int, default=40, help="canales de 0,3 MHz que deben cambiar > 3 dB para abrir un estado nuevo"); p.add_argument("--control", type=float, default=1 / 24, help="fracción al azar con espectro completo")
    p.add_argument("--max-eventos", type=int, default=5, help="recortes de voltajes por captura, de cada tipo")
    p.add_argument("--larga-cada", type=float, default=0, help="además, una captura larga cada tantos segundos (0 = ninguna)")
    p.add_argument("--larga-dur", type=float, default=20)
    p.add_argument("--espera", type=float, default=180); p.add_argument("--nf", type=int, default=336); p.add_argument("--spf", type=int, default=15360)
    p.add_argument("--antenas", type=int, nargs="+", default=[0, 4, 32, 37], help="antenas lógicas a procesar (de las que graba kotekan)")
    p.add_argument("--evento", type=int, help="procesa un evento ya grabado; no pide nada a kotekan ni borra"); p.add_argument("--estado", action="store_true"); a = p.parse_args()
    if a.estado: print(json.dumps(rest(a.url), indent=1)); print(f"crudos en {a.raw}: {a.raw.is_dir()}; libre en --out: {shutil.disk_usage(a.out if a.out.exists() else a.out.parent).free/1e9:.0f} GB"); return
    B = Biblioteca(a.out); rng = np.random.default_rng(); fin = time.time() + a.horas * 3600; fallas = 0; prox = time.time() + a.larga_cada
    while True:
        t0 = time.time(); larga = bool(a.larga_cada) and t0 >= prox; prox += a.larga_cada * larga; ev = a.evento or int(t0); d = a.raw / f"baseband_raw_{ev}"
        try:
            if not a.evento: pedir(a, ev, a.larga_dur if larga else a.dur)
            f = B.agrega(ev, *espectro(d, a.nf, a.spf, a.antenas), a, rng, "larga" if larga else "corta", d); fallas = 0
            print(time.strftime("%F %T"), f, f"{time.time()-t0:.0f} s", f"{B.gb():.2f} GB", flush=True)
        except Exception as e:
            fallas += 1; print(time.strftime("%F %T"), "FALLA", ev, repr(e), flush=True)
            if a.evento or fallas >= 5: sys.exit(1)
        finally:
            if not a.evento and d.is_dir(): shutil.rmtree(d)                                # solo el evento pedido recién aquí
        if a.evento or time.time() >= fin: return
        time.sleep(max(0, a.cada - (time.time() - t0)))
if __name__ == "__main__": main()
