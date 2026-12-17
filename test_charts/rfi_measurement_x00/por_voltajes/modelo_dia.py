"""Modelo representativo de RFI a partir de la biblioteca de capturar_rfi.py (se corre al final, en ms-s00).
   python modelo_dia.py BIBLIOTECA SALIDA [--umbral 40]
Agrupa las capturas en estados (canales de 0,3 MHz que cambian > 3 dB) y escribe:
  estados.csv        por estado: capturas, fracción del día, horas, captura representativa
  rfi_dia.npz        por canal: r_p mediana, p10, p90, fracción del día con línea > 10 dB, RFI rápida; tabla hora x canal de 0,3 MHz
  siterfi_<ev>.npz   la captura representativa de cada estado, en el formato que lee SiteRfi (pirate/charts/05_site_rfi)
"""
import argparse, csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from capturar_rfi import NFFT, FREC
PSYS = 4 * np.sqrt(9.375)

def denso(M):
    e = np.zeros(M["forma"], np.float16); e[M["t"], M["f"]] = M["v"]; return e

def main():
    p = argparse.ArgumentParser(); p.add_argument("bib", type=Path); p.add_argument("sal", type=Path); p.add_argument("--umbral", type=int, default=40)
    a = p.parse_args(); a.sal.mkdir(parents=True, exist_ok=True); evs = [f["evento"] for f in csv.DictReader(open(a.bib / "indice.csv"))]; V, RP, H, rap = [], [], [], []
    for e in evs: M = np.load(a.bib / f"modelos/{e}.npz"); V.append(M["rasgos"]); RP.append(M["r_p"]); H.append(float(M["hora"])); rap.append(np.bincount(M["f"], minlength=M["forma"][1]) / M["forma"][0])
    V, RP, rap = np.array(V), np.array(RP), np.array(rap, np.float32); cerca = np.array([(np.abs(V - x) > 3).sum(1) for x in V]) < a.umbral; np.fill_diagonal(cerca, True)
    quedan = np.ones(len(V), bool); est = np.full(len(V), -1); med = []                       # el estado más poblado primero; su centro es la captura con más vecinas
    while quedan.any(): i = int(((cerca & quedan).sum(1) * quedan).argmax()); g = quedan & cerca[i]; est[g] = len(med); med.append(i); quedan &= ~g
    with open(a.sal / "estados.csv", "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(["estado", "capturas", "fraccion_del_dia", "horas_utc", "representativa", "pixeles_rapidos", "canales_linea_10dB"])
        for k, i in enumerate(med):
            g = np.flatnonzero(est == k); M = np.load(a.bib / f"modelos/{evs[i]}.npz")
            w.writerow([k, len(g), round(len(g) / len(V), 3), " ".join(map(str, sorted({int(H[j] // 3600 % 24) for j in g}))), evs[i], round(float(rap[g].mean()), 5), int((M["r_p"] > 9).sum())])
            np.savez(a.sal / f"siterfi_{evs[i]}.npz", frequencies_mhz=FREC, r_p=M["r_p"], sigma_r=M["sigma_r"], e=denso(M), dt_ms=M["dt_ms"], psys_counts=PSYS, peso=len(g) / len(V))
    hh = np.array([int(h // 3600 % 24) for h in H]); lin = RP > 9
    np.savez_compressed(a.sal / "rfi_dia.npz", frequencies_mhz=FREC, r_p_mediana=np.median(RP, 0), r_p_p10=np.percentile(RP, 10, 0), r_p_p90=np.percentile(RP, 90, 0), fraccion_linea_10dB=lin.mean(0), rapida=rap.mean(0), estado=est, hora=H,
                        por_hora=np.array([lin[hh == h].mean(0).reshape(-1, NFFT).mean(1) if (hh == h).any() else np.full(lin.shape[1] // NFFT, np.nan) for h in range(24)], np.float32))
    print(open(a.sal / "estados.csv").read())
if __name__ == "__main__": main()
