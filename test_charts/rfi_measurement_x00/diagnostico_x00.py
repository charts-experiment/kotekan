#!/usr/bin/env python3
"""Diagnóstico de ms-x00: SOLO LEE. Qué kotekan corre, cuántas antenas, en qué formato y si se puede capturar RFI sin reiniciar.
   python3 diagnostico_x00.py            (guarda también diagnostico_x00.txt en la carpeta actual)"""
import json, os, re, shutil, subprocess, sys, urllib.request
U = "http://localhost:12048"; L = []
def di(*x): s = " ".join(map(str, x)); print(s); L.append(s)
def sh(c):
    try: return subprocess.run(c, shell=True, text=True, capture_output=True, timeout=15).stdout.strip()
    except Exception as e: return f"({e})"
def get(p):
    try:
        with urllib.request.urlopen(U + p, timeout=8) as r: return json.load(r)
    except Exception as e: return {"_error": str(e)}
di("== equipo"); di(sh("hostname; date; uptime; nproc; free -g | head -2")); di(sh("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv"))
di(sh("df -h | grep -E '^/dev|Filesystem'"))
di("== kotekan"); di(sh("ps -eo pid,user,etime,%cpu,rss,args | grep -i '[k]otekan' | cut -c1-260") or "no hay proceso kotekan")
for pid in sh("pgrep -x kotekan").split():
    d = sh(f"readlink /proc/{pid}/cwd"); di("carpeta de trabajo", d or "(sin permiso; probar con sudo)")
    if d: di("commit", sh(f"git -C '{d}' log -1 --format='%h %ad %s' --date=short"), "rama", sh(f"git -C '{d}' rev-parse --abbrev-ref HEAD"))
di("version", json.dumps(get("/version"))[:400]); cfg = get("/config")
if "_error" in cfg: di("config: no responde:", cfg["_error"])
else:
    CLAVES = ("num_elements", "num_local_freq", "samples_per_data_set", "spectra_per_second", "element_order", "n_channels_per_packet", "local_subbands_per_packet", "num_beams", "max_beams",
              "selected_antennas", "signal_antennas", "num_saved_antennas", "max_capture_seconds", "max_dump_samples", "base_dir", "output_dir", "root_path", "spectra_per_frame", "endpoint", "dpdk_handler", "buffer_depth", "num_polarizations")
    SEC = re.compile("pass|secret|token|key|credential", re.I); et = []
    def ver(o, r=""):
        if isinstance(o, dict):
            if "kotekan_stage" in o: et.append((r, o["kotekan_stage"]))
            for k, v in o.items():
                if k in CLAVES and not SEC.search(k): di(f"  {r}/{k} = {json.dumps(v)[:200]}")
                ver(v, f"{r}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                if isinstance(v, (dict, list)): ver(v, f"{r}[{i}]")
    ver(cfg); di("== etapas"); [di("  ", a, "->", b) for a, b in et]
    t = [a for a, b in et if b == "chartsTriggeredBasebandReadout"]; di("\n== ¿captura por disparo disponible?", "SI " + str(t) if t else "NO: esta config no la incluye")
di("estado de captura:", json.dumps(get("/charts/baseband"))[:600])
b = get("/buffers"); di("== buffers"); [di("  ", k, {x: v[x] for x in ("num_frames", "frame_size", "num_full_frame") if x in v}) for k, v in b.items() if isinstance(v, dict)]
open("diagnostico_x00.txt", "w").write("\n".join(L) + "\n"); print("\nGuardado en", os.path.abspath("diagnostico_x00.txt"))
