"""Noche de prueba con ms-x00, trozos de 1,09 s: envía las 6 corridas a ms-s00 en el orden de receptor.sh.

Se ejecuta EN ms-x00, dentro de ~/frb_tests/injector. Antes de cada corrida espera a que el pirate de ms-s00
escuche en el 5000 con la carpeta que toca; al terminar copia run_info.yaml, injections.csv y los tiempos de envío.

    ~/venv-frb/bin/python noche_ms_x00.py --check       # solo revisa, no envía nada
    ~/venv-frb/bin/python noche_ms_x00.py [--desde N]
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SSH = os.environ.get("NOCHE_SSH", "ssh -o BatchMode=yes -o ConnectTimeout=10 charts-ops@192.168.100.2").split()
RUNS = "/mnt/Search/SX_256Beams/runs"
REMOTE = ["--server-ip", "192.168.100.2", "--port", "5000", "--local-ip", "192.168.100.1"]
SETTLE_S = 20
WAIT_S = 3 * 3600
CORRIDAS = [
    ("1_control", ["--variant", "norfi", "--noise-only", "--frames", "2200"]),          # 10 min
    ("2_rfi_sin_frb", ["--variant", "rfi", "--noise-only", "--frames", "26400"]),       # 2 h
    ("3_frb_con_rfi", ["--variant", "rfi"]),                                            # 21 min, 256 FRB
    ("4_frb_rfi_t11c", ["--variant", "rfi"]),                                           # los mismos FRB
    ("5_carga_4", ["--variant", "rfi", "--noise-only", "--frames", "13200"]),           # 1 h
    ("6_carga_8", ["--variant", "rfi", "--noise-only", "--frames", "13200"]),           # 1 h
]


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def listening():
    """Carpeta (relativa a runs/) del pirate que escucha en el 5000 de ms-s00, o None."""
    try:
        r = subprocess.run(SSH + ["pid=$(ss -ltnpH 'sport = :5000' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); "
                                  "[ -n \"$pid\" ] && tr '\\0' ' ' < /proc/$pid/cmdline"],
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return None
    m = re.search(re.escape(RUNS) + r"/(\d{4}-\d\d-\d\d/noche_x00/[^/\s]+)/", r.stdout)
    return m.group(1) if m else None


def check():
    bad = []
    r = subprocess.run(SSH + ["echo ok"], capture_output=True, text=True, timeout=30)
    if r.stdout.strip() != "ok":
        bad.append(f"no entra por ssh a ms-s00: {r.stderr.strip()}")
    for v in ("norfi", "rfi"):
        for s in (0, 1):
            for f in (f"part_a.s{s}.bin", f"pool.s{s}.npy"):
                if not (HERE / f"prep_{v}" / f).exists():
                    bad.append(f"falta prep_{v}/{f}")
    if not list((HERE / "prep_rfi").glob("rfibeam*.npy")):
        bad.append("faltan los beams con RFI (prep_rfi/rfibeam*)")
    rows = (HERE / "schedule.csv").read_text().splitlines()[1:]
    missing = [r.split(",")[1] for r in rows
               if not all((HERE / "prep_rfi" / "frb" / f"{r.split(',')[1]}.s{s}.npy").exists() for s in (0, 1))]
    if missing:
        bad.append(f"faltan {len(missing)} de {len(rows)} FRB preparados con RFI")
    if "--absolute" not in (HERE / "run_injection.py").read_text():
        bad.append("run_injection.py no tiene --absolute")
    else:
        sys.path.insert(0, str(HERE))
        from common import REPO
        kot = REPO / "build/kotekan/kotekan"
        if not kot.exists() or b"frame_start_unix_ns" not in kot.read_bytes():
            bad.append(f"el kotekan de {kot} no tiene el horario absoluto")
    if subprocess.run(["pgrep", "-x", "kotekan"], capture_output=True).returncode == 0:
        bad.append("hay otro kotekan corriendo")
    if subprocess.run(["pgrep", "-f", "run_injection.p[y]"], capture_output=True).returncode == 0:
        bad.append("hay otra inyección corriendo")
    shm, home = (shutil.disk_usage(p).free / 2**30 for p in ("/dev/shm", Path.home()))
    if shm < 15:
        bad.append(f"/dev/shm con solo {shm:.0f} GiB libres (hacen falta ~15)")
    if home < 5:
        bad.append(f"disco con solo {home:.0f} GiB libres")
    log(f"{len(rows)} FRB en el calendario; /dev/shm {shm:.0f} GiB libres; carga {os.getloadavg()[0]:.1f}; "
        f"pirate escucha con: {listening()}")
    for b in bad:
        log(f"PROBLEMA: {b}")
    if not bad:
        log("revisión: todo bien")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true", help="solo dice qué carpeta escucha")
    ap.add_argument("--desde", type=int, default=1)
    ap.add_argument("--hasta", type=int, default=len(CORRIDAS))
    a = ap.parse_args()
    if a.probe:
        print(listening())
        return 0
    if not check():
        return 1
    if a.check:
        return 0
    for name, args in CORRIDAS[a.desde - 1:a.hasta]:
        log(f"{name}: esperando a pirate")
        t0 = time.time()
        while True:
            run = listening()
            if run and run.endswith("/" + name):
                time.sleep(SETTLE_S)
                if listening() == run:
                    break
            if time.time() - t0 > WAIT_S:
                log(f"{name}: pirate no apareció en {WAIT_S // 3600} h; detenido")
                return 1
            time.sleep(5)
        clock = subprocess.run([str(HERE / "clock_offset.sh")], capture_output=True, text=True).stdout
        log(f"{name}: enviando")
        r = subprocess.run([sys.executable, str(HERE / "run_injection.py")] + args + ["--absolute"] + REMOTE,
                           capture_output=True, text=True)
        log(f"{name}: {r.stdout.strip()} {r.stderr.strip()[-300:]}")
        m = re.search(r"done: (\S+)", r.stdout)
        if not m:
            log(f"{name}: no terminó bien; detenido")
            return 1
        krun = Path(m.group(1))
        (krun / "clock_before.txt").write_text(clock)
        files = [krun / f for f in ("run_info.yaml", "injections.csv", "send_timing.csv", "send_timing_minichunks.csv",
                                    "send_timing_summary.txt", "clock_before.txt") if (krun / f).exists()]
        cp = subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + [str(f) for f in files] +
                            [f"charts-ops@192.168.100.2:{RUNS}/{run}/"], capture_output=True, text=True)
        k = (krun / "kotekan.log").read_text(errors="replace")
        errs = [x for x in k.splitlines() if "FATAL" in x or "ERROR" in x][:3]
        log(f"{name}: copia {'ok' if cp.returncode == 0 else cp.stderr.strip()}; "
            f"{k.count('Dropping frame')} tramos descartados; errores: {errs or 'ninguno'}")
    log("las corridas terminaron")
    return 0


if __name__ == "__main__":
    sys.exit(main())
