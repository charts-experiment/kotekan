"""Timing run for ms-s00 (2026-12-03_x00_timing): noise only, 10 min (2200 minichunks = 275 chunks), absolute send
schedule. Measures the clock offset before and after, then copies run_info.yaml, send_timing*.csv and clock_*.txt.

    setsid nohup ~/venv-frb/bin/python campaign_20261203_timing.py > <camp>/campaign.out 2>&1 &
"""

import re
import subprocess
import time
from pathlib import Path

from campaign import HERE, PIRATE_RUNS, PY, REMOTE, SETTLE_S, listening_run, log

CAMP = Path.home() / "frb_tests" / "campanas" / "2026-12-03_timing_ritmo_absoluto"
WANT = "2026-12-03_x00_timing"
WAIT_S = 3 * 3600


def clock(path):
    path.write_text(subprocess.run([str(HERE / "clock_offset.sh")], capture_output=True, text=True).stdout)
    log(f"reloj -> {path.name}: {path.read_text().strip().splitlines()[-1]}")


def main():
    log(f"[{WANT}] esperando que pirate escuche en el 5000 con {WANT}")
    t0 = time.time()
    while listening_run() != WANT:
        if time.time() - t0 > WAIT_S:
            log(f"[{WANT}] no apareció en {WAIT_S // 3600} h: detenido")
            return
        time.sleep(5)
    log(f"[{WANT}] pirate escuchando; mido el reloj y espero {SETTLE_S} s")
    clock(CAMP / "clock_before.txt")
    time.sleep(max(0, SETTLE_S - (time.time() - t0)))
    if listening_run() != WANT:
        log(f"[{WANT}] pirate dejó de escuchar: detenido")
        return
    log(f"[{WANT}] lanzando")
    r = subprocess.run([PY, str(HERE / "run_injection.py"), "--variant", "norfi", "--noise-only", "--frames", "2200",
                        "--absolute"] + REMOTE, capture_output=True, text=True)
    log(f"[{WANT}] {r.stdout.strip()} {r.stderr.strip()[-300:]}")
    clock(CAMP / "clock_after.txt")
    m = re.search(r"done: (\S+)", r.stdout)
    if not m:
        log(f"[{WANT}] la corrida no terminó bien")
        return
    krun = Path(m.group(1))
    for f in ("clock_before.txt", "clock_after.txt"):
        (krun / f).write_text((CAMP / f).read_text())
    files = [krun / f for f in ("run_info.yaml", "send_timing.csv", "send_timing_minichunks.csv",
                                "send_timing_summary.txt", "clock_before.txt", "clock_after.txt")]
    cp = subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + [str(f) for f in files] +
                        [f"charts-ops@192.168.100.2:{PIRATE_RUNS}/{WANT}/"], capture_output=True, text=True)
    log(f"[{WANT}] archivos copiados: {'ok' if cp.returncode == 0 else cp.stderr.strip()}")
    k = (krun / "kotekan.log").read_text(errors="replace")
    errs = [l for l in k.splitlines() if "FATAL" in l or "ERROR" in l][:5]
    log(f"[{WANT}] Kotekan: {len(re.findall(r'Dropping frame', k))} frames descartados, errores: {errs or 'ninguno'}")
    log(f"[{WANT}] resumen del envío:\n" + (krun / "send_timing_summary.txt").read_text())
    (CAMP / "1_timing_ruido_10min_kotekan").symlink_to(krun)
    (CAMP / "1_timing_ruido_10min_pirate.txt").write_text(f"ms-s00:{PIRATE_RUNS}/{WANT}\n")
    log("listo")


if __name__ == "__main__":
    main()
