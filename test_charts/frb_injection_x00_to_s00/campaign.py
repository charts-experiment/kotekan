"""Runs the injection campaign against pirate on ms-s00 without manual coordination.

For each run, in order: wait for a NEW pirate run directory on ms-s00 and for pirate to listen on
192.168.100.2:5000 (checked only with `ss -ltn`), wait SETTLE_S more, run run_injection.py, then copy
injections.csv and run_info.yaml into that pirate run directory. Before the first run: wait for the rfi
preparation and calibrate rawFileRead's frame period on loopback.

    ~/venv-frb/bin/python campaign.py
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from common import HERE, MC_S

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "charts-ops@192.168.100.2"]
PIRATE_RUNS = "/mnt/Search/SX_256Beams/runs"
SETTLE_S = 45
WAIT_PIRATE_S = 90 * 60
TARGET_MS = MC_S * 1e3
PY = sys.executable
RUNS = [
    ("solo ruido, sin RFI", ["--variant", "norfi", "--noise-only", "--frames", "660"]),
    ("ruido + 64 FRB, sin RFI", ["--variant", "norfi"]),
    ("ruido + 64 FRB, con RFI + m1", ["--variant", "rfi"]),
]
LABELS = ["1_solo_ruido_sin_rfi", "2_256frb_sin_rfi", "3_256frb_con_rfi_m1"]   # one per RUNS entry
CAMP = Path.home() / "frb_tests" / "campanas" / "2026-12-01_256frb_con_dither"
REMOTE = ["--server-ip", "192.168.100.2", "--port", "5000", "--local-ip", "192.168.100.1"]
LOG = open(HERE / "campaign.log", "a", buffering=1)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def ssh(cmd, timeout=30):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)


def pirate_runs():
    r = ssh(f"ls -1 {PIRATE_RUNS}")
    return {x for x in r.stdout.split() if (x.startswith("20") and not x.endswith((".out", ".log", ".sh", ".csv")))}


def listening():
    return "192.168.100.2:5000" in ssh("ss -ltn").stdout


def listening_run():
    """Run directory of the pirate_frb that listens on 192.168.100.2:5000 (from its server config path), or None."""
    r = ssh("pid=$(ss -ltnpH 'sport = :5000' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); "
            "[ -n \"$pid\" ] && tr '\\0' ' ' < /proc/$pid/cmdline")
    m = re.search(re.escape(PIRATE_RUNS) + r"/([^/\s]+)/", r.stdout)
    return m.group(1) if m else None


def calibrate(period_us):
    for it in range(3):
        sink = subprocess.Popen([PY, str(HERE / "sink.py"), "--variant", "norfi", "--noise-only", "--port", "5500"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(2)
        subprocess.run([PY, str(HERE / "run_injection.py"), "--variant", "norfi", "--noise-only",
                        "--frames", "150", "--frame-period-us", str(period_us)], check=True,
                       stdout=subprocess.DEVNULL)
        out = sink.communicate(timeout=120)[0]
        periods = [float(x) for x in re.findall(r'"period_ms": ([\d.]+)', out)]
        measured = sum(periods) / len(periods)
        log(f"calibración {it}: frame_period_us={period_us} -> {measured:.1f} ms por minichunk (objetivo {TARGET_MS:.2f})")
        if abs(measured - TARGET_MS) < 1.5:
            break
        period_us = int(period_us + (TARGET_MS - measured) * 1000)
    return period_us


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", action="append", default=[], help="pirate run directory already used (repeatable)")
    ap.add_argument("--from-run", type=int, default=0, help="index in RUNS to start from")
    ap.add_argument("--period-us", type=int, help="skip the loopback calibration")
    a = ap.parse_args()
    used = set(a.used)
    period = a.period_us or calibrate(185000)
    log(f"ritmo: frame_period_us={period}; corridas de pirate ya usadas: {sorted(used) or 'ninguna'}")
    for label, (name, args) in list(zip(LABELS, RUNS))[a.from_run:]:
        if "rfi" in args:
            while "done in" not in (HERE / "prep_rfi.log").read_text():
                time.sleep(15)
            log("preparación con RFI lista")
        log(f"[{name}] esperando una corrida nueva de pirate escuchando en el 5000")
        t0 = time.time()
        new = None
        while time.time() - t0 < WAIT_PIRATE_S:
            run = listening_run()
            if run and run not in used:
                new = run
                break
            time.sleep(5)
        if new is None:
            log(f"[{name}] pirate no apareció en {WAIT_PIRATE_S // 60} min: campaña detenida")
            return
        used.add(new)
        log(f"[{name}] pirate escuchando desde {PIRATE_RUNS}/{new}; espero {SETTLE_S} s")
        time.sleep(SETTLE_S)
        if listening_run() != new:
            log(f"[{name}] pirate se reinició o dejó de escuchar durante la espera: campaña detenida")
            return
        log(f"[{name}] lanzando")
        r = subprocess.run([PY, str(HERE / "run_injection.py")] + args + REMOTE +
                           ["--frame-period-us", str(period)], capture_output=True, text=True)
        log(f"[{name}] {r.stdout.strip()} {r.stderr.strip()[-300:]}")
        m = re.search(r"done: (\S+)", r.stdout)
        if not m:
            log(f"[{name}] la corrida no terminó bien: campaña detenida")
            return
        krun = Path(m.group(1))
        files = [str(krun / f) for f in ("injections.csv", "run_info.yaml") if (krun / f).exists()]
        cp = subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + files +
                            [f"charts-ops@192.168.100.2:{PIRATE_RUNS}/{new}/"], capture_output=True, text=True)
        log(f"[{name}] verdad copiada a {new}: {'ok' if cp.returncode == 0 else cp.stderr.strip()}")
        k = (krun / "kotekan.log").read_text(errors="replace")
        errs = [l for l in k.splitlines() if "FATAL" in l or "ERROR" in l][:5]
        drops = len(re.findall(r"Dropping frame", k))
        log(f"[{name}] Kotekan: {drops} frames descartados, errores: {errs if errs else 'ninguno'}")
        (krun / "pirate_run.txt").write_text(f"{PIRATE_RUNS}/{new}\n")
        CAMP.mkdir(parents=True, exist_ok=True)
        (CAMP / f"{label}_kotekan").symlink_to(krun)
        (CAMP / f"{label}_pirate.txt").write_text(f"ms-s00:{PIRATE_RUNS}/{new}\n")
    log("campaña terminada")


if __name__ == "__main__":
    main()
