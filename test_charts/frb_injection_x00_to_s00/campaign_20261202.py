"""Runs of 2026-12-02 for ms-s00 (sequence d): set01 = 256 FRB without RFI, set02 = the same for 10 min with the
pace corrected from set01, set03 = noise only, 65 min.

Each run waits until the pirate_frb listening on 192.168.100.2:5000 belongs to the expected run directory,
waits SETTLE_S, sends, then copies the truth files into that directory. Reuses campaign.py's helpers.

    setsid nohup ~/venv-frb/bin/python campaign_20261202.py > <camp>/campaign.out 2>&1 &
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

from campaign import HERE, PIRATE_RUNS, PY, REMOTE, SETTLE_S, TARGET_MS, listening_run, log

PERIOD_US = 212622
WAIT_S = 60 * 60
CAMP = Path.home() / "frb_tests" / "campanas" / "2026-12-02_256frb_y_ruido_65min"
RUNS = [  # label, pirate run directory, run_injection args, files copied to pirate
    ("1_256frb_sin_rfi", "2026-12-02_x00_set01", ["--variant", "norfi"], ["injections.csv", "run_info.yaml"]),
    # 2203 minichunks = 10.03 min: 121 whole FRBs, 2 cut at the end (sent partly, not in injections.csv)
    ("2_256frb_sin_rfi_10min_ritmo_corregido", "2026-12-02_x00_set02", ["--variant", "norfi", "--frames", "2203"],
     ["injections.csv", "run_info.yaml"]),
    ("3_solo_ruido_65min_sin_rfi", "2026-12-02_x00_set03", ["--variant", "norfi", "--noise-only", "--frames", "14290"],
     ["run_info.yaml"]),
]


def measured_period(krun, period_us):
    """rawFileRead sleeps period_us after reading each frame, so the read time adds to it. Returns the period that
    gives TARGET_MS per minichunk with the read time measured in krun (frames consumed vs time, producer.s0.log)."""
    rows = [l.split() for l in open(krun / "producer.s0.log")]
    rows = [(float(r[1]), int(r[4])) for r in rows if len(r) == 5 and int(r[0]) > 100 and int(r[4]) >= 0]
    ms = (rows[-1][0] - rows[0][0]) / (rows[-1][1] - rows[0][1]) * 1e3
    new = round(period_us + (TARGET_MS - ms) * 1e3)
    log(f"ritmo medido en {krun.name}: {ms:.2f} ms por minichunk con frame_period_us={period_us} -> {new}")
    return new


def wait_attached(krun):
    """Wait for a run_injection.py started by an earlier launcher (it copies the producer logs last)."""
    while subprocess.run(["pgrep", "-f", "run_injection.py"], capture_output=True).returncode == 0 or \
            not (krun / "producer.s1.log").exists():
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attach-run1", help="Kotekan run dir of run 1, already started by an earlier launcher")
    a = ap.parse_args()
    period = PERIOD_US
    log(f"campaña {CAMP.name}: ritmo frame_period_us={period}" + (f"; me uno a {a.attach_run1}" if a.attach_run1 else ""))
    for i, (label, want, args, files) in enumerate(RUNS):
        if i == 0 and a.attach_run1:
            krun = Path(a.attach_run1)
            log(f"[{label}] espero que termine {krun.name}")
            wait_attached(krun)
            post(label, want, files, krun)
            period = measured_period(krun, period)
            continue
        log(f"[{label}] esperando que pirate escuche en el 5000 con {want}")
        t0 = time.time()
        while listening_run() != want:
            if time.time() - t0 > WAIT_S:
                log(f"[{label}] {want} no apareció en {WAIT_S // 60} min: campaña detenida")
                return
            time.sleep(5)
        log(f"[{label}] pirate escuchando en {want}; espero {SETTLE_S} s")
        time.sleep(SETTLE_S)
        if listening_run() != want:
            log(f"[{label}] pirate dejó de escuchar durante la espera: campaña detenida")
            return
        log(f"[{label}] lanzando")
        r = subprocess.run([PY, str(HERE / "run_injection.py")] + args + REMOTE + ["--frame-period-us", str(period)],
                           capture_output=True, text=True)
        log(f"[{label}] {r.stdout.strip()} {r.stderr.strip()[-300:]}")
        m = re.search(r"done: (\S+)", r.stdout)
        if not m:
            log(f"[{label}] la corrida no terminó bien: campaña detenida")
            return
        krun = Path(m.group(1))
        post(label, want, files, krun)
        period = measured_period(krun, period)
    log("campaña terminada")


def post(label, want, files, krun):
    cp = subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + [str(krun / f) for f in files] +
                        [f"charts-ops@192.168.100.2:{PIRATE_RUNS}/{want}/"], capture_output=True, text=True)
    log(f"[{label}] {', '.join(files)} copiados a {want}: {'ok' if cp.returncode == 0 else cp.stderr.strip()}")
    k = (krun / "kotekan.log").read_text(errors="replace")
    errs = [l for l in k.splitlines() if "FATAL" in l or "ERROR" in l][:5]
    log(f"[{label}] Kotekan: {len(re.findall(r'Dropping frame', k))} frames descartados, "
        f"errores: {errs if errs else 'ninguno'}")
    (krun / "pirate_run.txt").write_text(f"{PIRATE_RUNS}/{want}\n")
    (CAMP / f"{label}_kotekan").symlink_to(krun)
    (CAMP / f"{label}_pirate.txt").write_text(f"ms-s00:{PIRATE_RUNS}/{want}\n")


if __name__ == "__main__":
    main()
