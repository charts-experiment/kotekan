"""One injection run: producers (one per shard) -> Kotekan rawFileRead -> pirateNetworkSend -> receiver.
Writes the run directory with the Kotekan config and log, the producer logs and injections.csv (the truth:
beam, seq and UTC of the arrival at 501.4453 MHz of every FRB).

    ~/venv-frb/bin/python run_injection.py --variant norfi|rfi [--server-ip 192.168.100.2 --port 5000
        --local-ip 192.168.100.1] [--frames N] [--frame-period-us 230000 | --absolute]

--absolute: minichunk seq is sent at unix_ns_at_seq_0 + (seq + SEQ_PER_MC) * 3333 ns (when its last sample would
exist), on an absolute schedule from T_start = now + START_MARGIN_S (needs rawFileRead's frame_start_unix_ns).
Every run writes send_timing.csv / send_timing_minichunks.csv (send_timing.py).
"""

import argparse
import datetime as dt
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from common import HERE, M0, MC_S, NB, REPO, SEQ_PER_MC, TICK_NS, F, read_csv, write_csv, xengine_metadata
from send_timing import SendTiming

DT_SEQ = 3333                 # pirate's dt_ns_per_seq
START_MARGIN_S = 5


def warm_cache(a, n_frames):
    """Read into the page cache every file the producers will read from /mnt/A01 (a slow HDD), so a cold cache
    (e.g. after a large process filled the RAM) cannot make them fall behind rawFileRead, which stops reading at
    the first missing file. Takes seconds when the cache is warm."""
    prep = HERE / ("prep_rfi" if a.variant in ("rfi", "rfiall") else f"prep_{a.variant}")
    files = []
    if a.variant != "rfiall":
        files += sorted(prep.glob("pool.s*.npy")) + sorted(prep.glob("rfibeam*.npy"))
    if not a.noise_only:
        files += [prep / "frb" / f"{r['name']}.s{s}.npy" for r in read_csv(HERE / "schedule.csv")
                  if int(r["start_mc"]) < M0 + n_frames for s in (0, 1)]
    t = time.time()
    n = 0
    for f in files:
        with open(f, "rb", buffering=0) as fh:
            while chunk := fh.read(64 << 20):
                n += len(chunk)
    dt_s = time.time() - t
    print(f"cache: {len(files)} files, {n / 2**30:.0f} GiB in {dt_s:.0f} s ({n / 2**20 / max(dt_s, 1e-3):.0f} MiB/s)",
          flush=True)


def utc(ns):
    return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).isoformat(timespec="microseconds")


def build_config(a, frame0_nano, shm):
    cfg = {
        "type": "config", "log_level": "info", "num_beams": NB, "num_elements": 64,
        "cpu_affinity": [0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        "telescope": {"name": "ICETelescope", "log_level": "warn", "sampling_rate": 2457.6, "fft_length": 8192},
        "gps_time": {"frame0_nano": frame0_nano},
        "main_pool": {"kotekan_metadata_pool": "chartsMetadata", "num_metadata_objects": 32},
    }
    meta = xengine_metadata()
    if a.absolute:
        meta["unix_ns_at_seq_0"] = frame0_nano
    for s in (0, 1):
        cfg[f"pirate_{s}"] = {"kotekan_buffer": "standard", "num_frames": 4, "frame_size": 132 * NB * F,
                              "metadata_pool": "main_pool", "numa_node": 0, "mlock_frames": False,
                              "use_hugepages": False}
        cfg[f"read_{s}"] = {"kotekan_stage": "rawFileRead", "log_level": "warn", "buf": f"pirate_{s}",
                            "base_dir": f"{shm}/s{s}", "file_name": "mc", "file_ext": "bin",
                            "frame_period_us": 0 if a.absolute else a.frame_period_us}
        if a.absolute:
            cfg[f"read_{s}"].update(frame_start_unix_ns=a.t_start_ns, frame_period_ns=SEQ_PER_MC * DT_SEQ)
        cfg[f"pirate_send_{s}"] = {"kotekan_stage": "pirateNetworkSend", "log_level": "info",
                                   "in_buf": f"pirate_{s}", "server_ip": a.server_ip, "server_port": a.port,
                                   "num_beams": NB, "freq_channel_range": [F * s, F * (s + 1)],
                                   "ack": False, "xengine_metadata": meta}
        if a.local_ip:
            cfg[f"pirate_send_{s}"]["local_ip"] = a.local_ip
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["norfi", "rfi", "rfiall"], required=True)
    ap.add_argument("--gain-sigma-db", type=float, default=0.0, help="rfiall: per-beam RFI gain spread")
    ap.add_argument("--server-ip", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5500)
    ap.add_argument("--local-ip")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--frame-period-us", type=int, default=230000)
    ap.add_argument("--rest-port", type=int, default=12351)
    ap.add_argument("--shm", default="/dev/shm/frbinj")
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--absolute", action="store_true", help="absolute send schedule (see module doc)")
    a = ap.parse_args()
    if a.absolute and b"frame_start_unix_ns" not in (REPO / "build/kotekan/kotekan").read_bytes():
        sys.exit("--absolute needs a Kotekan build whose rawFileRead has frame_start_unix_ns")

    n_frames = a.frames or int(open(HERE / "schedule.csv.nframes").read())
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=-3))).strftime("%Y%m%d_%H%M%S")
    run = Path.home() / "frb_tests" / "runs" / f"{stamp}_inj_{a.variant}{'_noise' if a.noise_only else ''}"
    run.mkdir(parents=True)
    py = sys.executable
    prod = ([str(HERE / "producer_gpu.py"), "--gain-sigma-db", str(a.gain_sigma_db)] if a.variant == "rfiall"
            else [str(HERE / "producer.py"), "--variant", a.variant])
    prods = [subprocess.Popen([py] + prod + ["--shard", str(s), "--outdir", a.shm, "--frames", str(n_frames)]
                              + (["--noise-only"] if a.noise_only else []),
                              stdout=open(run / f"producer.s{s}.out", "w"), stderr=subprocess.STDOUT)
             for s in (0, 1)]
    for s in (0, 1):                                   # let each producer fill its --ahead window
        while not (Path(a.shm) / f"s{s}" / f"mc_{min(9, n_frames - 1):07d}.bin").exists():
            if prods[s].poll() is not None:
                sys.exit(f"producer {s} died, see {run}/producer.s{s}.out")
            time.sleep(0.1)

    first_seq = M0 * SEQ_PER_MC
    if a.absolute:
        a.t_start_ns = time.time_ns() + START_MARGIN_S * 10**9
        frame0_nano = a.t_start_ns - (first_seq + SEQ_PER_MC) * DT_SEQ
    else:
        start_ns = time.time_ns() + 3_000_000_000       # Kotekan needs ~3 s to start sending
        frame0_nano = start_ns - round(M0 * SEQ_PER_MC * TICK_NS)
    cfg_path = run / "kotekan.yaml"
    cfg_path.write_text(yaml.safe_dump(build_config(a, frame0_nano, a.shm), sort_keys=False, width=120))

    truth = []
    for r in ([] if a.noise_only else read_csv(HERE / "schedule.csv")):
        if int(r["start_mc"]) + int(r["n_mc"]) > M0 + n_frames:
            continue
        r = dict(r)
        r["utc_top"] = utc(frame0_nano + int(r["top_seq"]) * TICK_NS)
        r["utc_top_pirate_clock"] = utc(frame0_nano + int(r["top_seq"]) * 3333)
        truth.append(r)
    if truth:
        write_csv(run / "injections.csv", truth)
    (run / "run_info.yaml").write_text(yaml.safe_dump({
        "variant": a.variant, "frames": n_frames, "first_seq": M0 * SEQ_PER_MC,
        "last_seq": (M0 + n_frames - 1) * SEQ_PER_MC, "unix_ns_at_seq_0": frame0_nano,
        "utc_seq_0": utc(frame0_nano), "receiver": f"{a.server_ip}:{a.port}",
        "frame_period_us": a.frame_period_us, "noise_only": a.noise_only, "expected_duration_s": n_frames * MC_S,
        "injections": len(truth), "mask": "m1" if a.variant in ("rfi", "rfiall") else "none",
        "mask_rescale": a.variant in ("rfi", "rfiall"),
        **({"rfi": "site RFI (SiteRfi, seed 1) in all 256 beams on the common clock, GPU producer",
            "rfi_gain_sigma_db": a.gain_sigma_db} if a.variant == "rfiall" else {}),
        "pacing": "absolute" if a.absolute else "sleep_after_frame",
        **({"t_start_ns": a.t_start_ns, "frame_period_ns": SEQ_PER_MC * DT_SEQ,
            "send_rule": "seq sent at unix_ns_at_seq_0 + (seq + 81920) * 3333 ns"} if a.absolute else {})},
        sort_keys=False))   # Part A scale 0.5*sqrt(21504/N_good) when masked

    kot = subprocess.Popen([str(REPO / "build/kotekan/kotekan"), "-b", f"127.0.0.1:{a.rest_port}",
                            "-c", str(cfg_path)], stdout=open(run / "kotekan.log", "w"),
                           stderr=subprocess.STDOUT)
    timing = SendTiming(a.rest_port, first_seq, SEQ_PER_MC, frame0_nano if a.absolute else None, DT_SEQ)
    timing.start()
    print(f"run {run}: {n_frames} frames (~{n_frames * MC_S / 60:.1f} min), {len(truth)} injections", flush=True)
    while any(p.poll() is None for p in prods):
        if kot.poll() is not None:
            for p in prods:
                p.kill()
            print(f"kotekan exited early, see {run}/kotekan.log", flush=True)
            break
        time.sleep(0.5)
    time.sleep(5)                                       # let pirateNetworkSend drain its buffer
    kot.send_signal(signal.SIGINT)
    try:
        kot.wait(timeout=60)
    except subprocess.TimeoutExpired:
        kot.kill()
    for s in (0, 1):
        shutil.copy(HERE / f"producer.{a.variant}.s{s}.log", run / f"producer.s{s}.log")
    (run / "send_timing_summary.txt").write_text(timing.write(run) + "\n")
    print(f"done: {run}")


if __name__ == "__main__":
    main()
