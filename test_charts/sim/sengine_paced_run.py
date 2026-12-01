"""Paced real-time run: both shards -> sengineNetworkSend -> s-engine charts-ingest (WP14).

    PYTHONPATH=. python -m test_charts.sim.sengine_paced_run --ingest <charts-ingest> \
        [--kotekan-bin build/kotekan/kotekan] [--duration 600] [--num-beams 128] \
        [--results-dir test_charts/results/sengine_paced_<date>]

    # charts-ingest on the S-node over the direct link (PIRATE_INT4_OUTPUT_PLAN.md section 11):
    ... --remote bpollarolo@10.17.16.8 --control-path ~/.ssh/cm-snode \
        --ingest /home/bpollarolo/s-engine/install/bin/charts-ingest \
        --server-ip 192.168.100.2 --local-ip 192.168.100.1

With --remote, charts-ingest is started on that host through an existing SSH control connection
(no keys: the user opens it with a password), its ring header is read there once per second, and
its log is copied back; the rings in that host's /dev/shm are removed at the end.

Source: per shard, two testDataGen stages (voltage `random` with reuse_random, missing flags
all 0) with `wait: true`, i.e. one T_raw = 15360 frame every 15360 seq of the telescope
(ICETelescope 8192 / 2457.6 MHz -> 51.2 ms; testDataGen times each frame from its own start,
so the source can only run slower than real time, never faster). Beamformer with
`output_format: none` and the s-engine output only (no pirate ring); exposure discarded by
dropAllFrames. sengineNetworkSend with drop_frames: true (production default) to charts-ingest
on loopback (--nbits 4, both shards on one port).

Recorded once per second (monitor.jsonl): Kotekan /buffers (full frames per buffer), and the
s-engine ring header of beam 0 (write_idx, base_sample_idx). nvidia-smi once per second
(nvsmi.csv). At the end, charts-ingest's statistics and Kotekan's sengineNetworkSend counters
from the log.

Report (report.json):
- throughput: committed s-engine samples / wall time, against 937.5 samples/s (TSAMP 1.0667 ms);
- lag of the s-engine ring: for each monitor sample, wall time since the first commit minus the
  committed span (write_idx x TSAMP); its spread above the minimum is the end-to-end jitter
  (generation -> GPU -> TCP -> ring), and its growth over the run is a backlog;
- losses: charts-ingest timed-out samples, sequence gaps, late or invalid packets; frames dropped
  by sengineNetworkSend (drop_frames);
- backlog in Kotekan: maximum full frames per buffer in steady state.
Synthetic verification only: data content is checked by test_sengine_loopback_gpu.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request

import numpy as np
import yaml

from . import int4_quantizer as iq
from .packet_loss import create_packet_loss_yaml

T_RAW = 15360
TSAMP_S = 0.0032 / 3.0
RING_NSAMP = 42000
OFF_WRITE_IDX = 56
OFF_BASE_SAMPLE = 88 + RING_NSAMP


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_config(work: Path, num_beams: int, port: int, server_ip="127.0.0.1",
                 local_ip=None) -> Path:
    path = create_packet_loss_yaml(work / "base.yaml", work / "in", work / "out", 1,
                                   raw_n_time=T_RAW, gpu_depth=3, raw_depth=4, mask_depth=4,
                                   output_depth=8, num_beams=num_beams)
    cfg = yaml.safe_load(path.read_text())
    cfg["log_level"] = "info"
    cfg["telescope"] = {"name": "ICETelescope", "log_level": "warn",
                        "sampling_rate": 2457.6, "fft_length": 8192}
    cfg["gps_time"] = {"frame0_nano": time.time_ns()}
    n_time = T_RAW // iq.SEQ_PER_SAMPLE
    for shard in (0, 1):
        gpu = cfg[f"gpu_{shard}"]
        command = next(c for c in gpu["commands"] if c["name"] == "cudaChartsBeamformerCommand")
        command.update(output_format="none", gpu_mem_sengine=f"charts.sengine.shard{shard}",
                       out_buf_sengine="sengine")
        command.pop("out_buf", None)
        gpu["out_buffers"].pop("intensity")
        gpu["out_buffers"]["sengine"] = f"sengine_{shard}"
        gpu["commands"] = [c for c in gpu["commands"]
                           if not (c["name"] == "cudaOutputData" and c["out_buf"] == "intensity")]
        gpu["commands"].append({"name": "cudaOutputData", "in_buf": "raw",
                                "gpu_mem": f"charts.sengine.shard{shard}", "out_buf": "sengine",
                                "cuda_stream": 1})
        cfg[f"sengine_{shard}"] = dict(cfg[f"exposure_{shard}"],
                                       frame_size=iq.sengine_frame_bytes(num_beams, n_time))
        del cfg[f"intensity_{shard}"], cfg[f"write_intensity_{shard}"]
        cfg[f"write_exposure_{shard}"] = {"kotekan_stage": "dropAllFrames",
                                          "in_buf": f"exposure_{shard}"}
        voltage = cfg[f"read_voltage_{shard}"]
        cfg[f"read_voltage_{shard}"] = {
            "kotekan_stage": "testDataGen", "out_buf": voltage["buf"], "type": "random",
            "reuse_random": True, "seed": 1 + shard, "wait": True,
            "samples_per_data_set": T_RAW, "num_local_freq": 336,
            "manual_freq_ids": list(range(336 * shard, 336 * (shard + 1)))}
        cfg[f"read_missing_{shard}"] = {
            "kotekan_stage": "testDataGen", "out_buf": cfg[f"read_missing_{shard}"]["buf"],
            "type": "constu8", "value": 0, "wait": True, "samples_per_data_set": T_RAW,
            "num_local_freq": 1}
        cfg[f"sengine_send_{shard}"] = {
            "kotekan_stage": "sengineNetworkSend", "log_level": "info",
            "in_buf": f"sengine_{shard}", "server_ip": server_ip, "server_port": port,
            "num_beams": num_beams, "subband_range": [2, 4] if shard == 0 else [0, 2],
            "node_id": shard, "samples_per_frame": n_time,
            "seq_per_frb_time_sample": iq.SEQ_PER_SAMPLE}
        if local_ip:
            cfg[f"sengine_send_{shard}"]["local_ip"] = local_ip
    out = work / "run.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def ring_state(path: Path):
    try:
        with path.open("rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                return (struct.unpack_from("<Q", m, OFF_WRITE_IDX)[0],
                        struct.unpack_from("<Q", m, OFF_BASE_SAMPLE)[0])
            finally:
                m.close()
    except (FileNotFoundError, ValueError):
        return None


class LocalIngest:
    def __init__(self, binary, port, num_beams, log_path):
        self.log = log_path.open("w")
        self.proc = subprocess.Popen([str(binary), "--bind", "127.0.0.1", "--port", str(port),
                                      "--num-beams", str(num_beams), "--nbits", "4"],
                                     stdout=self.log, stderr=subprocess.STDOUT)
        self.ring0 = Path("/dev/shm/frb_beam_000")
        self.log_path = log_path

    def rings_exist(self):
        return self.ring0.exists()

    def ring_state(self):
        return ring_state(self.ring0)

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        for p in Path("/dev/shm").glob("frb_beam_*"):
            p.unlink(missing_ok=True)


class RemoteIngest:
    """charts-ingest on another host through an existing SSH control connection."""

    def __init__(self, host, control_path, binary, port, num_beams, log_path, run_name):
        self.host, self.log_path = host, log_path
        self.ssh = ["ssh", "-o", f"ControlPath={control_path}", "-o", "BatchMode=yes", host]
        if self.run("ls /dev/shm | grep -c '^frb_beam_' || true").strip() not in ("", "0"):
            raise SystemExit(f"s-engine rings already exist in {host}:/dev/shm")
        if self.run(f"ss -ltn | grep -c ':{port} ' || true").strip() not in ("", "0"):
            raise SystemExit(f"port {port} already in use on {host}")
        self.dir = f"frb_tests/{run_name}"
        self.pid = self.run(
            f"mkdir -p {self.dir} && cd {self.dir} && {{ setsid nohup {binary} --bind 0.0.0.0 "
            f"--port {port} --num-beams {num_beams} --nbits 4 > ingest.txt 2>&1 < /dev/null "
            f"& echo $!; }}").strip()
        if not self.pid.isdigit():
            raise SystemExit(f"could not start charts-ingest on {host}: {self.pid}")

    def run(self, command, timeout=30):
        return subprocess.run(self.ssh + [command], capture_output=True, text=True,
                              timeout=timeout).stdout

    def rings_exist(self):
        return self.run("test -e /dev/shm/frb_beam_000 && echo yes").strip() == "yes"

    def ring_state(self):
        out = self.run(f"od -An -t u8 -j {OFF_WRITE_IDX} -N 8 /dev/shm/frb_beam_000 && "
                       f"od -An -t u8 -j {OFF_BASE_SAMPLE} -N 8 /dev/shm/frb_beam_000").split()
        return (int(out[0]), int(out[1])) if len(out) == 2 else None

    def alive(self):
        return self.run(f"kill -0 {self.pid} 2>/dev/null && echo yes").strip() == "yes"

    def stop(self):
        self.run(f"kill -INT {self.pid} 2>/dev/null; for i in $(seq 60); do "
                 f"kill -0 {self.pid} 2>/dev/null || break; sleep 1; done; "
                 f"kill -9 {self.pid} 2>/dev/null; true", timeout=90)
        self.log_path.write_text(self.run(f"cat {self.dir}/ingest.txt"))
        self.run("rm -f /dev/shm/frb_beam_*")


def get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=0.5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def parse_stats(text: str):
    stats = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        token = value.strip().split(" ")[0] if sep else ""
        if token.isdigit():
            stats[key.strip()] = int(token)
    return stats


def analyse(samples, duration_s, ingest_stats, kotekan_log: str, skip_s=0.0):
    t = np.array([s["t"] for s in samples if s.get("write_idx") is not None])
    w = np.array([s["write_idx"] for s in samples if s.get("write_idx") is not None], float)
    report = {"monitor_samples": len(samples)}
    if len(t) > 2 and w[-1] > 0:
        first = np.argmax(w > 0)
        t0 = t[first] - w[first] * TSAMP_S          # wall time of ring sample 0
        lag = (t - t0) - w * TSAMP_S                 # seconds behind a perfect real-time stream
        steady = (t - t[first]) >= skip_s
        span = t[-1] - t[first]
        fit = np.polyfit(t[steady] - t[first], lag[steady], 1) if steady.sum() > 2 else [0, 0]
        # The source (testDataGen) times each frame from its own start and never catches up,
        # so it runs slightly slower than real time: a linear trend of the lag. The jitter is
        # the residual after removing that trend (as WP6 removed the RFSoC clock drift).
        resid = lag[steady] - np.polyval(fit, t[steady] - t[first])
        above = resid - resid.min()
        report.update({
            "committed_samples": int(w[-1]), "wall_s": float(span),
            "rate_samples_per_s": float((w[-1] - w[first]) / span) if span > 0 else None,
            "nominal_rate": 1.0 / TSAMP_S,
            "lag_detrended_above_min_ms": {"p50": float(np.percentile(above, 50) * 1e3),
                                 "p99": float(np.percentile(above, 99) * 1e3),
                                 "max": float(above.max() * 1e3)},
            "lag_trend_ms_per_min": float(fit[0] * 60e3),
            "source_rate_deficit": float(1.0 - (w[-1] - w[first]) / span * TSAMP_S)
            if span > 0 else None,
        })
    full = {}
    for s in samples:
        if s["t"] - samples[0]["t"] < skip_s or not s.get("buffers"):
            continue
        for name, b in s["buffers"].items():
            if isinstance(b, dict) and "num_full_frame" in b:
                full[name] = max(full.get(name, 0), b["num_full_frame"])
    report["max_full_frames_steady"] = full
    report["ingest"] = ingest_stats
    report["kotekan_errors"] = [l for l in kotekan_log.splitlines()
                                if re.search(r"ERROR|FATAL|drop", l, re.I)][:20]
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ingest", required=True, type=Path)
    ap.add_argument("--kotekan-bin", type=Path, default=Path("build/kotekan/kotekan"))
    ap.add_argument("--duration", type=float, default=600.0,
                    help="measured window, after the first commit plus --settle")
    ap.add_argument("--settle", type=float, default=30.0,
                    help="seconds after the first commit before measuring (source seeding)")
    ap.add_argument("--num-beams", type=int, default=128)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--remote", help="user@host running charts-ingest (S-node)")
    ap.add_argument("--control-path", default="~/.ssh/cm-snode")
    ap.add_argument("--server-ip", default="127.0.0.1", help="charts-ingest address for Kotekan")
    ap.add_argument("--local-ip", help="Kotekan's source address (direct link)")
    ap.add_argument("--port", type=int, default=None, help="charts-ingest port (remote: 4000)")
    args = ap.parse_args(argv)

    res = args.results_dir
    res.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="charts_sengine_paced_"))
    rest = free_port()
    if args.remote:
        port = args.port or 4000
        ingest = RemoteIngest(args.remote, os.path.expanduser(args.control_path), args.ingest,
                              port, args.num_beams, res / "ingest.txt", res.name)
    else:
        if list(Path("/dev/shm").glob("frb_beam_*")):
            raise SystemExit("s-engine rings already exist in /dev/shm; stop the other ingest")
        port = args.port or free_port()
        ingest = LocalIngest(args.ingest, port, args.num_beams, res / "ingest.txt")
    cfg = build_config(work, args.num_beams, port, args.server_ip, args.local_ip)
    shutil.copy2(cfg, res / "run.yaml")
    for _ in range(150):
        if ingest.rings_exist():
            break
        time.sleep(0.2)
    env = os.environ.copy()
    env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (str(args.kotekan_bin.resolve().parents[1] / "external/n2k") + ":"
                              + env.get("LD_LIBRARY_PATH", ""))
    klog = (res / "kotekan.txt").open("w")
    kotekan = subprocess.Popen([str(args.kotekan_bin.resolve()), "-b", f"127.0.0.1:{rest}",
                                "-c", str(cfg)], stdout=klog, stderr=subprocess.STDOUT, env=env)
    nvsmi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,clocks.sm,"
                              "utilization.gpu,memory.used,temperature.gpu,clocks_throttle_reasons.active",
                              "--format=csv", "-l", "1"], stdout=(res / "nvsmi.csv").open("w"))
    samples = []
    t_start = time.time()
    t_measure = None                  # set at the first commit + settle
    try:
        with (res / "monitor.jsonl").open("w") as mon:
            while t_measure is None or time.time() - t_measure < args.duration:
                if t_measure is None and time.time() - t_start > 900:
                    break                 # no commit after 15 min: give up
                if kotekan.poll() is not None or not ingest.alive():
                    break
                t0 = time.time()
                state = ingest.ring_state()
                s = {"t": 0.5 * (t0 + time.time()), "write_idx": state[0] if state else None,
                     "base_sample_idx": state[1] if state else None,
                     "buffers": get_json(f"http://127.0.0.1:{rest}/buffers")}
                if t_measure is None and state and state[0] > 0:
                    t_measure = s["t"] + args.settle
                s["measured"] = t_measure is not None and s["t"] >= t_measure
                samples.append(s)
                mon.write(json.dumps(s) + "\n")
                time.sleep(max(0.0, 1.0 - (time.time() - s["t"])))
        exited_early = kotekan.poll() is not None or not ingest.alive()
    finally:
        if kotekan.poll() is None:
            kotekan.send_signal(signal.SIGINT)
            try:
                kotekan.wait(timeout=120)
            except subprocess.TimeoutExpired:
                kotekan.kill()
        time.sleep(1.0)
        ingest.stop()
        nvsmi.terminate()
        klog.close()
        shutil.rmtree(work, ignore_errors=True)
    report = analyse([s for s in samples if s.get("measured")], args.duration, parse_stats((res / "ingest.txt").read_text()),
                     (res / "kotekan.txt").read_text(errors="replace"))
    report.update({"duration_s": args.duration, "num_beams": args.num_beams,
                   "exited_early": exited_early, "kotekan_rc": kotekan.returncode,
                   "binary": str(args.kotekan_bin.resolve()), "remote": args.remote,
                   "server_ip": args.server_ip, "local_ip": args.local_ip, "port": port})
    (res / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report.get(k) for k in ("exited_early", "committed_samples",
                                                  "rate_samples_per_s", "lag_detrended_above_min_ms",
                                                  "lag_trend_ms_per_min",
                                                  "max_full_frames_steady")}, indent=1))
    print({k: report["ingest"].get(k) for k in ("Valid CHARTS Packets", "Late Samples Dropped",
                                                 "Sequence Discontinuities",
                                                 "Timed-Out Incomplete", "Invalid / Corrupted")})


if __name__ == "__main__":
    main()
