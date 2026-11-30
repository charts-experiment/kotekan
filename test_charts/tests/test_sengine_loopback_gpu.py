"""End to end on loopback: both shards -> sengineNetworkSend -> s-engine charts-ingest (WP14).

Each shard runs the beamformer with the s-engine output (PIRATE_INT4_OUTPUT_PLAN.md section 9):
the per-frame rows go to a rawFileWrite (the reference copy) and to sengineNetworkSend, which
sends CHRT v2 packets over TCP to s-engine's charts-ingest. Shard 0 sends subbands [2, 4) and
shard 1 subbands [0, 2), so every s-engine ring row must equal shard 1's row followed by shard
0's row. Checked per beam and sample:

- every received sample: ring row == concat(shard 1 row, shard 0 row), byte for byte;
- samples of a seq gap: filled by charts-ingest with the mean level (0x77);
- ring header: base_sample_idx = first seq / 320, epoch_ns = time0 + first seq * 3333 ns
  (ICETelescope, 8192 / 2457.6 MHz kept as an integer ns), nbits 4;
- charts-ingest statistics: no late or dropped samples.

charts-ingest is not built by this repository: set SENGINE_INGEST to its binary (built from the
s-engine repository, `cmake -S ingest -B <dir>`); the test is skipped otherwise. GPU test: it is
skipped while a correlator runs. Artifacts under $SENGINE_RESULTS if set.
"""

from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
import unittest

import numpy as np
import yaml

from test_charts.sim import int4_quantizer as iq
from test_charts.tests import test_int4_quantizer_gpu as base

BINARY = base.BINARY
INGEST = Path(os.environ["SENGINE_INGEST"]) if os.environ.get("SENGINE_INGEST") else None
RESULTS = Path(os.environ["SENGINE_RESULTS"]) if os.environ.get("SENGINE_RESULTS") else None
F = iq.F_LOCAL
ROW = F // 2                       # bytes of one shard row (2 subbands of 2688 bytes)
SB_BYTES = 2688
FRAME0_NANO = 1772483060000000000
NS_PER_SEQ = 3333                  # ICETelescope: round(8192 / 2457.6 MHz) in ns
# s-engine ingest/include/shm_buffer.hpp (SHM v5) and charts_constants.hpp
SHM_MAGIC = 0x46524250465F5631
RING_NSAMP = 42000
HEADER_SZ = 131072
OFF_WRITE_IDX = 56
OFF_EPOCH_NS = 72
OFF_BASE_SAMPLE = 88 + RING_NSAMP
FILL = 0x77


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def shm_path(beam: int) -> Path:
    return Path(f"/dev/shm/frb_beam_{beam:03d}")


class Ring:
    """Read-only view of one s-engine beam ring."""

    def __init__(self, beam: int):
        self.f = shm_path(beam).open("rb")
        self.m = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self):
        self.m.close()
        self.f.close()

    def header(self):
        magic, version, beam_id, total, nsb = struct.unpack_from("<QHHHB", self.m, 0)
        nbits = self.m[28]
        return dict(magic=magic, version=version, beam_id=beam_id, total_beams=total,
                    num_subbands=nsb, nbits=nbits,
                    write_idx=struct.unpack_from("<Q", self.m, OFF_WRITE_IDX)[0],
                    epoch_ns=struct.unpack_from("<Q", self.m, OFF_EPOCH_NS)[0],
                    base_sample_idx=struct.unpack_from("<Q", self.m, OFF_BASE_SAMPLE)[0])

    def rows(self, n: int) -> np.ndarray:
        data = np.frombuffer(self.m, np.uint8, count=RING_NSAMP * 2 * ROW, offset=HEADER_SZ)
        return data.reshape(RING_NSAMP, 2 * ROW)[:n].copy()


def contiguous_plan(n_frames, t_raw, seq0, gap_before=None, gap_frames=0):
    plan, jump = [], 0
    for i in range(n_frames):
        if i == gap_before:
            jump += gap_frames
        flags = np.zeros(t_raw, np.uint8)
        if i == 2:
            flags[t_raw // 3: t_raw // 3 + 40] = 1      # lost spectra: -8 codes -> level 15
        plan.append((seq0 + t_raw * (i + jump), flags))
    return plan


@unittest.skipUnless(BINARY.exists(), f"Kotekan binary not found: {BINARY}")
@unittest.skipUnless(INGEST is not None and INGEST.exists(),
                     "set SENGINE_INGEST to s-engine's charts-ingest binary")
class SengineLoopbackGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if base.correlator_running():
            raise unittest.SkipTest("a correlator is running on the GPU")
        busy = sorted(p.name for p in Path("/dev/shm").glob("frb_beam_*"))
        if busy:
            raise unittest.SkipTest(f"s-engine rings already exist in /dev/shm ({busy[0]} ...)")

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="charts_sengine_loopback_"))

    def tearDown(self):
        for p in Path("/dev/shm").glob("frb_beam_*"):
            p.unlink(missing_ok=True)
        if RESULTS:
            dest = RESULTS / self.id().rsplit(".", 1)[-1]
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            for name in ("run.yaml", "kotekan.txt", "ingest.txt", "report.json"):
                if (self.work / name).exists():
                    shutil.copy2(self.work / name, dest / name)
        shutil.rmtree(self.work, ignore_errors=True)

    # --------------------------------------------------------------------------------------
    def build(self, plan, t_raw, num_beams, port):
        path, inp, out = base.build_config(self.work, len(plan), num_beams=num_beams,
                                           output_format="none", ring_slots=0, t_raw=t_raw,
                                           params=dict(base.PARAMS, min_update_samples=2))
        cfg = yaml.safe_load(path.read_text())
        cfg["telescope"] = {"name": "ICETelescope", "log_level": "warn",
                            "sampling_rate": 2457.6, "fft_length": 8192}
        cfg["gps_time"] = {"frame0_nano": FRAME0_NANO}
        n_time = t_raw // iq.SEQ_PER_SAMPLE
        for shard in (0, 1):
            cfg[f"sengine_send_{shard}"] = {
                "kotekan_stage": "sengineNetworkSend", "log_level": "info",
                "in_buf": f"sengine_{shard}", "server_ip": "127.0.0.1", "server_port": port,
                "num_beams": num_beams, "subband_range": [2, 4] if shard == 0 else [0, 2],
                "node_id": shard, "samples_per_frame": n_time,
                "seq_per_frb_time_sample": iq.SEQ_PER_SAMPLE, "drop_frames": False,
                "reconnect_time": 1}
        for block in cfg.values():          # the test stops Kotekan itself (see run)
            if isinstance(block, dict):
                block.pop("exit_after_n_files", None)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        base.write_inputs(inp, plan, seed=31, t_raw=t_raw)
        return path, out

    def run_case(self, plan, t_raw, num_beams, max_reorder=1500):
        port = free_port()
        cfg_path, out = self.build(plan, t_raw, num_beams, port)
        n_time = t_raw // iq.SEQ_PER_SAMPLE
        first, last = plan[0][0], plan[-1][0]
        n_samples = (last + t_raw - first) // iq.SEQ_PER_SAMPLE
        ingest_log = (self.work / "ingest.txt").open("w")
        ingest = subprocess.Popen([str(INGEST), "--bind", "127.0.0.1", "--port", str(port),
                                   "--num-beams", str(num_beams), "--beam-start", "0",
                                   "--nbits", "4", "--max-reorder", str(max_reorder)],
                                  stdout=ingest_log, stderr=subprocess.STDOUT)
        kotekan, klog = None, None
        try:
            deadline = time.time() + 30
            while not all(shm_path(b).exists() for b in (0, num_beams - 1)):
                self.assertIsNone(ingest.poll(), "charts-ingest exited at start")
                self.assertLess(time.time(), deadline, "charts-ingest did not create its rings")
                time.sleep(0.2)
            time.sleep(0.5)
            env = os.environ.copy()
            env["PATH"] = "/usr/bin:" + env.get("PATH", "")
            env["LD_LIBRARY_PATH"] = (str(BINARY.resolve().parents[1] / "external/n2k") + ":"
                                      + env.get("LD_LIBRARY_PATH", ""))
            klog = (self.work / "kotekan.txt").open("w")
            kotekan = subprocess.Popen([str(BINARY.resolve()), "-b",
                                        f"127.0.0.1:{free_port()}", "-c", str(cfg_path)],
                                       stdout=klog, stderr=subprocess.STDOUT, env=env)
            files = [out / f"sengine.shard{s}_{i:07d}.bin" for s in (0, 1)
                     for i in range(len(plan))]
            deadline = time.time() + 600
            rings = None
            while True:
                self.assertIsNone(kotekan.poll(), "Kotekan exited before the end of the run")
                self.assertIsNone(ingest.poll(), "charts-ingest exited during the run")
                if rings is None and all(shm_path(b).exists() for b in range(num_beams)):
                    rings = [Ring(b) for b in (0, num_beams - 1)]
                done = all(f.exists() for f in files)
                if rings and done:
                    if all(r.header()["write_idx"] >= n_samples for r in rings):
                        break
                self.assertLess(time.time(), deadline, "timed out waiting for the ring")
                time.sleep(0.5)
            for r in rings:
                r.close()
            time.sleep(2.0)                 # rawFileWrite flushes its last record
            kotekan.send_signal(signal.SIGINT)
            rc = kotekan.wait(timeout=120)
            self.assertEqual(rc, 0, "Kotekan exit code")
            return out, n_samples
        finally:
            if kotekan is not None and kotekan.poll() is None:
                kotekan.kill()
                kotekan.wait(timeout=10)
            if klog is not None:
                klog.close()
            self.ingest_stats = self.stop_ingest(ingest)
            ingest_log.close()

    def stop_ingest(self, ingest):
        if ingest.poll() is None:
            ingest.send_signal(signal.SIGINT)
            try:
                ingest.wait(timeout=60)
            except subprocess.TimeoutExpired:
                ingest.kill()
                ingest.wait(timeout=10)
        stats = {}
        for line in (self.work / "ingest.txt").read_text(errors="replace").splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                value = value.strip().split(" ")[0]
                if value.isdigit():
                    stats[key.strip()] = int(value)
        return stats

    def check(self, plan, t_raw, num_beams, out, n_samples):
        n_time = t_raw // iq.SEQ_PER_SAMPLE
        first = plan[0][0]
        rows = {s: base.gpu_rows(out, s, plan, num_beams, t_raw) for s in (0, 1)}
        received = np.zeros(n_samples, bool)
        expected = np.full((n_samples, num_beams, 2 * ROW), FILL, np.uint8)
        for i, (seq, _) in enumerate(plan):
            s0 = (seq - first) // iq.SEQ_PER_SAMPLE
            received[s0:s0 + n_time] = True
            expected[s0:s0 + n_time, :, :ROW] = rows[1][i]
            expected[s0:s0 + n_time, :, ROW:] = rows[0][i]
        report = {"n_samples": n_samples, "received": int(received.sum()),
                  "filled": int((~received).sum()), "beams": num_beams, "mismatch": {},
                  "ingest": self.ingest_stats}
        # the rings are re-created by every case; read them before tearDown unlinks them
        levels15 = 0
        for b in range(num_beams):
            ring = Ring(b)
            try:
                h = ring.header()
                if b == 0:
                    report["header"] = h
                self.assertEqual(h["magic"], SHM_MAGIC)
                self.assertEqual(h["nbits"], 4)
                self.assertEqual(h["base_sample_idx"], first // iq.SEQ_PER_SAMPLE, b)
                self.assertEqual(h["epoch_ns"], FRAME0_NANO + first * NS_PER_SEQ, b)
                self.assertGreaterEqual(h["write_idx"], n_samples, b)
                got = ring.rows(n_samples)
            finally:
                ring.close()
            diff = np.count_nonzero(got != expected[:, b])
            if diff:
                report["mismatch"][b] = int(diff)
            levels15 += int(np.count_nonzero((got[received] & 0x0F) == 15))
        report["level15_low_nibbles"] = levels15
        (self.work / "report.json").write_text(json.dumps(report, indent=2, default=int) + "\n")
        self.assertEqual(report["mismatch"], {}, "ring rows differ from the GPU rows")
        self.assertGreater(levels15, 0, "no masked level in the run (test not sensitive)")
        for key in ("Late Samples Dropped", "Invalid / Corrupted", "Filtered / Out-of-Range"):
            if key in self.ingest_stats:
                self.assertEqual(self.ingest_stats[key], 0, key)
        return report

    # --------------------------------------------------------------------------------------
    def test_loopback_b128(self):
        """T_raw = 960 (3 samples, one packet per beam, subband and frame), 24 frames with lost
        spectra and a 4-frame seq gap that charts-ingest fills with the mean level."""
        t_raw = 960
        plan = contiguous_plan(24, t_raw, 2048 * iq.SEQ_PER_SAMPLE, gap_before=12, gap_frames=4)
        out, n = self.run_case(plan, t_raw, 128, max_reorder=12)
        report = self.check(plan, t_raw, 128, out, n)
        self.assertEqual(report["filled"], 4 * 3)

    def test_loopback_b256(self):
        t_raw = 960
        plan = contiguous_plan(12, t_raw, 4096 * iq.SEQ_PER_SAMPLE)
        out, n = self.run_case(plan, t_raw, 256)
        self.check(plan, t_raw, 256, out, n)

    def test_loopback_production_frame(self):
        """T_raw = 15360: 48 samples (16 packets per beam and subband) per frame, 6 frames."""
        t_raw = 15360
        plan = contiguous_plan(6, t_raw, 655360)
        out, n = self.run_case(plan, t_raw, 128)
        self.check(plan, t_raw, 128, out, n)


if __name__ == "__main__":
    unittest.main()
