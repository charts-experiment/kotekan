"""WP11: cudaChartsMinichunkOutput (pirate minichunk copy) on the GPU, both shards.

    PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python -m unittest \
        test_charts.tests.test_minichunk_output_gpu -v

Kotekan runs the two shards of test_int4_quantizer_gpu.build_config with the copy command
inserted right before the beamformer (WP11_MINICHUNK_COPY_PLAN.md section 2.4) and one
rawFileWrite per shard for the pirate host buffer. Each case replays an explicit seq plan
(section 6.3) and checks (section 6.2), on both shards:
1. exactly the host frames the Python mirror `iq.plan_emissions` predicts (written from the rule
   of section 3.1, never from the C++);
2. their chartsMetadata (fpga_seq_num = 81920 m, time_downsampling 320, lost_timesamples =
   unwritten samples, frame_counter = emission index, dims -1, the shard's coarse map, and
   time0_fpga of the raw frame that opened the minichunk: fixtures stamp each raw frame);
3. byte equality with `iq.pirate_frame(part_a[b0:b1], chunk[b0:b1])`, the chunk built by
   `iq.PirateMinichunks` from the reference quantizer on the run's float32 intensity/exposure
   (when the run writes float32);
4. byte equality with the chunk built from the run's own s-engine rows (closes "rows equal the
   pirate codes + 7"), which also proves every never-written position is -8;
5. never-written positions all -8 and counted by lost_timesamples; flagged channels -8 with
   Part A scale 0.5;
6. the descriptor block int4.pirate.host_output; 7. no pirate ERROR/FATAL in the log.

Termination never depends on timing: every exit_after_n_files is removed; the harness waits
until every expected record of every writer exists with its full size (or Kotekan exits), lets
the pipeline idle briefly so that an unexpected extra record would appear, then sends SIGINT.
Synthetic verification only. Never run while a correlator owns the GPU (AGENTS.md).
Artifacts: test_charts/results/int4_wp11/<test>/ (git-excluded). TMPDIR must have >= 12 GB
free for test_production_frame.
"""

from __future__ import annotations

import ctypes as ct
import json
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
from test_charts.sim.packet_loss import NativeChartsMetadata, read_product
from test_charts.tests import test_int4_quantizer_gpu as base

ROOT = Path(__file__).resolve().parents[2]
BINARY = base.BINARY
RESULTS = Path(os.environ.get("WP11_RESULTS", ROOT / "test_charts/results/int4_wp11"))
F = iq.F_LOCAL
META = 4 + ct.sizeof(NativeChartsMetadata)
TIME0 = 10 ** 9                      # raw frame i carries time0_fpga = TIME0 + i (provenance)

PLAN_U = [2040, 2042, 2044, 2046, 2048, 2050, 2149, 2151, 2303, 2305, 2853, 3071, 3594, 3838,
          3840, 3842, 3844, 4355, 4608]
PLAN_R = [2040, 2042, 2044, 2046, 2048, 2050, 2552, 2554, 2556, 2558, 2560, 2562, 3064, 3066,
          3068, 3070, 3072, 3074, 3428]
PLAN_P = [6048, 6096, 6144, 6192, 6240, 6288, 6336, 6384, 7152, 7200, 7680]
PLAN_A2 = [2048, 2050, 2052, 2054, 2303, 2305, 4096, 4098, 4352]
PLAN_Z = list(range(2000, 2020, 2))
PLAN_BP = [2040, 2042, 2044, 2046] + [2048 + 256 * i for i in range(40)]


def flags_u(i, t_raw):
    f = np.zeros(t_raw, np.uint8)
    if i == 15:
        f[100:140] = 1
    elif i == 16:
        f[:] = 1
    return f


def no_flags(i, t_raw):
    return np.zeros(t_raw, np.uint8)


def correlator_or_foreign_kotekan():
    """Any running kotekan binary (this suite starts its own only inside a test)."""
    out = subprocess.run(["ps", "-eo", "pid=,comm="], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.split()[-1:] == ["kotekan"]]


def write_frame(path: Path, payload: np.ndarray, seq: int, shard: int, *, mask=False,
                time0=0):
    meta = NativeChartsMetadata()
    meta.fpga_seq_num = seq
    meta.timestamp_step = 1
    meta.frame_counter = -1
    meta.dims = -1
    meta.time0_fpga = time0
    if not mask:
        meta.nfreq = 336
        for f in range(336):
            meta.coarse_freq[f] = shard * 336 + f
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("=I", ct.sizeof(meta)) + bytes(meta) + payload.tobytes())


def write_inputs(inp: Path, starts, flags_fn, t_raw, seed):
    rng = np.random.default_rng(seed)
    for shard in (0, 1):
        for i, s in enumerate(starts):
            flags = flags_fn(i, t_raw)
            raw = rng.integers(0, 256, (t_raw, 336, 64), dtype=np.uint8)
            raw[flags == 1] = 0
            write_frame(inp / f"voltage.shard{shard}_{i:07d}.bin", raw, 320 * s, shard,
                        time0=TIME0 + i)
            write_frame(inp / f"missing.shard{shard}_{i:07d}.bin", flags, 320 * s, shard,
                        mask=True)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def launch(cfg_path: Path, log_path: Path, port: int):
    env = os.environ.copy()
    env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (str(BINARY.resolve().parents[1] / "external/n2k") + ":"
                              + env.get("LD_LIBRARY_PATH", ""))
    log = log_path.open("w")
    proc = subprocess.Popen([str(BINARY.resolve()), "-b", f"127.0.0.1:{port}", "-c",
                             str(cfg_path)], stdout=log, stderr=subprocess.STDOUT, env=env)
    proc._wp11_log = log
    return proc


def stop(proc, timeout=120):
    """SIGINT, then wait; returns (rc, seconds to exit). Kills (and fails later) on a hang."""
    t0 = time.monotonic()
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            proc._wp11_log.close()
            return None, time.monotonic() - t0
    proc._wp11_log.close()
    return proc.returncode, time.monotonic() - t0


def complete(path: Path, size: int) -> bool:
    try:
        return path.stat().st_size == size
    except FileNotFoundError:
        return False


def wait_outputs(proc, expected: dict, timeout: float, settle: float = 3.0):
    """Wait until every expected record has its full size (or Kotekan exits / timeout), then
    `settle` seconds more with no change in the output directories."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        if all(complete(p, n) for p, n in expected.items()):
            break
        time.sleep(0.2)
    dirs = {p.parent for p in expected}

    def listing():
        return sorted((str(f), f.stat().st_size) for d in dirs for f in d.glob("*.bin"))
    snap, t_stable = listing(), time.monotonic()
    while proc.poll() is None and time.monotonic() - t_stable < settle:
        time.sleep(0.25)
        now = listing()
        if now != snap:
            snap, t_stable = now, time.monotonic()
    return all(complete(p, n) for p, n in expected.items())


class Case:
    def __init__(self, starts, *, t_raw=640, w=3, g=400, b=128, r=2, n=4, beams=None,
                 depth=3, fmt="float32", flags=no_flags, min_update=2, seed=1100):
        self.starts, self.t_raw, self.w, self.g = starts, t_raw, w, g
        self.b, self.r, self.n, self.depth, self.fmt = b, r, n, depth, fmt
        self.beams = beams or (0, b)
        self.flags, self.seed = flags, seed
        self.params = dict(window_frames=4, warmup_frames=w, min_update_samples=min_update,
                           reset_gap_frames=g, clip_sigma=4.0)
        self.n_time = t_raw // iq.SEQ_PER_SAMPLE
        self.nb = self.beams[1] - self.beams[0]
        self.decisions = []
        self.emissions = iq.plan_emissions([320 * s for s in starts], t_raw, w, g,
                                           self.decisions)
        self.frame_bytes = iq.pirate_frame_bytes(self.nb)


def add_copy_command(cfg, case: Case, out: Path, *, writer=True):
    for shard in (0, 1):
        gpu = cfg[f"gpu_{shard}"]
        cfg[f"pirate_{shard}"] = dict(cfg[f"exposure_{shard}"], num_frames=case.n,
                                      frame_size=case.frame_bytes)
        gpu["out_buffers"]["pirate"] = f"pirate_{shard}"
        idx = next(i for i, c in enumerate(gpu["commands"])
                   if c["name"] == "cudaChartsBeamformerCommand")
        gpu["commands"].insert(idx, {"name": "cudaChartsMinichunkOutput", "in_buf": "raw",
                                     "out_buf": "pirate",
                                     "gpu_mem_pirate_ring": f"charts.pirate_ring.shard{shard}",
                                     "copy_beam_range": list(case.beams), "cuda_stream": 1})
        if writer:
            cfg[f"write_pirate_{shard}"] = dict(cfg[f"write_exposure_{shard}"],
                                                in_buf=f"pirate_{shard}",
                                                file_name=f"pirate.shard{shard}",
                                                base_dir=out.as_posix())
    for v in cfg.values():
        if isinstance(v, dict) and v.get("kotekan_stage") == "rawFileWrite":
            v.pop("exit_after_n_files", None)
    cfg["log_level"] = "info"


def build(work: Path, case: Case, n_frames=None, edit=None):
    cfg_path, inp, out = base.build_config(
        work, n_frames or len(case.starts), num_beams=case.b, output_format=case.fmt,
        ring_slots=case.r, gpu_depth=case.depth, t_raw=case.t_raw, params=case.params)
    cfg = yaml.safe_load(cfg_path.read_text())
    add_copy_command(cfg, case, out)
    if edit:
        edit(cfg)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path, cfg, inp, out


def expected_records(case: Case, out: Path, cfg):
    exp = {}
    products = ["exposure", "sengine"] + (["intensity"] if case.fmt == "float32" else [])
    for shard in (0, 1):
        for p in products:
            size = cfg[f"{p}_{shard}"]["frame_size"]
            for i in range(len(case.starts)):
                exp[out / f"{p}.shard{shard}_{i:07d}.bin"] = META + size
        for k in range(len(case.emissions)):
            exp[out / f"pirate.shard{shard}_{k:07d}.bin"] = META + case.frame_bytes
    return exp


def written_positions(case: Case, m: int) -> np.ndarray:
    w = np.zeros(iq.MINICHUNK, bool)
    for s in case.starts:
        for x in range(s, s + case.n_time):
            if x // iq.MINICHUNK == m:
                w[x % iq.MINICHUNK] = True
    return w


class MinichunkOutputGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise unittest.SkipTest(f"Kotekan binary missing: {BINARY}")
        if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
            raise unittest.SkipTest("GPU unavailable")
        if base.correlator_running() or correlator_or_foreign_kotekan():
            raise unittest.SkipTest("a correlator/Kotekan owns the GPU (AGENTS.md)")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="charts-wp11-"))
        self.report = {"test": self._testMethodName}

    def tearDown(self):
        dest = RESULTS / self._testMethodName
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("run.yaml", "kotekan.txt"):
            if (self.tmp / name).exists():
                shutil.copyfile(self.tmp / name, dest / name)
        for d in sorted((self.tmp / "out").glob("product.shard*.json")):
            shutil.copyfile(d, dest / d.name)
        (dest / "report.json").write_text(json.dumps(self.report, indent=1, default=str))
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------ running
    def run_case(self, case: Case, timeout=600):
        cfg_path, cfg, inp, out = build(self.tmp, case)
        write_inputs(inp, case.starts, case.flags, case.t_raw, case.seed)
        proc = launch(cfg_path, self.tmp / "kotekan.txt", free_port())
        t0 = time.monotonic()
        exp = expected_records(case, out, cfg)
        try:
            ok = wait_outputs(proc, exp, timeout)
            exited_early = proc.poll()
        finally:
            rc, t_stop = stop(proc)
        self.report.update(run_seconds=round(time.monotonic() - t0, 1), rc=rc,
                           exited_before_sigint=exited_early, stop_seconds=round(t_stop, 2))
        log = (self.tmp / "kotekan.txt").read_text()
        self.assertIsNone(exited_early, log[-4000:])
        self.assertEqual(rc, 0, log[-4000:])
        missing = [p.name for p, n in exp.items() if not complete(p, n)]
        self.assertTrue(ok, f"incomplete records: {missing[:10]}")
        return cfg, out, log

    # ------------------------------------------------------------------ checks
    def check_case(self, case: Case, cfg, out: Path, log: str, received=None):
        mask = base.static_mask()
        b0, b1 = case.beams
        table = []
        for shard in (0, 1):
            pdir = lambda k: (received if received and shard == 0 else out) \
                / f"pirate.shard{shard}_{k:07d}.bin"
            # 1. exactly the predicted records
            files = sorted(p.name for p in out.glob(f"pirate.shard{shard}_*.bin")
                           if not (received and shard == 0))
            if received and shard == 0:
                files = sorted(p.name for p in received.glob(f"pirate.shard{shard}_*.bin"))
            self.assertEqual(files, [f"pirate.shard{shard}_{k:07d}.bin"
                                     for k in range(len(case.emissions))], f"shard {shard}")
            flags = iq.shard_flags(mask, shard)
            part_a = iq.pirate_part_a(case.b, flags, iq.scale_correction(mask))[b0:b1]
            # codes per frame: GPU s-engine rows, and the float reference when available
            p = iq.Int4Params(center=base.CENTERS[shard], **case.params)
            ref = iq.Int4QuantizerReference(case.b, p, channel_flags=flags) \
                if case.fmt == "float32" else None
            builders = {"rows": iq.PirateMinichunks(case.nb)}
            if ref:
                builders["reference"] = iq.PirateMinichunks(case.nb)
            by_m = {m: (k, i, u) for k, (i, m, _, u) in enumerate(case.emissions)}
            opened_in = {m: i for i, d in enumerate(case.decisions) for m in d["opened"]}
            checked, expected_t = set(), None
            for i, s in enumerate(case.starts):
                seq = 320 * s
                rmeta, rows = read_product(out / f"sengine.shard{shard}_{i:07d}.bin", "uint8",
                                           (case.n_time, case.b, F // 2))
                self.assertEqual(rmeta.fpga_seq_num, seq)
                q_rows = iq.sengine_codes(rows)
                builders["rows"].add_frame(seq, q_rows[:, :, b0:b1])
                if ref:
                    _, x = read_product(out / f"intensity.shard{shard}_{i:07d}.bin",
                                        "float32", (case.n_time, F, case.b))
                    _, e = read_product(out / f"exposure.shard{shard}_{i:07d}.bin", "uint8",
                                        (case.n_time, 336))
                    if expected_t is not None and (seq - expected_t) // case.t_raw >= case.g:
                        ref.reset()
                    q_ref = ref.process_frame(x.copy(), e)
                    self.assertEqual(int(np.count_nonzero(q_ref != q_rows)), 0,
                                     f"shard {shard} frame {i}: reference != s-engine rows")
                    builders["reference"].add_frame(seq, q_ref[:, :, b0:b1])
                expected_t = seq + case.t_raw
                # minichunks no later frame touches are final
                nxt = case.starts[i + 1] // iq.MINICHUNK if i + 1 < len(case.starts) else None
                for m in sorted(builders["rows"].chunks):
                    if nxt is not None and m >= nxt:
                        continue
                    if m in by_m:
                        table.append(self.check_record(case, shard, m, by_m[m], pdir, part_a,
                                                       flags, builders, opened_in[m]))
                        checked.add(m)
                    for bld in builders.values():
                        bld.chunks.pop(m, None)
            self.assertEqual(checked, set(by_m) & checked)
            # the last frame's open minichunks are never emitted (D1), all others were checked
            self.assertEqual(checked, set(by_m), f"shard {shard}: unchecked emissions")
            # 6. descriptor
            d = json.loads((out / f"product.shard{shard}.json").read_text())
            h = d["int4"]["pirate"]["host_output"]
            self.assertEqual(h["buffer"], "pirate")
            self.assertEqual(h["copy_beam_range"], [b0, b1])
            self.assertEqual(h["frame_bytes"], case.frame_bytes)
            self.assertEqual(h["num_frames"], case.n)
            self.assertEqual(h["warmup_frames"], case.w)
            self.assertEqual(h["reset_gap_frames"], case.g)
            self.assertEqual(h["align_minichunks"], 8)
            self.assertEqual(d["int4"]["pirate"]["slots"], case.r)
            self.assertEqual(d["int4"]["pirate"]["beams"], case.b)
        # 7. log
        bad = [ln for ln in log.splitlines()
               if ("ERROR" in ln or "FATAL" in ln) and "pirate" in ln.lower()]
        self.assertEqual(bad, [])
        if case.emissions:
            self.assertIn("CHARTS pirate minichunks: first minichunk", log)
        self.report["emissions_predicted"] = [(i, m, seq, u) for i, m, seq, u in case.emissions]
        self.report["records"] = table
        return table

    def check_record(self, case, shard, m, km, pdir, part_a, flags, builders, opened_frame):
        k, frame, unwritten = km
        meta, raw = read_product(pdir(k), "uint8", (case.frame_bytes,))
        # 2. metadata
        self.assertEqual(meta.fpga_seq_num, m * iq.MINICHUNK_SEQ, (shard, k))
        self.assertEqual(meta.fpga_seq_num % iq.MINICHUNK_SEQ, 0)
        if k == 0:
            self.assertEqual(meta.fpga_seq_num % iq.FIRST_MINICHUNK_SEQ, 0)
        self.assertEqual(meta.timestamp_step, 320)
        self.assertEqual(meta.lost_timesamples, unwritten, (shard, k))
        self.assertEqual(meta.frame_counter, k)
        self.assertEqual(meta.dims, -1)
        self.assertEqual(meta.nfreq, 336)
        self.assertEqual(list(meta.coarse_freq[:336]), [shard * 336 + f for f in range(336)])
        self.assertEqual(meta.time0_fpga, TIME0 + opened_frame, (shard, k, m))
        # 3./4. bytes
        result = {"shard": shard, "k": k, "m": m, "fpga_seq_num": meta.fpga_seq_num,
                  "lost_timesamples": meta.lost_timesamples, "time0_frame": opened_frame}
        for name, bld in builders.items():
            exp = np.frombuffer(iq.pirate_frame(part_a, bld.chunks[m]), np.uint8)
            diff = int(np.count_nonzero(exp != raw))
            result[f"bytes_differ_{name}"] = diff
            self.assertEqual(diff, 0, f"shard {shard} record {k} (m {m}) vs {name}")
        # 5. unwritten positions and flagged channels
        _, a, codes = iq.read_pirate_frame(pdir(k), case.nb)
        w = written_positions(case, m)
        self.assertEqual(int((~w).sum()), unwritten)
        self.assertTrue(np.all(codes[:, :, ~w] == iq.MASKED))
        self.assertTrue(np.all(codes[:, flags, :] == iq.MASKED))
        self.assertTrue(np.all(a[:, flags, 0] == np.float16(0.5)))
        good = codes[:, ~flags][:, :, w]
        result["data_code_fraction_good"] = float(np.mean(good != iq.MASKED)) if good.size else 0
        return result

    # ------------------------------------------------------------------ cases
    def test_unaligned_b128(self):
        case = Case(PLAN_U, flags=flags_u, seed=1101)
        self.assertEqual([(m, i, u) for i, m, _, u in case.emissions],
                         [(8, 9, 247), (9, 10, 253), (11, 12, 253), (12, 12, 255),
                          (14, 14, 252), (15, 17, 250), (17, 18, 254)])
        cfg, out, log = self.run_case(case)
        self.check_case(case, cfg, out, log)

    def test_unaligned_b256_beam_range(self):
        case = Case(PLAN_U, b=256, r=3, n=2, beams=(64, 192), depth=1, flags=flags_u,
                    seed=1102)
        self.assertEqual(case.frame_bytes, 132 * 128 * F)
        cfg, out, log = self.run_case(case)
        self.check_case(case, cfg, out, log)

    def test_production_frame(self):
        free = shutil.disk_usage(tempfile.gettempdir()).free
        if free < 12 * 2 ** 30:
            self.skipTest(f"TMPDIR has {free / 2 ** 30:.1f} GiB free, need 12")
        case = Case(PLAN_P, t_raw=15360, w=2, g=20, fmt="none", min_update=16, seed=1103)
        self.assertEqual([(m, i, u) for i, m, _, u in case.emissions],
                         [(24, 8, 0), (25, 8, 224), (27, 9, 240), (28, 10, 176)])
        cfg, out, log = self.run_case(case, timeout=1200)
        table = self.check_case(case, cfg, out, log)
        for r in table:
            if r["m"] == 24:
                self.assertGreater(r["data_code_fraction_good"], 0.9, r)

    def test_statistics_reset(self):
        case = Case(PLAN_R, g=6, seed=1104)
        self.assertEqual([(m, i, u) for i, m, _, u in case.emissions],
                         [(8, 6, 252), (10, 12, 252), (12, 18, 252)])
        cfg, out, log = self.run_case(case)
        self.check_case(case, cfg, out, log)
        self.assertGreaterEqual(log.count("statistics reset at FPGA_SEQ_NUM"), 2 * 3)

    def test_aligned_but_cold(self):
        case = Case(PLAN_A2, g=1000, seed=1105)
        self.assertEqual([(m, i, u) for i, m, _, u in case.emissions], [(16, 8, 252)])
        cfg, out, log = self.run_case(case)
        self.check_case(case, cfg, out, log)

    def test_no_emission(self):
        case = Case(PLAN_Z, seed=1106)
        self.assertEqual(case.emissions, [])
        cfg, out, log = self.run_case(case)
        self.check_case(case, cfg, out, log)
        self.assertFalse(list(out.glob("pirate.shard*")))

    def test_backwards_seq(self):
        case = Case([2048, 2050], seed=1107)
        cfg_path, cfg, inp, out = build(self.tmp, case, n_frames=3)
        write_inputs(inp, [2048, 2050, 2049], no_flags, 640, 1107)
        proc = launch(cfg_path, self.tmp / "kotekan.txt", free_port())
        message = "CHARTS pirate minichunks: FPGA_SEQ_NUM"
        found, deadline = False, time.monotonic() + 120
        try:
            while time.monotonic() < deadline and not found:
                found = message in (self.tmp / "kotekan.txt").read_text()
                if proc.poll() is not None:
                    found = message in (self.tmp / "kotekan.txt").read_text()
                    break
                time.sleep(0.2)
            # A FatalError raised in a cudaProcess thread does not end Kotekan by itself and
            # its shutdown hangs after joining the stages; the same happens without the copy
            # command (the beamformer's own FATAL on this plan), so it is generic, not WP11.
            # The test therefore asserts the message and does not require an exit code.
            exited = proc.poll()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc._wp11_log.close()
        log = (self.tmp / "kotekan.txt").read_text()
        self.report.update(exited_by_itself=exited, found=found)
        self.assertTrue(found, log[-3000:])
        self.assertIn("goes back or overlaps the previous frame (expected >= 656640)", log)
        self.assertFalse(list(out.glob("pirate.shard*")))

    # ------------------------------------------------------------------ backpressure
    def test_backpressure(self):
        from test_charts.sim.backpressure import FifoBackpressure
        case = Case(PLAN_BP, n=3, depth=4, seed=1108)
        self.assertEqual(len(case.emissions), 39)
        cfg_path, cfg, inp, out = build(self.tmp, case)
        write_inputs(inp, case.starts, no_flags, 640, case.seed)
        received = self.tmp / "received"
        rec = META + case.frame_bytes
        slow = FifoBackpressure(out, received, "pirate", 0, 39, rec)
        slow.start()
        port = free_port()
        proc = launch(cfg_path, self.tmp / "kotekan.txt", port)
        sizes = {p: cfg[f"{p}_1"]["frame_size"] + META for p in ("intensity", "exposure",
                                                                    "sengine")}
        sizes["pirate"] = rec
        try:
            stall = slow.observe_stall(proc, port, cfg, sizes)
            # stronger than observe_stall: all of shard 1 completes while shard 0 is held
            exp1 = {p: n for p, n in expected_records(case, out, cfg).items()
                    if ".shard1_" in p.name}
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and not all(complete(p, n)
                                                          for p, n in exp1.items()):
                time.sleep(0.2)
            self.assertTrue(all(complete(p, n) for p, n in exp1.items()))
            held = len(list(out.glob("intensity.shard0_*.bin")))
            self.assertLess(held, len(case.starts))
            stall["shard0_intensity_records_while_held"] = held
            self.report["backpressure"] = stall
            slow.release.set()
            exp0 = {p: n for p, n in expected_records(case, out, cfg).items()
                    if ".shard0_" in p.name and not p.name.startswith("pirate")}
            exp0.update({received / f"pirate.shard0_{k:07d}.bin": rec for k in range(39)})
            ok = wait_outputs(proc, exp0, 600)
            early = proc.poll()
        finally:
            slow.release.set()
            rc, _ = stop(proc)
            slow.finish() if rc == 0 else slow.close()
        log = (self.tmp / "kotekan.txt").read_text()
        self.report.update(rc=rc, exited_before_sigint=early)
        self.assertTrue(ok)
        self.assertIsNone(early)
        self.assertEqual(rc, 0, log[-3000:])
        self.check_case(case, cfg, out, log, received=received)
        shutil.rmtree(received, ignore_errors=True)

    # ------------------------------------------------------------------ teardown
    def test_teardown_blocked_in_claim(self):
        """SIGINT while shard 0's main thread waits for a host frame (consumer held)."""
        from test_charts.sim.backpressure import FifoBackpressure
        case = Case(PLAN_BP, n=2, depth=3, seed=1109)
        cfg_path, cfg, inp, out = build(self.tmp, case)
        write_inputs(inp, case.starts, no_flags, 640, case.seed)
        rec = META + case.frame_bytes
        slow = FifoBackpressure(out, self.tmp / "received", "pirate", 0, 39, rec)
        slow.start()
        port = free_port()
        proc = launch(cfg_path, self.tmp / "kotekan.txt", port)
        sizes = {"pirate": rec}
        try:
            self.report["backpressure"] = slow.observe_stall(proc, port, cfg, sizes)
            # SIGINT while held; the gpu_0 main thread must leave claim_host_frame by itself.
            # rawFileWrite of pirate_0 is blocked in write() on the held FIFO (test fixture,
            # not Kotekan): wait for the GPU stage to report its exit, then let the reader
            # drain so that the writer thread can be joined.
            t0 = time.monotonic()
            proc.send_signal(signal.SIGINT)
            marker = ("Received exit signal from GPU command precondition (Command "
                      "'pirate minichunks: charts.pirate_ring.shard0')")
            while time.monotonic() - t0 < 60 and \
                    marker not in (self.tmp / "kotekan.txt").read_text():
                time.sleep(0.1)
            self.report["claim_exit_seconds"] = round(time.monotonic() - t0, 2)
            self.assertIn(marker, (self.tmp / "kotekan.txt").read_text())
            slow.release.set()
            rc, t_stop = stop(proc, timeout=60)
        finally:
            slow.close()
            if proc.poll() is None:
                proc.kill()
        log = (self.tmp / "kotekan.txt").read_text()
        self.report.update(rc=rc, stop_seconds=t_stop)
        self.assertIsNotNone(rc, "Kotekan hung after SIGINT")
        self.assertEqual(rc, 0, log[-3000:])
        self.assertNotIn("Segmentation", log)

    def test_teardown_in_flight(self):
        """SIGINT while frames and 182 MB copies are in flight (no consumer hold)."""
        starts = [2040, 2042, 2044, 2046] + [2048 + 256 * i for i in range(120)]
        case = Case(starts, n=4, depth=3, seed=1110)
        cfg_path, cfg, inp, out = build(self.tmp, case)
        write_inputs(inp, case.starts, no_flags, 640, case.seed)
        proc = launch(cfg_path, self.tmp / "kotekan.txt", free_port())
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and proc.poll() is None and \
                    len(list(out.glob("pirate.shard1_*.bin"))) < 12:
                time.sleep(0.05)
            early = proc.poll()
            rc, t_stop = stop(proc, timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
        log = (self.tmp / "kotekan.txt").read_text()
        n_files = {s: len(list(out.glob(f"pirate.shard{s}_*.bin"))) for s in (0, 1)}
        self.report.update(rc=rc, stop_seconds=t_stop, files=n_files)
        self.assertIsNone(early, log[-3000:])
        self.assertIsNotNone(rc, "Kotekan hung after SIGINT")
        self.assertEqual(rc, 0, log[-3000:])
        # every complete record that was written is the predicted one
        for s in (0, 1):
            for k in range(n_files[s]):
                path = out / f"pirate.shard{s}_{k:07d}.bin"
                if complete(path, META + case.frame_bytes):
                    meta, _ = read_product(path, "uint8", (case.frame_bytes,))
                    self.assertEqual(meta.fpga_seq_num, case.emissions[k][2])
                    self.assertEqual(meta.frame_counter, k)

    # ------------------------------------------------------------------ rejections
    def rejected(self, message, edit=None, case=None, runtime=False):
        case = case or Case([2048, 2050])
        cfg_path, cfg, inp, out = build(self.tmp, case, n_frames=2, edit=edit)
        if runtime:
            write_inputs(inp, case.starts, no_flags, case.t_raw, 7)
        proc = launch(cfg_path, self.tmp / "kotekan.txt", free_port())
        deadline, rc = time.monotonic() + 120, None
        try:
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None or (runtime and message in
                                      (self.tmp / "kotekan.txt").read_text()):
                    break
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc._wp11_log.close()
        log = (self.tmp / "kotekan.txt").read_text()
        self.assertIn(message, log)
        if not runtime:     # construction errors end Kotekan; run-time FATALs hang (generic)
            self.assertIsNotNone(rc, f"Kotekan did not exit; expected {message!r}")
            self.assertNotEqual(rc, 0)
        return log

    def test_rejections(self):
        def copy0(c):
            return next(x for x in c["gpu_0"]["commands"]
                        if x["name"] == "cudaChartsMinichunkOutput")

        def bf0(c):
            return next(x for x in c["gpu_0"]["commands"]
                        if x["name"] == "cudaChartsBeamformerCommand")

        def move_after(c):
            cmds = c["gpu_0"]["commands"]
            cp = copy0(c)
            cmds.remove(cp)
            cmds.insert(cmds.index(bf0(c)) + 1, cp)

        def ring_zero(c):
            bf0(c)["pirate_ring_minichunks"] = 0
            bf0(c).pop("gpu_mem_pirate_ring")

        def set_copy(**kw):
            return lambda c: copy0(c).update(kw)

        def set_buf(**kw):
            return lambda c: c["pirate_0"].update(kw)

        def no_pool(c):
            c["pirate_0"].pop("metadata_pool")

        def other_pool(c):
            c["chord_pool"] = {"kotekan_metadata_pool": "chordMetadata",
                               "num_metadata_objects": 16}
            c["pirate_0"]["metadata_pool"] = "chord_pool"

        def two_copies(c):
            cmds = c["gpu_0"]["commands"]
            cmds.insert(cmds.index(copy0(c)), dict(copy0(c)))

        def two_beamformers(c):
            cmds = c["gpu_0"]["commands"]
            cmds.insert(cmds.index(bf0(c)) + 1, dict(bf0(c)))

        def shared_out(c):
            c["gpu_1"]["out_buffers"]["pirate"] = "pirate_0"

        def extra_producer(c):
            c["feed_pirate_0"] = {"kotekan_stage": "rawFileRead", "buf": "pirate_0",
                                  "base_dir": "/nonexistent-wp11", "file_name": "x",
                                  "file_ext": "bin", "end_interrupt": False}

        ring = "charts.pirate_ring.shard0"
        cases = [
            ("after_beamformer", move_after, "cudaChartsMinichunkOutput must come before "
             "cudaChartsBeamformerCommand in the command list"),
            ("no_matching_ring", set_copy(gpu_mem_pirate_ring="charts.pirate_ring.nope"),
             "no cudaChartsBeamformerCommand with pirate_ring_minichunks > 0 and "
             "gpu_mem_pirate_ring charts.pirate_ring.nope in"),
            ("ring_disabled", ring_zero, "no cudaChartsBeamformerCommand with "
             f"pirate_ring_minichunks > 0 and gpu_mem_pirate_ring {ring} in"),
            ("frame_size", set_buf(frame_size=132 * 64 * F),
             f"pirate host buffer frame_size mismatch: expected {132 * 128 * F} bytes "
             "(128 beams)"),
            ("one_frame", set_buf(num_frames=1), "pirate host buffer needs at least 2 frames"),
            ("other_pool", other_pool, "pirate host buffer needs a chartsMetadata "
             "metadata_pool"),
            ("no_pool", no_pool, "pirate host buffer needs a chartsMetadata metadata_pool"),
            ("range_empty", set_copy(copy_beam_range=[0, 0]),
             "copy_beam_range must be [begin, end) with 0 <= begin < end <= num_beams = 128"),
            ("range_129", set_copy(copy_beam_range=[0, 129]),
             "copy_beam_range must be [begin, end) with 0 <= begin < end <= num_beams = 128"),
            ("range_float", set_copy(copy_beam_range=[10.5, 20]),
             "copy_beam_range must be [begin, end) with 0 <= begin < end <= num_beams = 128"),
            ("range_bool", set_copy(copy_beam_range=[True, 20]),
             "copy_beam_range must be [begin, end) with 0 <= begin < end <= num_beams = 128"),
            ("two_copies", two_copies, f"pirate ring {ring} on GPU 0 already has a minichunk "
             "output command"),
            ("two_beamformers", two_beamformers, "more than one cudaChartsBeamformerCommand "
             f"writes pirate ring {ring} in"),
            ("in_buf_missing", set_copy(in_buf="missing"),
             "cudaChartsMinichunkOutput in_buf must be the beamformer's raw voltage buffer"),
            ("out_is_in", set_copy(out_buf="raw"), "out_buf voltage_0 is already the in_buf of"),
            ("shared_out", shared_out, "out_buf pirate_0 is already the output of"),
            ("required_flag", set_copy(required_flag="x"),
             "required_flag is not supported by cudaChartsMinichunkOutput"),
        ]
        only = os.environ.get("WP11_REJECTIONS")
        results = {}
        for name, edit, message in cases:
            if only and name not in only.split(","):
                continue
            with self.subTest(name):
                shutil.rmtree(self.tmp, ignore_errors=True)
                self.tmp.mkdir()
                results[name] = "FAILED"
                try:
                    self.rejected(message, edit)
                    results[name] = "passed"
                finally:
                    if results[name] != "passed":
                        dest = RESULTS / self._testMethodName / name
                        dest.mkdir(parents=True, exist_ok=True)
                        for f in ("kotekan.txt", "run.yaml"):
                            if (self.tmp / f).exists():
                                shutil.copyfile(self.tmp / f, dest / f)
        with self.subTest("extra_producer (run time)"):
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp.mkdir()
            results["extra_producer"] = "FAILED"
            self.rejected("producers; cudaChartsMinichunkOutput must be the only one",
                          extra_producer, runtime=True)
            results["extra_producer"] = "passed"
        self.report["rejections"] = results


if __name__ == "__main__":
    unittest.main()
