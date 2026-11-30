"""WP10/WP14: the int4 FRB quantizer on the GPU against the bit-exact reference.

    PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python -m unittest \
        test_charts.tests.test_int4_quantizer_gpu -v

Kotekan runs two shards with handler masks (create_packet_loss_yaml), float32 intensity,
exposure and the per-frame s-engine rows of the int4 quantizer; the pirate minichunk ring is
enabled too (its content is checked through the WP11 copy command, not here). The reference
(test_charts/sim/int4_quantizer.py) is fed the float32 intensity and exposure records of the
same run, in sequence order, and its s-engine rows must equal the GPU rows byte for byte:
- shard 0 with the median centre, shard 1 with the clipped mean;
- startup (incomplete PFB history), lost spectra, a frame with every spectrum lost, a short
  sequence gap (statistics kept) and a long one (every series restarts);
- a static channel mask (flagged channels -8 / level 15) and its descriptor record;
- B = 128 and B = 256; output_format none gives the same rows as float32;
- configuration errors: int4 without masks, none without an int4 output, a pirate ring too
  short for buffer_depth, one int4 GPU name shared by both shards.
Synthetic verification only. Never run while a correlator owns the GPU (AGENTS.md).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest

import numpy as np
import yaml

from test_charts.sim import int4_quantizer as iq
from test_charts.sim.packet_loss import create_packet_loss_yaml, read_product, write_frame

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("KOTEKAN_BIN", ROOT / "build-tc/kotekan/kotekan"))
RESULTS = Path(os.environ["INT4_RESULTS"]) if os.environ.get("INT4_RESULTS") else None
F = iq.F_LOCAL
T_RAW = 640                 # 2 FRB samples per frame: general (unaligned) ring path
N_TIME = T_RAW // iq.SEQ_PER_SAMPLE
SEQ0 = 32 * iq.SEQ_PER_SAMPLE
PARAMS = dict(window_frames=4, warmup_frames=3, min_update_samples=2, reset_gap_frames=6,
              clip_sigma=4.0)
CENTERS = {0: "median", 1: "clipped_mean"}


def correlator_running() -> bool:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any("kotekan" in line and "corr" in line for line in out.splitlines())


def frame_plan(n_frames, t_raw=T_RAW):
    """(seq, missing flags [T_raw]) per frame: lost spectra in frames 2 and 8, every spectrum
    lost in frame 5, a 3-frame gap before frame 13 (kept) and an 8-frame gap before frame 21
    (>= reset_gap_frames: restart)."""
    plan, jump = [], 0
    for i in range(n_frames):
        jump += 3 if i == 13 else 8 if i == 21 else 0
        flags = np.zeros(t_raw, np.uint8)
        if i == 2:
            flags[100:140] = 1
        elif i == 5:
            flags[:] = 1
        elif i == 8:
            flags[t_raw - 7] = 1
        plan.append((SEQ0 + t_raw * (i + jump), flags))
    return plan


def static_mask():
    m = np.zeros(iq.F_TOTAL, np.uint8)
    m[0:32] = 1                         # shard 0: coarse channel 0
    m[5000:5003] = 1
    m[iq.F_LOCAL + 100: iq.F_LOCAL + 164] = 1   # shard 1
    return m


def build_config(work: Path, n_frames: int, *, num_beams=128, output_format="float32",
                 ring_slots=2, masks=True, gpu_depth=3, with_int4=True, t_raw=T_RAW,
                 params=PARAMS):
    inp, out = work / "in", work / "out"
    path = create_packet_loss_yaml(work / "run.yaml", inp, out, n_frames, raw_n_time=t_raw,
                                   gpu_depth=gpu_depth, raw_depth=max(4, gpu_depth),
                                   mask_depth=max(5, gpu_depth), output_depth=max(4, gpu_depth),
                                   num_beams=num_beams)
    cfg = yaml.safe_load(path.read_text())
    cfg["log_level"] = "warn"
    np.save(work / "mask.npy", static_mask())
    for shard in (0, 1):
        gpu = cfg[f"gpu_{shard}"]
        command = next(c for c in gpu["commands"] if c["name"] == "cudaChartsBeamformerCommand")
        command["product_descriptor_file"] = (out / f"product.shard{shard}.json").as_posix()
        if with_int4:
            sengine = f"sengine_{shard}"
            cfg[sengine] = dict(cfg[f"exposure_{shard}"],
                                frame_size=iq.sengine_frame_bytes(num_beams,
                                                                  t_raw // iq.SEQ_PER_SAMPLE))
            gpu["out_buffers"]["sengine"] = sengine
            command.update(gpu_mem_sengine=f"charts.sengine.shard{shard}",
                           out_buf_sengine="sengine", int4_center=CENTERS[shard],
                           int4_window_frames=params["window_frames"],
                           int4_warmup_frames=params["warmup_frames"],
                           int4_min_update_samples=params["min_update_samples"],
                           int4_reset_gap_frames=params["reset_gap_frames"],
                           int4_clip_sigma=params["clip_sigma"],
                           int4_static_mask_file=(work / "mask.npy").as_posix())
            if ring_slots:
                command.update(pirate_ring_minichunks=ring_slots,
                               gpu_mem_pirate_ring=f"charts.pirate_ring.shard{shard}")
            gpu["commands"].append({"name": "cudaOutputData", "in_buf": "raw",
                                    "gpu_mem": f"charts.sengine.shard{shard}",
                                    "out_buf": "sengine", "cuda_stream": 1})
            cfg[f"write_sengine_{shard}"] = dict(cfg[f"write_exposure_{shard}"], in_buf=sengine,
                                                 file_name=f"sengine.shard{shard}")
        if output_format == "none":
            command["output_format"] = "none"
            command.pop("out_buf", None)
            gpu["out_buffers"].pop("intensity")
            gpu["commands"] = [c for c in gpu["commands"]
                               if not (c["name"] == "cudaOutputData"
                                       and c["out_buf"] == "intensity")]
            del cfg[f"intensity_{shard}"], cfg[f"write_intensity_{shard}"]
        if not masks:
            for key in ("in_buf_missing", "out_buf_exposure", "mask_shard_id",
                        "gpu_mem_missing", "gpu_mem_exposure"):
                command.pop(key)
            gpu["in_buffers"].pop("missing")
            gpu["out_buffers"].pop("exposure")
            gpu["commands"] = [c for c in gpu["commands"]
                               if c.get("in_buf") != "missing" and c.get("out_buf") != "exposure"]
            del cfg[f"missing_{shard}"], cfg[f"read_missing_{shard}"]
            del cfg[f"exposure_{shard}"], cfg[f"write_exposure_{shard}"]
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path, inp, out


def write_inputs(inp: Path, plan, seed: int, t_raw=T_RAW):
    rng = np.random.default_rng(seed)
    for shard in (0, 1):
        for i, (seq, flags) in enumerate(plan):
            raw = rng.integers(0, 256, (t_raw, 336, 64), dtype=np.uint8)
            raw[flags == 1] = 0       # replay fixtures pre-zero missing spectra
            write_frame(inp / f"voltage.shard{shard}_{i:07d}.bin", raw, seq, shard)
            write_frame(inp / f"missing.shard{shard}_{i:07d}.bin", flags, seq, shard, mask=True)


def run_kotekan(cfg_path: Path, log_path: Path, timeout=300) -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (str(BINARY.resolve().parents[1] / "external/n2k") + ":"
                              + env.get("LD_LIBRARY_PATH", ""))
    with log_path.open("w") as log:
        proc = subprocess.Popen([str(BINARY.resolve()), "-b", f"127.0.0.1:{port}", "-c",
                                 str(cfg_path)], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            return proc.wait(timeout=timeout)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def reference_rows(out: Path, shard: int, plan, num_beams: int, mask, t_raw=T_RAW,
                   params=PARAMS):
    """Feed the run's float32 intensity and exposure to the reference, in sequence order."""
    n_time = t_raw // iq.SEQ_PER_SAMPLE
    p = iq.Int4Params(center=CENTERS[shard], **params)
    ref = iq.Int4QuantizerReference(num_beams, p, channel_flags=iq.shard_flags(mask, shard))
    expected, rows = None, []
    for i, (seq, _) in enumerate(plan):
        meta, x = read_product(out / f"intensity.shard{shard}_{i:07d}.bin", "float32",
                               (n_time, F, num_beams))
        assert meta.fpga_seq_num == seq
        _, e = read_product(out / f"exposure.shard{shard}_{i:07d}.bin", "uint8", (n_time, 336))
        if expected is not None and (seq - expected) // t_raw >= p.reset_gap_frames:
            ref.reset()
        rows.append(iq.sengine_rows(ref.process_frame(x.copy(), e)))
        expected = seq + t_raw
    return rows


def warm_schedule(out: Path, shard: int, plan, t_raw=T_RAW, params=PARAMS):
    """(possibly warm, any valid window) per frame from the exposure records alone."""
    n_time = t_raw // iq.SEQ_PER_SAMPLE
    count, expected, result = 0, None, []
    for i, (seq, _) in enumerate(plan):
        if expected is not None and (seq - expected) // t_raw >= params["reset_gap_frames"]:
            count = 0
        _, e = read_product(out / f"exposure.shard{shard}_{i:07d}.bin", "uint8", (n_time, 336))
        assert np.all(e == e[:, :1])            # handler masks are time-only
        valid = e[:, 0] == iq.K
        result.append((count >= params["warmup_frames"], bool(valid.any())))
        if valid.sum() >= params["min_update_samples"]:
            count += 1
        expected = seq + t_raw
    return result


def gpu_rows(out: Path, shard: int, plan, num_beams: int, t_raw=T_RAW):
    rows = []
    for i, (seq, _) in enumerate(plan):
        meta, r = read_product(out / f"sengine.shard{shard}_{i:07d}.bin", "uint8",
                               (t_raw // iq.SEQ_PER_SAMPLE, num_beams, F // 2))
        assert meta.fpga_seq_num == seq, (shard, i, meta.fpga_seq_num, seq)
        rows.append(r)
    return rows


class Int4QuantizerGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise unittest.SkipTest(f"Kotekan binary missing: {BINARY}")
        if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
            raise unittest.SkipTest("GPU unavailable")
        if correlator_running():
            raise unittest.SkipTest("a correlator owns the GPU (AGENTS.md)")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="charts-int4-"))

    def tearDown(self):
        if RESULTS:
            dest = RESULTS / self._testMethodName
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("run.yaml", "kotekan.txt"):
                if (self.tmp / name).exists():
                    shutil.copyfile(self.tmp / name, dest / name)
            for d in sorted((self.tmp / "out").glob("product.shard*.json")):
                shutil.copyfile(d, dest / d.name)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_case(self, n_frames, seed, t_raw=T_RAW, **kw):
        cfg, inp, out = build_config(self.tmp, n_frames, t_raw=t_raw, **kw)
        plan = frame_plan(n_frames, t_raw)
        write_inputs(inp, plan, seed, t_raw)
        rc = run_kotekan(cfg, self.tmp / "kotekan.txt", timeout=900)
        self.assertEqual(rc, 0, (self.tmp / "kotekan.txt").read_text()[-4000:])
        return out, plan

    def check_bit_exact(self, out, plan, num_beams, t_raw=T_RAW, params=PARAMS):
        mask = static_mask()
        stats = {}
        for shard in (0, 1):
            ref = reference_rows(out, shard, plan, num_beams, mask, t_raw, params)
            got = gpu_rows(out, shard, plan, num_beams, t_raw)
            for i, (r, g) in enumerate(zip(ref, got)):
                bad = np.count_nonzero(r != g)
                self.assertEqual(bad, 0, f"shard {shard} frame {i}: {bad} bytes differ")
            levels = [iq.sengine_levels(g) for g in got]
            data = [int(np.count_nonzero(lv != 15)) for lv in levels]
            stats[shard] = data
            # Independent of the reference: no series can be warm before warmup_frames frames
            # with min_update_samples valid windows since the start or a long-gap restart
            # (all 15); once that many frames have passed, frames with a valid window carry
            # data codes. Frame 5 (every spectrum lost) never does.
            for i, (warm, any_valid) in enumerate(warm_schedule(out, shard, plan, t_raw,
                                                                params)):
                if not warm or not any_valid:
                    self.assertEqual(data[i], 0, f"shard {shard} frame {i} should be all 15")
                else:
                    self.assertGreater(data[i], 0, f"shard {shard} frame {i} has no data codes")
            if len(data) > 5:
                self.assertEqual(data[5], 0)
            self.assertGreater(sum(data), 0)
            flagged = iq.shard_flags(mask, shard)
            pos = F - 1 - np.flatnonzero(flagged)
            for lv in levels:
                self.assertTrue(np.all(lv[:, :, pos] == 15))
        return stats

    def test_bit_exact_b128(self):
        out, plan = self.run_case(26, seed=401)
        stats = self.check_bit_exact(out, plan, 128)
        for shard in (0, 1):
            d = json.loads((out / f"product.shard{shard}.json").read_text())
            int4 = d["int4"]
            self.assertEqual(int4["statistics"]["center"], CENTERS[shard])
            self.assertEqual(int4["static_mask"]["sha256"],
                             iq.file_sha256(self.tmp / "mask.npy"))
            self.assertEqual(int4["static_mask"]["flagged_in_band"], int(static_mask().sum()))
            self.assertAlmostEqual(int4["scale_correction"], iq.scale_correction(static_mask()))
            self.assertEqual(int4["pirate"]["slots"], 2)
            self.assertEqual(int4["sengine"]["shape"], [N_TIME, 128, F // 2])
            self.assertEqual(int4["sengine"]["subband_range"], [2, 4] if shard == 0 else [0, 2])
            self.assertEqual(d["intensity"]["dtype"], "float32")
        if RESULTS:
            (RESULTS / "b128_data_levels.json").write_text(json.dumps(stats))

    def test_bit_exact_b256(self):
        out, plan = self.run_case(26, seed=402, num_beams=256)
        self.check_bit_exact(out, plan, 256)

    def test_bit_exact_production_frame(self):
        """T_raw = 15360: 48 windows, aligned seq (the 8-byte ring path), 16-sample updates,
        lost spectra in frame 2."""
        params = dict(PARAMS, warmup_frames=2, min_update_samples=16)
        out, plan = self.run_case(5, seed=405, t_raw=15360, params=params)
        stats = self.check_bit_exact(out, plan, 128, 15360, params)
        self.assertTrue(all(stats[s][3] > 0.9 * 48 * F * 128 for s in (0, 1)), stats)
        if RESULTS:
            (RESULTS / "production_data_levels.json").write_text(json.dumps(stats))

    def test_output_none_equals_float32(self):
        out_f, plan = self.run_case(8, seed=403)
        rows_f = {s: gpu_rows(out_f, s, plan, 128) for s in (0, 1)}
        shutil.rmtree(self.tmp)
        self.tmp.mkdir()
        out_n, _ = self.run_case(8, seed=403, output_format="none")
        self.assertFalse(list(out_n.glob("intensity.shard*")))
        for s in (0, 1):
            for i, (a, b) in enumerate(zip(rows_f[s], gpu_rows(out_n, s, plan, 128))):
                np.testing.assert_array_equal(a, b, err_msg=f"shard {s} frame {i}")
        d = json.loads((out_n / "product.shard0.json").read_text())
        self.assertEqual(d["intensity"]["dtype"], "none")

    def rejected(self, message, n_frames=2, edit=None, **kw):
        """Construction must fail with `message` (before any input is read)."""
        cfg, inp, _ = build_config(self.tmp, n_frames, **kw)
        if edit:
            c = yaml.safe_load(cfg.read_text())
            edit(c)
            cfg.write_text(yaml.safe_dump(c, sort_keys=False))
        rc = run_kotekan(cfg, self.tmp / "kotekan.txt", timeout=120)
        log = (self.tmp / "kotekan.txt").read_text()
        self.assertNotEqual(rc, 0)
        self.assertIn(message, log)

    def test_rejects_int4_without_masks(self):
        self.rejected("int4 outputs require the handler masks", masks=False)

    def test_rejects_none_without_int4(self):
        self.rejected("output_format: none requires an int4 output", output_format="none",
                      with_int4=False)

    def test_rejects_short_ring(self):
        # T = 48: R = 2 reuses a slot 5 frames after its minichunk completes; depth 6 > 5.
        self.rejected("is too small for buffer_depth 6", t_raw=15360, gpu_depth=6,
                      params=dict(PARAMS, min_update_samples=16))

    def test_rejects_shared_gpu_name(self):
        def same_name(c):
            for shard in (0, 1):
                cmd = next(x for x in c[f"gpu_{shard}"]["commands"]
                           if x["name"] == "cudaChartsBeamformerCommand")
                cmd["gpu_mem_pirate_ring"] = "charts.pirate_ring.common"
        self.rejected("GPU memory name charts.pirate_ring.common is already used",
                      edit=same_name)


class RingDepthCheck(unittest.TestCase):
    """The ring/buffer_depth rule of the command (PIRATE_INT4_OUTPUT_PLAN.md 5.2), as the
    command computes it: floor((256 (R - 1) + 1) / T) >= buffer_depth."""

    def test_reuse_distance(self):
        reuse = lambda r, t: (256 * (r - 1) + 1) // t
        self.assertEqual(reuse(2, 48), 5)     # R = 2 safe up to buffer_depth 5 (plan 5.2)
        self.assertEqual(reuse(3, 48), 10)
        self.assertEqual(reuse(2, 2), 128)


if __name__ == "__main__":
    unittest.main()
