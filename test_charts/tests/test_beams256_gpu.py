"""B = 256 beams on the fp16 tensor-core path (BEAM_256_PLAN.md WP15 B2).

Run with ~/miniconda3/envs/kotekan_test/bin/python -m test_charts.tests.test_beams256_gpu
    [--results-dir PATH] [--kotekan-bin PATH]      (PYTHONPATH = repository root)

At num_beams = 256 the kernel runs two adjacent 128-beam blocks per fine channel; beams
128..255 are the second block. These tests check:

1. Halves: on a production frame (T_raw = 15360) with weights distinct per (b, f, e), each
   128-beam half of the B = 256 float32 product is bit-identical to a B = 128 run with that
   half's weights (the second block reads its own weights and scales and writes its own
   beams). Negative control: the second half differs from a run with the first half's weights.
2. Numerics at 256: the tensor-core and scalar reference kernels on identical X, both within
   the float64 bound, kernel difference within 2A, one-hot beams in both halves exact,
   all-zero (b, f) exactly 0; tails T = 25 and T = 47. Negative control: the expectation with
   the halves swapped is violated.
3. int8 at 256: reconstruction within the int8 rule through a ring wrap, descriptor
   (shape, beams.computed 256, 16 groups, 16 beam tiles), and output_beam_groups with groups
   past 7 ([0, 9, 15]) bit-identical to slices of the full product.
4. Rejections: num_beams 64, 192, 384; .bin and .npy weight files of the other B; groups
   outside 0..15 or more than 16 groups at 256.
5. The exposure product (packet loss) does not depend on B: byte-identical at 128 and 256.

Synthetic verification only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import yaml

from test_charts.sim import intensity_product as ip
from test_charts.sim.packet_loss import create_packet_loss_yaml, write_frame
from test_charts.sim.pipeline import execute_kotekan
from test_charts.tests import test_beam_selection_gpu as bs
from test_charts.tests import test_stage_c_numerics_gpu as sc
from test_charts.tests import test_stage_d_product_gpu as sd
from test_charts.tests import test_weights_fp16_gpu as wf

_spec = importlib.util.spec_from_file_location(
    "build_beamformer_weights", sc.ROOT / "charts/scripts/build_beamformer_weights.py")
bw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bw)

RESULTS = None
B2, HALF, E, F, U, FF, K = 256, 128, sc.E, sc.F, sc.U, sc.FF, 10
EPS32 = sc.EPS32


def record(name, payload):
    if RESULTS:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")


def concat_weight_files(dst: Path, *parts: Path) -> Path:
    """[B][F][E] .bin files are beam-major, so concatenating them stacks beams."""
    with open(dst, "wb") as out:
        for part in parts:
            with open(part, "rb") as src:
                shutil.copyfileobj(src, out, 64 << 20)
    return dst


def accumulation_allowance(x16, eps, w):
    """A [windows][FF][B] = 4 eps32 (E + K) sum_t (sum_e |W_eff| (|x16| + eps))^2, as in
    test_tensor_core_gpu, for any B."""
    aw = np.abs(sc.fp16_device_weights(w)[3])                        # [B][FF][E]
    awt = np.ascontiguousarray(aw.transpose(1, 2, 0))                # [FF][E][B]
    upper = np.abs(x16).astype(np.float64) + eps
    t = upper.shape[0]
    out = np.zeros((-(-t // K), FF, w.shape[0]))
    for wdx in range(out.shape[0]):
        xs = upper[wdx * K:min(t, (wdx + 1) * K)].transpose(1, 0, 2)  # [FF][t][E]
        out[wdx] = np.sum((xs @ awt) ** 2, axis=1)
    return 4 * EPS32 * (E + K) * out


class Beams256Gpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sd.BINARY.is_file():
            raise unittest.SkipTest(f"no kotekan binary at {sd.BINARY}")
        cls.tmp = tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None)
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def float32_run(self, name, raw, wfile, t_raw, shard, beams, kernel="tensor_core"):
        r = sd.run_product(self.root / name, [raw], t_raw=t_raw, shard=shard, weights_file=wfile,
                           fmt="float32", export_params=False, num_beams=beams,
                           extra={"beamformer_kernel": kernel})
        self.assertEqual(r["rc"], 0, r["log"][-3000:])
        self.assertEqual(len(r["intensity"]), 1, r["log"][-3000:])
        d = ip.load_descriptor(r["descriptor"])
        self.assertEqual(d["intensity"]["shape"][2], beams)
        self.assertEqual(d["beams"]["computed"], beams)
        self.assertEqual(d["beamformer"]["kernel"], kernel)
        return d, ip.read_intensity(d, r["intensity"][0])[1]

    # 1 ------------------------------------------------------------------- halves
    def test_1_halves_bit_identical_production_frame(self):
        t_raw, shard = 15360, 1
        rng = np.random.default_rng(25601)
        raw = sc.encode(rng.integers(-7, 8, (t_raw, F, E)), rng.integers(-7, 8, (t_raw, F, E)))
        lo = sc.write_weights(self.root / "h_lo.bin", wf.distinct_weights(seed=41))
        hi = sc.write_weights(self.root / "h_hi.bin", wf.distinct_weights(seed=42))
        both = concat_weight_files(self.root / "h_256.bin", lo, hi)
        d256, p256 = self.float32_run("h256", raw, both, t_raw, shard, B2)
        _, p_lo = self.float32_run("h128lo", raw, lo, t_raw, shard, HALF)
        _, p_hi = self.float32_run("h128hi", raw, hi, t_raw, shard, HALF)
        u = lambda a: np.ascontiguousarray(a).view(np.uint32)
        m = {"shape": list(p256.shape),
             "first_half_mismatches": int(np.sum(u(p256[..., :HALF]) != u(p_lo))),
             "second_half_mismatches": int(np.sum(u(p256[..., HALF:]) != u(p_hi))),
             "negative_second_half_vs_first_weights": int(np.sum(u(p256[..., HALF:]) != u(p_lo))),
             "zero_tile_max": float(max(np.abs(p256[..., 112:128]).max(),
                                        np.abs(p256[..., 240:256]).max())),
             "weights_device_sha256": d256["weights"]["device"]["effective_sha256"]}
        record("b256_1_halves", m)
        self.assertEqual(m["shape"], [48, FF, B2])
        self.assertEqual(m["first_half_mismatches"], 0, m)
        self.assertEqual(m["second_half_mismatches"], 0, m)
        self.assertGreater(m["negative_second_half_vs_first_weights"], 0.5 * p_lo.size, m)
        self.assertEqual(m["zero_tile_max"], 0.0, m)

    # 2 ------------------------------------------------------------------- numerics
    def check_numerics(self, name, raw, w, t_raw, shard, onehot_beams=()):
        wfile = sc.write_weights(self.root / f"{name}_w.bin", w)
        got = {k: self.float32_run(f"{name}_{k}", raw, wfile, t_raw, shard, B2, kernel=k)[1]
               for k in ("tensor_core", "scalar_reference")}
        x16, eps = sc.fine_fp16(raw, None)
        want, bound, ambig = sc.expected_power(x16, eps, w, K)
        tc = got["tensor_core"].astype(np.float64)
        ref = got["scalar_reference"].astype(np.float64)
        diff = np.abs(tc - ref)
        allowance = accumulation_allowance(x16, eps, w)
        scale = sc.fp16_device_weights(w)[2]                         # [B][FF]
        zero_bf = (scale == 0).T                                     # [FF][B]
        swapped = np.concatenate([w[HALF:], w[:HALF]])
        want_sw, bound_sw, _ = sc.expected_power(x16, eps, swapped, K)
        m = {"t_raw": t_raw, "shard": shard, "windows": int(tc.shape[0]),
             "tensor_core_vs_float64": sc.compare(got["tensor_core"], want, bound, ambig),
             "scalar_vs_float64": sc.compare(got["scalar_reference"], want, bound, ambig),
             "kernel_diff_violations": int(np.sum(diff > 2 * allowance)),
             "kernel_diff_max_over_2A": float(np.max(diff / np.maximum(2 * allowance, 1e-300))),
             "zero_bf_count": int(zero_bf.sum()),
             "zero_bf_max": float(max(np.abs(tc[:, zero_bf]).max(initial=0.0),
                                      np.abs(ref[:, zero_bf]).max(initial=0.0))),
             "negative_swapped_halves_violations": int(np.sum(np.abs(tc - want_sw) > bound_sw))}
        if onehot_beams:
            oh = list(onehot_beams)
            m["onehot_identical"] = bool(np.array_equal(tc[:, :, oh], ref[:, :, oh]))
            m["onehot_tensor_core"] = sc.onehot_check(got["tensor_core"][:, :, oh],
                                                      want[:, :, oh], ambig[:, :, oh],
                                                      n_beams=len(oh))
        record(f"b256_2_{name}", m)
        for key in ("tensor_core_vs_float64", "scalar_vs_float64"):
            self.assertEqual(m[key]["violations"], 0, m)
        self.assertEqual(m["kernel_diff_violations"], 0, m)
        self.assertGreater(m["zero_bf_count"], 0, m)
        self.assertEqual(m["zero_bf_max"], 0.0, m)
        self.assertGreater(m["negative_swapped_halves_violations"], 0, m)
        if onehot_beams:
            self.assertTrue(m["onehot_identical"], m)
            self.assertEqual(m["onehot_tensor_core"]["onehot_violations"], 0, m)
        return m

    def test_2a_codec_partial_tail_t25(self):
        # One-hot beams 0..7 (first block) and 128..135 (second block) at element boundaries.
        # The second block's one-hot elements differ from the first's, so a block reading the
        # other block's weights fails; a few all-zero (b, f) in both blocks.
        raw = sc.codec_fixture(800, seed=2561)
        hi = sc.codec_weights(seed=72)
        hi[:8] = 0
        for b, el in enumerate((2, 16, 33, 47, 48, 61, 7, 20)):
            hi[b, :, el] = 1
        w = np.concatenate([sc.codec_weights(seed=71), hi])
        w[20, 100:164] = 0
        w[HALF + 20, :64] = 0
        self.check_numerics("codec_t800", raw, w, 800, 0,
                            onehot_beams=list(range(8)) + list(range(HALF, HALF + 8)))

    def test_2b_distinct_weights_t47(self):
        raw, _ = sc.fine_fixture(1504, seed=2562)
        w = np.concatenate([wf.distinct_weights(seed=43), wf.distinct_weights(seed=44)])
        self.check_numerics("distinct_t1504", raw, w, 1504, 1)

    # 3 ------------------------------------------------------------------- int8
    def test_3_int8_round_trip_and_groups_past_7(self):
        t_raw, n_frames, depth, shard = 640, 5, 2, 1
        w = np.concatenate([sc.probe_weights(seed=51), sc.probe_weights(seed=52)])
        wfile = sc.write_weights(self.root / "i8_w.bin", np.broadcast_to(w[:, None, :], (B2, FF, E)))
        frames = [sc.fine_fixture(t_raw, seed=2563, n0=i * t_raw, frame_seed=7000 + i)[0]
                  for i in range(n_frames)]
        common = dict(t_raw=t_raw, shard=shard, weights_file=wfile, depth=depth, num_beams=B2)
        ref = sd.run_product(self.root / "i8_f32", frames, fmt="float32", **common)
        q8 = sd.run_product(self.root / "i8_i8", frames, fmt="int8", **common)
        for r in (ref, q8):
            self.assertEqual(r["rc"], 0, r["log"][-3000:])
            self.assertEqual(len(r["intensity"]), n_frames, r["log"][-3000:])
        d, d_ref = ip.load_descriptor(q8["descriptor"]), ip.load_descriptor(ref["descriptor"])
        m = {"descriptor": {"shape": d["intensity"]["shape"], "beams_computed": d["beams"]["computed"],
                            "groups": d["beams"]["groups"],
                            "beam_tiles": d["int8"]["parameters"]["beam_tiles"]},
             "per_frame": []}
        for i in range(n_frames):
            _, i_float = ip.read_intensity(d_ref, ref["intensity"][i])
            codes = ip.read_intensity(d, q8["intensity"][i])
            params = ip.read_quant_params(d, q8["qparams"][i])
            self.assertEqual(codes[0], params[0])
            fm = sd.reconstruction_metrics(d, i_float, codes[1], params[1])
            m["per_frame"].append({k: fm[k] for k in ("violations", "invalid_codes",
                                                      "chunk_extremes_at_endpoints",
                                                      "max_err_over_half_scale")})
        # Selection with groups past 7, against the full 256-beam int8 product of one run.
        groups = [0, 9, 15]
        frames3 = frames[:3]
        base = dict(t_raw=t_raw, weights=wfile, depth=depth, num_beams=B2)
        full = bs.run(self.root / "sel_full", [(shard, frames3, dict(base))], binary=sd.BINARY)
        sel = bs.run(self.root / "sel_g", [(shard, frames3, dict(base, groups=groups))],
                     binary=sd.BINARY)
        for r in (full, sel):
            self.assertEqual(r["rc"], 0, r["log"][-3000:])
            self.assertFalse(r["errors"], r["errors"])
        cmp = bs.compare_selection(bs.load_records(full["shards"][shard]),
                                   bs.load_records(sel["shards"][shard]), groups, shard)
        m["selection"] = cmp
        record("b256_3_int8", m)
        self.assertEqual(m["descriptor"]["shape"][2], B2)
        self.assertEqual(m["descriptor"]["beams_computed"], B2)
        self.assertEqual(m["descriptor"]["groups"], list(range(16)))
        self.assertEqual(m["descriptor"]["beam_tiles"], 16)
        for fm in m["per_frame"]:
            self.assertEqual(fm["violations"], 0, fm)
            self.assertEqual(fm["invalid_codes"], 0, fm)
        self.assertEqual(cmp["frames"], 3, cmp)
        self.assertTrue(all(cmp["codes_bit_identical"]), cmp)
        self.assertTrue(all(cmp["params_bit_identical"]), cmp)
        self.assertTrue(all(cmp["keys_equal"]), cmp)
        self.assertEqual(cmp["descriptor"]["shape"][2], 16 * len(groups))
        self.assertEqual(cmp["descriptor"]["beams"]["groups"], groups)
        self.assertEqual(cmp["descriptor"]["beams"]["computed"], B2)

    # 4 ------------------------------------------------------------------- rejections
    def test_4_rejected_configurations(self):
        t_raw = 288
        raw = [np.zeros((t_raw, F, E), np.uint8)]
        w128 = sc.write_weights(self.root / "rej_w128.bin", sc.codec_weights(seed=9))
        w256 = concat_weight_files(self.root / "rej_w256.bin", w128, w128)
        cases = {
            "num_beams_64": (dict(weights_file=w128, num_beams=HALF, extra={"num_beams": 64}),
                             "num_beams must be 128 or 256"),
            "num_beams_192": (dict(weights_file=w128, num_beams=HALF, extra={"num_beams": 192}),
                              "num_beams must be 128 or 256"),
            "num_beams_384": (dict(weights_file=w128, num_beams=HALF, extra={"num_beams": 384}),
                              "num_beams must be 128 or 256"),
            "weights_128_at_256": (dict(weights_file=w128, num_beams=B2),
                                   "weights_file byte size mismatch"),
            "weights_256_at_128": (dict(weights_file=w256, num_beams=HALF),
                                   "weights_file byte size mismatch"),
        }
        # .npy weights built by the builder, of the other B (shape check of the .npy loader).
        for beams in (HALF, B2):
            bw.main(["build", "--shard", "0", "--pad-zero-beams", "--num-beams", str(beams),
                     "--output-dir", str(self.root / f"rej_npy{beams}")])
        cases["npy_256_at_128"] = (dict(weights_file=self.root / "rej_npy256/weights_fine_shard0.npy",
                                        num_beams=HALF), "shape does not match")
        cases["npy_128_at_256"] = (dict(weights_file=self.root / "rej_npy128/weights_fine_shard0.npy",
                                        num_beams=B2), "shape does not match")
        m = {}
        for name, (kw, needle) in cases.items():
            r = sd.run_product(self.root / f"rej_{name}", raw, t_raw=t_raw, shard=0,
                               fmt="float32", export_params=False, **kw)
            m[name] = {"rc": r["rc"], "outputs": len(r["intensity"]),
                       "message_found": needle in r["log"]}
        group_cases = {
            "group_16": ([16], "entries must be in 0..15"),
            "negative": ([-1], "entries must be in 0..15"),
            "too_many": (list(range(17)), "more than 16 groups"),
        }
        for name, (groups, needle) in group_cases.items():
            r = bs.run(self.root / f"rejg_{name}",
                       [(0, raw, dict(t_raw=t_raw, weights=w256, num_beams=B2, groups=groups,
                                      intensity_groups=None, qparam_groups=B2 // 16))],
                       binary=sd.BINARY)
            m[name] = {"rc": r["rc"], "outputs": len(r["shards"][0]["intensity"]),
                       "message_found": needle in r["log"]}
        record("b256_4_rejected", m)
        for name, v in m.items():
            self.assertNotEqual(v["rc"], 0, (name, v))
            self.assertEqual(v["outputs"], 0, (name, v))
            self.assertTrue(v["message_found"], (name, v))

    # 5 ------------------------------------------------------------------- exposure
    def test_5_exposure_independent_of_beam_count(self):
        nt, frames = 672, 4
        files = {}
        for beams in (HALF, B2):
            p = self.root / f"exp{beams}"
            shutil.rmtree(p, ignore_errors=True)
            inp, out = p / "in", p / "out"
            cfg = create_packet_loss_yaml(p / "run.yaml", inp, out, frames, raw_n_time=nt,
                                          num_beams=beams)
            c = yaml.safe_load(cfg.read_text())
            c["log_level"] = "warn"
            cfg.write_text(yaml.safe_dump(c, sort_keys=False))
            for shard in (0, 1):
                for frame in range(frames):
                    flags = np.zeros(nt, np.uint8)
                    if frame == 1:
                        flags[shard * 33] = 1
                    elif frame == 2:
                        flags[100 + 32 * shard:141 + 32 * shard] = 1
                    raw = np.full((nt, F, E), 1 + (frame + 3 * shard) % 7, np.uint8)
                    raw[flags == 1] = 0
                    seq = 10000 + nt * frame
                    write_frame(inp / f"voltage.shard{shard}_{frame:07d}.bin", raw, seq, shard)
                    write_frame(inp / f"missing.shard{shard}_{frame:07d}.bin", flags, seq, shard,
                                mask=True)
            rc = execute_kotekan(cfg, sd.BINARY, p / "kotekan.log", timeout_s=600)
            self.assertEqual(rc, 0, (p / "kotekan.log").read_text(errors="replace")[-3000:])
            files[beams] = {s: sorted(out.glob(f"exposure.shard{s}_*.bin")) for s in (0, 1)}
        m = {"frames_per_shard": {b: [len(files[b][s]) for s in (0, 1)] for b in files},
             "byte_identical": all(a.read_bytes() == b.read_bytes()
                                   for s in (0, 1) for a, b in zip(files[HALF][s], files[B2][s]))}
        record("b256_5_exposure", m)
        for b in (HALF, B2):
            self.assertEqual(m["frames_per_shard"][b], [frames, frames], m)
        self.assertTrue(m["byte_identical"], m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--kotekan-bin", type=Path)
    args, rest = parser.parse_known_args()
    if args.results_dir:
        RESULTS = args.results_dir
    if args.kotekan_bin:
        sd.BINARY = sc.BINARY = bs.BINARY = args.kotekan_bin.resolve()
    unittest.main(argv=[sys.argv[0]] + rest)
