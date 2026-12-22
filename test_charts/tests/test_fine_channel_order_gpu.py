"""GPU: tone verification of ascending RF fine-channel order in production Kotekan.

Run with ~/miniconda3/envs/kotekan_test/bin/python -m test_charts.tests.test_fine_channel_order_gpu
[--results-dir PATH] [--kotekan-bin PATH]

Injects raw F-engine bytes (SIGN_CONVENTION.md: real = high nibble, imag = low nibble) carrying
tones x[t] = A * exp(+2 pi i (u0 - 15.5) t / 32) for u0 in {3, 28} through Kotekan on both
shards 0 and 1. Verifies argmax == u0 and >= 20 dB rejection over the mirror bin 31 - u0 in:
  * the production fp16 fine voltage dump (gpu_mem_fine),
  * the production float32 beamformed intensity (zenith beam B/2),
  * the GPU reference upchannelizer, and
  * asymmetric upchan_gain G[u] = 1 + u/31 scaling at u0 (not 31 - u0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from test_charts.sim.constants import (
    DEFAULT_ANTENNAS,
    LOCAL_FREQUENCY_CHANNELS,
    UPCHANNELIZED_FACTOR,
)
from test_charts.tests import test_fine_channel_order as fco
from test_charts.tests import test_reference_upchan_gpu as r1

U = UPCHANNELIZED_FACTOR
F = LOCAL_FREQUENCY_CHANNELS
E = DEFAULT_ANTENNAS
B = 128
ZENITH_BEAM = B // 2
T_RAW = 640  # 20 fine spectra -> 2 K=10 windows (window 1 is steady state)
CHAN_FOR_U0 = {3: 10, 28: 20}
MIN_MIRROR_REJECTION_DB = 20.0

BINARY = r1.BINARY
RESULTS: Path | None = None


def make_tone_frame(t_raw: int) -> np.ndarray:
    """[t_raw][F][E] raw F-engine bytes with u0=3 in coarse f=10 and u0=28 in coarse f=20."""
    raw = np.zeros((t_raw, F, E), dtype=np.uint8)
    for u0, f_idx in CHAN_FOR_U0.items():
        raw[:, f_idx, :] = fco.raw_tone_bytes(u0, t_raw)[:, None]
    return raw


class FineChannelOrderGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise unittest.SkipTest(f"no kotekan binary at {BINARY}")
        cls.tmp = tempfile.TemporaryDirectory(prefix="b2_fine_order_", dir=r1.WORK_ROOT)
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tone_peaks_at_u0_both_shards(self):
        frames = {s: [make_tone_frame(T_RAW)] for s in (0, 1)}
        run = r1.run_pipeline(
            self.root / "unity",
            frames,
            t_raw=T_RAW,
            depth=2,
            sequences=[0],
            fine_output=True,
            reference=True,
            fmt="float32",
            binary=BINARY,
        )
        self.assertEqual(run["rc"], 0, run["log"][-3000:])
        report = {}
        for shard in (0, 1):
            _, prod_fine = r1.read_fine(run["files"]["fine", shard][0], T_RAW)
            _, ref_re = r1.read_ref(run["files"]["fine_ref_re", shard][0], T_RAW)
            _, ref_im = r1.read_ref(run["files"]["fine_ref_im", shard][0], T_RAW)
            _, intensity = r1.read_product(
                run["files"]["intensity", shard][0], "float32", (T_RAW // (U * 10), F * U, B)
            )
            prod_c = prod_fine[..., 0].astype(np.float64) + 1j * prod_fine[..., 1].astype(np.float64)
            prod_c = prod_c.reshape(T_RAW // U, F, U, E)
            ref_c = (ref_re.astype(np.float64) + 1j * ref_im.astype(np.float64)).reshape(
                T_RAW // U, F, U, E
            )
            inten_g = intensity.reshape(-1, F, U, B)

            for u0, f_idx in CHAN_FOR_U0.items():
                mirror = (U - 1) - u0
                p_prod = np.mean(np.abs(prod_c[3:, f_idx, :, 0]) ** 2, axis=0)
                p_ref = np.mean(np.abs(ref_c[3:, f_idx, :, 0]) ** 2, axis=0)
                p_int = inten_g[1, f_idx, :, ZENITH_BEAM].astype(np.float64)

                for stage, spec in (("prod_fine", p_prod), ("ref_r1", p_ref), ("intensity", p_int)):
                    with self.subTest(shard=shard, u0=u0, stage=stage):
                        peak = int(np.argmax(spec))
                        ratio_db = float(10.0 * np.log10(spec[u0] / max(spec[mirror], 1e-30)))
                        report[f"shard{shard}_u{u0}_{stage}"] = {
                            "argmax": peak,
                            "mirror_rejection_db": ratio_db,
                        }
                        self.assertEqual(peak, u0, f"shard={shard} u0={u0} {stage}: argmax={peak}")
                        self.assertGreaterEqual(ratio_db, MIN_MIRROR_REJECTION_DB,
                                                f"shard={shard} u0={u0} {stage}: {ratio_db:.2f} dB")

        if RESULTS:
            RESULTS.mkdir(parents=True, exist_ok=True)
            (RESULTS / "ac2_tone_both_shards.json").write_text(json.dumps(report, indent=2) + "\n")

    def test_asymmetric_gain_scales_output_bin_u0(self):
        g_asym = [float(np.float32(1.0 + u / (U - 1))) for u in range(U)]
        frames = {0: [make_tone_frame(T_RAW)]}
        run_u = r1.run_pipeline(
            self.root / "gain_unity", frames, t_raw=T_RAW, depth=2, sequences=[0],
            gains={0: [1.0] * U}, fmt="float32", binary=BINARY,
        )
        run_g = r1.run_pipeline(
            self.root / "gain_asym", frames, t_raw=T_RAW, depth=2, sequences=[0],
            gains={0: g_asym}, fmt="float32", binary=BINARY,
        )
        self.assertEqual(run_u["rc"], 0, run_u["log"][-3000:])
        self.assertEqual(run_g["rc"], 0, run_g["log"][-3000:])
        _, i_u = r1.read_product(run_u["files"]["intensity", 0][0], "float32", (2, F * U, B))
        _, i_g = r1.read_product(run_g["files"]["intensity", 0][0], "float32", (2, F * U, B))
        i_u = i_u.reshape(2, F, U, B)
        i_g = i_g.reshape(2, F, U, B)
        for u0, f_idx in CHAN_FOR_U0.items():
            with self.subTest(u0=u0):
                ratio = float(i_g[1, f_idx, u0, ZENITH_BEAM] / i_u[1, f_idx, u0, ZENITH_BEAM])
                expected = g_asym[u0] ** 2
                mirror_expected = g_asym[(U - 1) - u0] ** 2
                self.assertAlmostEqual(ratio, expected, delta=0.02 * expected)
                self.assertGreater(abs(ratio - mirror_expected), 0.5)


def main():
    global RESULTS, BINARY
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--kotekan-bin", type=Path)
    args, rest = parser.parse_known_args()
    RESULTS = args.results_dir
    BINARY = args.kotekan_bin or BINARY
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)


if __name__ == "__main__":
    main()
