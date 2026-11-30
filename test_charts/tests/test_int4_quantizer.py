"""CPU tests of the int4 FRB quantizer reference (test_charts/sim/int4_quantizer.py).

    PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python -m unittest \
        test_charts.tests.test_int4_quantizer -v

The reference is the contract of cudaChartsInt4Quantizer (PIRATE_INT4_OUTPUT_PLAN.md WP10,
WP14); the GPU test (test_int4_quantizer_gpu) compares the kernel with it bit for bit. These
tests check the reference itself: the code rule and its -8 cases, causality, the streaming
statistics on Gaussian and Gamma noise (the centre bias of section 4.1), robustness to a
pulse, the restart after a level step, minichunk placement, Part A, the s-engine rows and
the packing against the pirate team's protocol.pack_int4 (skipped without ~/pirate).
Synthetic verification only.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from test_charts.sim import int4_quantizer as iq

F32 = np.float32
PIRATE_REPO = Path(os.environ.get("PIRATE_REPO", Path.home() / "pirate"))
PIRATE_PROTOCOL = "origin/charts-64beams:charts/07_emitter/protocol.py"


def load_pirate_protocol():
    """protocol.py of the CHARTS pirate fork (imports only socket, struct, numpy)."""
    try:
        text = subprocess.run(["git", "-C", str(PIRATE_REPO), "show", PIRATE_PROTOCOL],
                              check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    tmp = Path(tempfile.mkdtemp(prefix="pirate_protocol_"))
    path = tmp / "pirate_protocol.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("pirate_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exposure_ok(n_time, n_freq):
    return np.full((n_time, n_freq // iq.U), iq.K, np.uint8)


def warm_state(qz, m, s):
    qz.m[...] = F32(m)
    qz.s[...] = F32(s)
    qz.n_upd[...] = qz.p.warmup_frames
    qz.stale[...] = 0


def run_frames(qz, frames, exposure=None):
    out = []
    for x in frames:
        e = exposure_ok(x.shape[0], x.shape[1]) if exposure is None else exposure
        out.append(qz.process_frame(x, e))
    return out


class CodeRule(unittest.TestCase):
    F, B, T = 32, 32, 8

    def setUp(self):
        self.qz = iq.Int4QuantizerReference(self.B, iq.Int4Params(), n_freq=self.F)
        warm_state(self.qz, 10.0, 4.0)        # 2 / s = 0.5 exactly

    def frame(self, values):
        x = np.full((self.T, self.F, self.B), F32(10.0), F32)
        x[: len(values), 0, 0] = np.asarray(values, F32)
        return x

    def test_round_half_even_and_clip(self):
        # x - m = 1, 3, 5, -1, -3, 100, -100, 14  ->  y = 0.5, 1.5, 2.5, -0.5, -1.5, 50, -50, 7
        x = self.frame([11, 13, 15, 9, 7, 110, -90, 24])
        q = self.qz.codes(x, exposure_ok(self.T, self.F))
        self.assertEqual(q[:, 0, 0].tolist(), [0, 2, 2, 0, -2, 7, -7, 7])
        self.assertTrue(np.all(q[:, 1:, :] == 0))

    def test_masked_cases(self):
        x = self.frame([11, np.nan, np.inf, -np.inf, 13, 13, 13, 13])
        e = exposure_ok(self.T, self.F)
        e[4, 0] = iq.K - 1                    # window 4 lost one spectrum: invalid
        q = self.qz.codes(x, e)
        self.assertEqual(q[:, 0, 0].tolist(), [0, -8, -8, -8, -8, 2, 2, 2])
        self.assertTrue(np.all(q[4, : iq.U, :] == iq.MASKED))     # whole coarse channel
        self.assertTrue(np.all(q[4, iq.U:, :] == 0))

    def test_flagged_not_warm_and_degenerate(self):
        flags = np.zeros(self.F, bool)
        flags[3] = True
        qz = iq.Int4QuantizerReference(self.B, iq.Int4Params(), channel_flags=flags,
                                       n_freq=self.F)
        warm_state(qz, 10.0, 4.0)
        qz.n_upd[5, 1] = qz.p.warmup_frames - 1           # not warm
        qz.s[6, 2] = 0                                    # zero-weight beam
        qz.s[7, 3] = F32(1e-6) * F32(1e7) * F32(0.5)      # s <= 1e-6 |m|
        qz.m[7, 3] = F32(1e7)
        qz.m[8, 4] = F32(np.nan)
        qz.s[9, 5] = F32(np.inf)
        qz.m[10, 6] = F32(0)
        qz.s[10, 6] = F32(1e-40)                          # denormal: 2 / s = inf
        q = qz.codes(np.full((self.T, self.F, self.B), F32(13.0), F32),
                     exposure_ok(self.T, self.F))
        for g, b in [(5, 1), (6, 2), (7, 3), (8, 4), (9, 5), (10, 6)]:
            self.assertTrue(np.all(q[:, g, b] == iq.MASKED), (g, b))
        self.assertTrue(np.all(q[:, 3, :] == iq.MASKED))
        self.assertTrue(np.all(q[:, 0, :] == 2))

    def test_percentiles_are_type_8(self):
        rng = np.random.default_rng(1)
        for n in (2, 16, 47, 48):
            x = rng.standard_normal((48, 500)).astype(F32)
            x[n:] = np.inf                                   # rejected samples sort last
            v = np.sort(x, axis=0)
            for p in (iq.P16, iq.P50, iq.P84):
                ref = np.percentile(x[:n].astype(np.float64), float(p) * 100, axis=0,
                                    method="median_unbiased")
                ours = iq._percentile_sorted(v, np.full(500, n), p)
                np.testing.assert_allclose(ours, ref, atol=2e-6, err_msg=f"n={n} p={p}")

    def test_params_validation(self):
        for bad in (dict(center="mean"), dict(window_frames=0), dict(clip_sigma=0.0),
                    dict(min_update_samples=1), dict(warmup_frames=0)):
            with self.assertRaises(ValueError):
                iq.Int4Params(**bad)


class Statistics(unittest.TestCase):
    F, B, T = 64, 32, 48

    def noise(self, rng, n_frames, dist):
        shape = (n_frames, self.T, self.F, self.B)
        if dist == "gauss":
            return (100.0 + 5.0 * rng.standard_normal(shape)).astype(F32)
        return rng.gamma(10.0, 1.0, shape).astype(F32)

    def test_gaussian_convergence(self):
        for center in iq.CENTERS:
            with self.subTest(center=center):
                rng = np.random.default_rng(10)
                qz = iq.Int4QuantizerReference(self.B, iq.Int4Params(center=center),
                                               n_freq=self.F)
                frames = self.noise(rng, 60, "gauss")
                codes = run_frames(qz, frames)
                self.assertTrue(all(np.all(c == iq.MASKED) for c in codes[:20]))
                self.assertFalse(np.any(codes[20] == iq.MASKED))
                expected_s = 5.0 * (0.9945 if center == "median" else 1.0)
                self.assertLess(abs(float(qz.m.mean()) - 100.0), 0.05 * 5.0)
                self.assertLess(abs(float(qz.s.mean()) / expected_s - 1.0), 0.02)
                q = np.stack(codes[30:]).astype(np.float64)
                self.assertLess(abs(q.mean()), 0.05)
                # 2 levels per sigma; rint adds 1/12 level^2 of variance
                self.assertLess(abs(q.std() / np.sqrt((2 * 5.0 / expected_s) ** 2 + 1 / 12)
                                    - 1.0), 0.03)

    def test_gamma_center_bias(self):
        """Section 4.1: Gamma(10) noise (K = 10 power sums). The median centre leaves a
        positive mean of ~0.107 sigma per channel; the clipped mean does not."""
        means = {}
        for center in iq.CENTERS:
            rng = np.random.default_rng(11)
            qz = iq.Int4QuantizerReference(self.B, iq.Int4Params(center=center),
                                           n_freq=self.F)
            codes = run_frames(qz, self.noise(rng, 60, "gamma"))
            means[center] = float(np.stack(codes[30:]).astype(np.float64).mean()) / 2.0
        self.assertGreater(means["median"], 0.07)
        self.assertLess(means["median"], 0.15)
        self.assertLess(abs(means["clipped_mean"]), 0.03)

    def test_pulse_does_not_inflate_spread(self):
        for center in iq.CENTERS:
            with self.subTest(center=center):
                rng = np.random.default_rng(12)
                qz = iq.Int4QuantizerReference(self.B, iq.Int4Params(center=center),
                                               n_freq=self.F)
                frames = self.noise(rng, 41, "gauss")
                run_frames(qz, frames[:40])
                s_before = qz.s.copy()
                clean = frames[40].copy()
                pulsed = frames[40].copy()
                pulsed[20:25] += F32(50 * 5.0)          # 5 samples of +50 sigma, all series
                q_clean = qz.codes(clean, exposure_ok(self.T, self.F))
                q_pulse = qz.process_frame(pulsed, exposure_ok(self.T, self.F))
                # causal: the pulse changes only its own samples in its own frame
                np.testing.assert_array_equal(np.delete(q_pulse, range(20, 25), axis=0),
                                              np.delete(q_clean, range(20, 25), axis=0))
                self.assertTrue(np.all(q_pulse[20:25] == 7))
                ratio = qz.s / s_before
                self.assertLess(float(np.abs(ratio - 1).max()), 0.06)
                self.assertLess(abs(float(ratio.mean()) - 1), 0.01)

    def test_level_step_restarts_series(self):
        p = iq.Int4Params(center="median", window_frames=20, warmup_frames=20)
        rng = np.random.default_rng(13)
        qz = iq.Int4QuantizerReference(self.B, p, n_freq=self.F)
        frames = self.noise(rng, 110, "gauss")
        frames[40:] += F32(100.0)                       # +20 sigma from frame 40
        codes = run_frames(qz, frames)
        self.assertTrue(np.all(codes[45] == 7))         # stale: saturated, statistics kept
        # stale reaches window_frames after frame 59 -> restart; frame 60 boots, frames
        # 60..79 are warm-up (-8); frame 80 emits with the new level.
        self.assertTrue(np.all(codes[59] == 7))
        self.assertTrue(all(np.all(codes[f] == iq.MASKED) for f in range(60, 80)))
        self.assertFalse(np.any(codes[80] == iq.MASKED))
        self.assertLess(abs(float(qz.m.mean()) - 200.0), 0.25)

    def test_packet_loss_and_min_update(self):
        p = iq.Int4Params(min_update_samples=16)
        qz = iq.Int4QuantizerReference(self.B, p, n_freq=self.F)
        warm_state(qz, 100.0, 5.0)
        x = np.full((self.T, self.F, self.B), F32(100.0), F32)
        e = exposure_ok(self.T, self.F)
        e[: self.T - 15] = 0                            # only 15 valid windows: no update
        before = qz.state()
        q = qz.process_frame(x, e)
        self.assertTrue(np.all(q[: self.T - 15] == iq.MASKED))
        self.assertTrue(np.all(q[self.T - 15:] == 0))
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(qz, key), value)
        e[self.T - 16] = iq.K                           # 16 valid windows: update
        qz.process_frame(x, e)
        self.assertTrue(np.all(qz.n_upd == p.warmup_frames + 1))


class Minichunks(unittest.TestCase):
    F, B, T = 32, 32, 48

    def frame_codes(self, j):
        q = np.empty((self.T, self.F, self.B), np.int8)
        q[...] = ((j * self.T + np.arange(self.T)) % 15 - 7)[:, None, None]
        return q

    def test_sixteen_frame_pattern(self):
        mc = iq.PirateMinichunks(self.B, self.F)
        touched = [mc.add_frame(j * 15360, self.frame_codes(j)) for j in range(16)]
        self.assertEqual(touched[5], [0, 1])
        self.assertEqual(touched[10], [1, 2])
        self.assertTrue(all(len(t) == 1 for j, t in enumerate(touched) if j not in (5, 10)))
        self.assertEqual(sorted(mc.chunks), [0, 1, 2])
        for m, chunk in mc.chunks.items():
            self.assertFalse(np.any(chunk == iq.MASKED))
            expected = ((m * 256 + np.arange(256)) % 15 - 7).astype(np.int8)
            np.testing.assert_array_equal(chunk[3, 7], expected)
        self.assertEqual(iq.FIRST_MINICHUNK_SEQ % iq.MINICHUNK_SEQ, 0)

    def test_seq_jump_leaves_masked_and_backwards_rejected(self):
        mc = iq.PirateMinichunks(self.B, self.F)
        for j in (0, 1, 2, 8):
            mc.add_frame(j * 15360, self.frame_codes(j))
        self.assertTrue(np.all(mc.chunks[0][:, :, 144:] == iq.MASKED))
        self.assertFalse(np.any(mc.chunks[0][:, :, :144] == iq.MASKED))
        self.assertTrue(np.all(mc.chunks[1][:, :, :128] == iq.MASKED))
        self.assertFalse(np.any(mc.chunks[1][:, :, 128:176] == iq.MASKED))
        with self.assertRaises(ValueError):
            mc.add_frame(7 * 15360, self.frame_codes(7))
        with self.assertRaises(ValueError):
            mc.add_frame(9 * 15360 + 1, self.frame_codes(9))


class PirateFormat(unittest.TestCase):
    def test_pack_matches_pirate_protocol(self):
        protocol = load_pirate_protocol()
        if protocol is None:
            self.skipTest(f"{PIRATE_PROTOCOL} not available in {PIRATE_REPO}")
        rng = np.random.default_rng(20)
        q = rng.integers(-8, 8, (4, 32, 256)).astype(np.int8)
        np.testing.assert_array_equal(iq.pack_int4(q), protocol.pack_int4(q.view(np.uint8)))
        self.assertEqual(iq.pack_int4(np.array([-8, -8], np.int8)).tolist(), [0x88])
        self.assertEqual(iq.pack_int4(np.array([1, -1], np.int8)).tolist(), [0xF1])

    def test_part_a_scale_correction_and_frame_layout(self):
        mask = np.zeros(iq.F_TOTAL, bool)
        mask[100:1100] = True                     # shard 0
        mask[iq.F_LOCAL + 5: iq.F_LOCAL + 509] = True   # shard 1
        c = iq.scale_correction(mask)
        self.assertAlmostEqual(c, np.sqrt(21504 / 20000))
        for shard in (0, 1):
            flags = iq.shard_flags(mask, shard)
            a = iq.pirate_part_a(16, flags, c)
            good = np.float16(np.float32(0.5 * c))
            self.assertTrue(np.all(a[:, ~flags, 0] == good))
            self.assertTrue(np.all(a[:, flags, 0] == np.float16(0.5)))
            self.assertTrue(np.all(a[..., 1] == 0))
        self.assertEqual(iq.scale_correction(None), 1.0)
        codes = np.full((2, iq.F_LOCAL, 256), -8, np.int8)
        codes[1, 3, 4:6] = [1, -1]
        frame = iq.pirate_frame(iq.pirate_part_a(2, np.zeros(iq.F_LOCAL, bool), 1.0), codes)
        self.assertEqual(len(frame), iq.pirate_frame_bytes(2))
        off = 4 * 2 * iq.F_LOCAL
        self.assertEqual(frame[:2], np.float16(0.5).tobytes())
        self.assertEqual(frame[off + 128 * (1 * iq.F_LOCAL + 3) + 2], 0xF1)
        self.assertEqual(frame[off], 0x88)

    def test_static_mask_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "mask.npy"
            m = np.zeros(iq.F_TOTAL, np.uint8)
            m[7] = 1
            np.save(good, m)
            loaded = iq.load_static_mask(good)
            self.assertEqual(loaded.dtype, bool)
            self.assertEqual(int(loaded.sum()), 1)
            self.assertEqual(len(iq.file_sha256(good)), 64)
            for bad in (np.zeros(iq.F_LOCAL, bool), np.full(iq.F_TOTAL, 2, np.uint8),
                        np.zeros(iq.F_TOTAL, np.float32)):
                path = Path(tmp) / "bad.npy"
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    iq.load_static_mask(path)
        with self.assertRaises(ValueError):
            iq.scale_correction(np.ones(iq.F_TOTAL, bool))


class SengineRows(unittest.TestCase):
    def test_round_trip_levels_and_nibbles(self):
        rng = np.random.default_rng(30)
        q = rng.integers(-8, 8, (3, 64, 32)).astype(np.int8)
        rows = iq.sengine_rows(q)
        self.assertEqual(rows.shape, (3, 32, 32))
        np.testing.assert_array_equal(iq.sengine_codes(rows), q)
        q = np.zeros((1, 64, 32), np.int8)
        q[0, 0, 5] = -7          # lowest local channel: pos 63, byte 31, high nibble
        q[0, 63, 5] = 7          # highest: pos 0, byte 0, low nibble
        q[0, 62, 5] = -8         # pos 1, byte 0, high nibble -> 15
        rows = iq.sengine_rows(q)
        self.assertEqual(rows[0, 5, 31], 0x07 | (0 << 4))
        self.assertEqual(rows[0, 5, 0], 14 | (15 << 4))
        self.assertTrue(np.all(rows[0, 4] == 0x77))

    def test_decode_and_global_channel_order(self):
        q = np.arange(-8, 8, dtype=np.int8).repeat(2)[None, :, None].repeat(32, axis=2)
        counts = iq.sengine_decode_counts(iq.sengine_rows(q))[0, 0]
        levels = np.where(q[0, ::-1, 0] == -8, 7, q[0, ::-1, 0].astype(np.int32) + 7)
        np.testing.assert_array_equal(counts, 90 + 5 * levels)
        self.assertEqual(int(counts.max()), 160)
        # shard s writes local g at row pos 10751 - g; sengineNetworkSend sends row subband
        # j as s-engine subband subband_range[0] + j, i.e. k = 5376 * sr0 + pos = 21503 - g.
        for shard, sr0 in ((0, 2), (1, 0)):
            g_local = np.array([0, 1, 5375, 5376, 10751])
            pos = iq.F_LOCAL - 1 - g_local
            k = 5376 * sr0 + pos
            np.testing.assert_array_equal(k, 21503 - (shard * iq.F_LOCAL + g_local))
        self.assertEqual(iq.sengine_frame_bytes(128), 33030144)
        self.assertEqual(iq.sengine_frame_bytes(256), 66060288)


if __name__ == "__main__":
    unittest.main()
