"""CPU: analytical tone verification of ascending RF fine-channel order.

Run with ~/miniconda3/envs/kotekan_test/bin/python -m test_charts.tests.test_fine_channel_order

Raw F-engine bytes follow SIGN_CONVENTION.md (real = high nibble, imag = low nibble, signed
4-bit two's complement). For a tone x[t] = A * exp(+2 pi i * delta * t) with
delta = (u0 - 15.5) / 32 in coarse-channel units, the upchannelizer decodes
s = low + i*high = i * conj(x) and maps forward-FFT bin u to output fine channel 31 - u,
placing the tone at u0 in ascending RF frequency order f_c + (u - 15.5)/32 * 300 kHz.
"""

from __future__ import annotations

import unittest

import numpy as np

from test_charts.sim.constants import (
    DEFAULT_ANTENNAS,
    LOCAL_FREQUENCY_CHANNELS,
    UPCHANNELIZED_FACTOR,
)
from test_charts.sim.fengine import (
    FEngineConfig,
    ToneSource,
    quantize_int4x2,
    simulate_fengine_frame,
)
from test_charts.tests import test_reference_upchan_gpu as r1
from test_charts.tests import test_stage_c_numerics_gpu as sc

U = UPCHANNELIZED_FACTOR
F = LOCAL_FREQUENCY_CHANNELS
E = DEFAULT_ANTENNAS
TEST_BINS = (3, 28)
MIN_MIRROR_REJECTION_DB = 20.0


def pack_raw_fengine(z: np.ndarray) -> np.ndarray:
    """Pack complex voltage x in raw F-engine convention (SIGN_CONVENTION.md):
    real = high nibble, imag = low nibble, signed two's complement clamped to [-7, 7]."""
    re = np.clip(np.rint(z.real), -7, 7).astype(np.int64)
    im = np.clip(np.rint(z.imag), -7, 7).astype(np.int64)
    return (((re & 0xF) << 4) | (im & 0xF)).astype(np.uint8)


def raw_tone_bytes(u0: int, n_time: int, amp: float = 5.0) -> np.ndarray:
    """Raw F-engine byte stream [n_time] for x[t] = A * exp(+2 pi i (u0 - 15.5) t / 32)."""
    t = np.arange(n_time, dtype=np.float64)
    delta = (u0 - (U - 1) / 2.0) / U
    x = amp * np.exp(2j * np.pi * delta * t)
    return pack_raw_fengine(x)


def emulate_production_kernel_1d(raw_1d: np.ndarray, gain: np.ndarray | None = None) -> np.ndarray:
    """Direct numpy mirror of fused_upchannelizer_kernel on a single (coarse, element) series:
    unpack low + i*high, 4-tap signed PFB, half-bin twiddle exp(+2 pi i * 15.5 * p / 32),
    forward 32-point FFT, gain G[31 - u] and output placement at u_out = 31 - u."""
    n_time = raw_1d.shape[0]
    m_count = n_time // U
    s_in = np.concatenate([np.zeros(96, dtype=np.complex128), sc.decode(raw_1d)])
    h = sc.prototype()
    j = np.arange(4)
    p = np.arange(U)
    signed_w = ((-1.0) ** j)[:, None] * h.reshape(4, U)
    twiddle = np.exp(2j * np.pi * ((U - 1) / 2.0) * p / U)
    g = np.ones(U, dtype=np.float64) if gain is None else np.asarray(gain, dtype=np.float64)
    out = np.empty((m_count, U), dtype=np.complex128)
    for m in range(m_count):
        block = s_in[m * U:m * U + 4 * U].reshape(4, U)
        z = np.sum(signed_w * block, axis=0) * twiddle
        fft_bins = np.fft.fft(z)
        out[m] = fft_bins[::-1] * g
    return out


class FineChannelOrderCpu(unittest.TestCase):
    T_RAW = 640  # 20 fine spectra; m >= 3 is steady state (full 128-tap support)

    def test_raw_tone_peaks_at_u0_in_numpy_models(self):
        raw = np.zeros((self.T_RAW, F, E), dtype=np.uint8)
        chan_for_u0 = {3: 10, 28: 20}
        for u0, f_idx in chan_for_u0.items():
            raw[:, f_idx, :] = raw_tone_bytes(u0, self.T_RAW)[:, None]

        fine_sc, _ = sc.fine_fp16(raw, None)
        fine_sc = fine_sc.reshape(self.T_RAW // U, F, U, E)
        fine_r1 = r1.numpy_fine([raw], {0}, 0, np.ones(U)).reshape(self.T_RAW // U, F, U, E)

        for label, fine in (("stage_c_fine_fp16", fine_sc), ("r1_numpy_fine", fine_r1)):
            for u0, f_idx in chan_for_u0.items():
                with self.subTest(model=label, u0=u0):
                    # Steady spectra m >= 3, element 0
                    power = np.mean(np.abs(fine[3:, f_idx, :, 0].astype(np.complex128)) ** 2, axis=0)
                    mirror = (U - 1) - u0
                    self.assertEqual(int(np.argmax(power)), u0)
                    ratio_db = 10.0 * np.log10(power[u0] / max(power[mirror], 1e-30))
                    self.assertGreaterEqual(ratio_db, MIN_MIRROR_REJECTION_DB,
                                            f"{label} u0={u0}: ratio={ratio_db:.2f} dB")

    def test_production_fft_reversal_and_asymmetric_gain_indexing(self):
        g_asym = np.array([1.0 + u / (U - 1) for u in range(U)], dtype=np.float64)
        for u0 in TEST_BINS:
            with self.subTest(u0=u0):
                raw_1d = raw_tone_bytes(u0, self.T_RAW)
                y_unity = emulate_production_kernel_1d(raw_1d)
                y_gain = emulate_production_kernel_1d(raw_1d, gain=g_asym)

                # Must match the direct reference analysis equation to machine precision.
                km = sc.analysis_matrix()
                ext = np.concatenate([np.zeros(96, dtype=np.complex128), sc.decode(raw_1d)])
                win = np.lib.stride_tricks.sliding_window_view(ext, 128)[::U][:self.T_RAW // U]
                y_direct = (win @ km) * g_asym[None, :]
                np.testing.assert_allclose(y_gain, y_direct, rtol=1e-12, atol=1e-12)

                p_unity = np.mean(np.abs(y_unity[3:]) ** 2, axis=0)
                p_gain = np.mean(np.abs(y_gain[3:]) ** 2, axis=0)
                mirror = (U - 1) - u0

                self.assertEqual(int(np.argmax(p_unity)), u0)
                self.assertEqual(int(np.argmax(p_gain)), u0)
                self.assertGreaterEqual(
                    10.0 * np.log10(p_unity[u0] / max(p_unity[mirror], 1e-30)),
                    MIN_MIRROR_REJECTION_DB,
                )
                # Gain applied at output channel u0 scales power by G[u0]^2, not G[31 - u0]^2.
                self.assertAlmostEqual(p_gain[u0] / p_unity[u0], g_asym[u0] ** 2, places=10)
                self.assertGreater(abs(p_gain[u0] / p_unity[u0] - g_asym[mirror] ** 2), 0.5)

    def test_fengine_simulator_raw_convention_and_tone_order(self):
        """sim.fengine.quantize_int4x2 packs in raw F-engine convention (real = high nibble),
        and an RF tone through simulate_fengine_frame peaks at u0 in the upchannelizer."""
        z = np.array([5.0 - 2.0j, -7.0 + 3.0j])
        packed_fe, _ = quantize_int4x2(z, scale=1.0)
        np.testing.assert_array_equal(packed_fe, pack_raw_fengine(z))

        cfg = FEngineConfig(freq_ids=np.array([1010], dtype=np.int64))
        fc = float(cfg.freqs_hz[0])
        dnu = cfg.channel_width_hz
        n_spectra = 320  # 10 fine spectra (m = 3..9 steady)
        for u0 in TEST_BINS:
            with self.subTest(u0=u0):
                tone_hz = fc + (u0 - (U - 1) / 2.0) / U * dnu
                packed = simulate_fengine_frame(
                    tone_sources=[ToneSource(freq_hz=tone_hz, amp=0.7, l=0.0, m=0.0)],
                    noise_sigma_adc=0.0,
                    pos_x_m=np.array([0.0]),
                    pos_y_m=np.array([0.0]),
                    t0_s=0.0,
                    n_spectra=n_spectra,
                    config=cfg,
                )
                y = emulate_production_kernel_1d(packed[:, 0, 0])
                power = np.mean(np.abs(y[3:]) ** 2, axis=0)
                mirror = (U - 1) - u0
                self.assertEqual(int(np.argmax(power)), u0)
                ratio_db = 10.0 * np.log10(power[u0] / max(power[mirror], 1e-30))
                self.assertGreaterEqual(ratio_db, MIN_MIRROR_REJECTION_DB,
                                        f"fengine u0={u0}: ratio={ratio_db:.2f} dB")


if __name__ == "__main__":
    unittest.main()
