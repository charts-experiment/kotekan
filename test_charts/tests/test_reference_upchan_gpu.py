"""The production upchannelizer against the GPU reference upchannelizer command.

Run with ~/miniconda3/envs/kotekan_test/bin/python -m test_charts.tests.test_reference_upchan_gpu
[--results-dir PATH] [--kotekan-bin PATH] [--baseline-bin PATH] [--work-dir PATH].

Equation (both the reference command and the numpy expectation evaluate it directly):

    Y[m, f*32 + u, e] = G[u] sum_{s=0}^{127} h_s x[32m - 96 + s, f, e] exp(+2 pi i (u - 15.5) s / 32)
    h_s = cos^2(pi s') sinc(4 s') / 32,  s' = (2s - 127) / 256

x = low nibble + i*high nibble (-8..7); samples before a frame come from the previous frame of
the same shard, zero at startup and after an FPGA_SEQ_NUM jump.

1. Reference vs numpy (T_raw = 1280, both shards, 3 continuous frames + 1 after a jump):
   |X_ref - Y| <= 2^-24 |Y| + 1e-12 G sum_s |h_s| |x_s|_1 per component (float32 storage of
   a float64 sum). Impulses are also checked against a closed-form expression.
2. Negative controls: numpy references with one deliberate error must violate the production
   bound (below) in >= 50 % of their significant components.
3. Production vs reference at T_raw = 15360, both shards, buffer depth 2 (ring wraps), 4 frames
   with a sequence jump: per component |X_prod - X_ref| <= delta + ulp16(|X_ref| + delta)/2
   + 2^-24 |X_ref|, delta = FP32_FINE_ERROR G[u] sum_s |h_s| (|Re x_s| + |Im x_s|), the
   stage C float32 error bound. 0 violations.
4. The test-only fine output (gpu_mem_fine) is neutral: products byte-identical with and
   without it, and without it byte-identical to the baseline binary (c81eaf455).
5. Invalid configurations are rejected with their message.

Large files go to a work directory in /dev/shm and are deleted; JSON summaries go to
--results-dir. Synthetic verification only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time
import unittest

import numpy as np
import yaml

from test_charts.sim.packet_loss import read_product, write_frame
from test_charts.sim.pipeline import create_beamformer_yaml, execute_kotekan

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "build/kotekan/kotekan"
BASELINE = ROOT / "build/kotekan/kotekan.c81eaf455"
RESULTS: Path | None = None
WORK_ROOT = Path("/dev/shm") if Path("/dev/shm").is_dir() else None

E = 64
F = 336
U = 32
FF = F * U
B = 128
EPS32 = 2.0 ** -24
FP32_FINE_ERROR = 16 * EPS32   # stage C bound of the production float32 FIR/FFT error
WINDOW_DENOMINATOR = 256


# --------------------------------------------------------------------------- numpy equation

def decode(raw: np.ndarray, *, swap: bool = False) -> np.ndarray:
    """x = low + i*high (signed nibbles). swap=True gives x' = high + i*low (negative control)."""
    raw = raw.astype(np.int16)
    lo = ((raw & 0xF) ^ 8) - 8
    hi = (((raw >> 4) & 0xF) ^ 8) - 8
    return (hi + 1j * lo) if swap else (lo + 1j * hi)


def window(denominator: int = WINDOW_DENOMINATOR) -> np.ndarray:
    s = np.arange(128)
    q = (2 * s - 127) / denominator
    return np.cos(np.pi * q) ** 2 * np.sinc(4 * q) / 32


def analysis(denominator: int = WINDOW_DENOMINATOR, alternating: bool = True) -> np.ndarray:
    """km[s][u] = h_s exp(+2 pi i (u - 15.5) s / 32). alternating=False drops the (-1)^(s//32)
    that the whole-prototype phase gives a branch implementation (negative control)."""
    s = np.arange(128)[:, None]
    u = np.arange(U)[None, :]
    km = window(denominator)[:, None] * np.exp(2j * np.pi * (u - 15.5) * s / 32)
    if not alternating:
        km = km * (-1.0) ** (s // 32)
    return km


def extended(frames, resets, k, *, swap=False, conj=False, carry=True, shift=0):
    """Frame k with its 96-sample history prepended, as complex128 [96 + T][F][E]."""
    x = decode(frames[k], swap=swap)
    if k == 0 or k in resets or not carry:
        hist = np.zeros((96, F, E), complex)
    else:
        hist = decode(frames[k - 1][-96:], swap=swap)
    ext = np.concatenate([hist, x, np.zeros((shift, F, E), complex)], axis=0)[shift:]
    return np.conj(ext) if conj else ext


def numpy_fine(frames, resets, k, gain, *, denominator=WINDOW_DENOMINATOR, alternating=True,
               swap=False, conj=False, carry=True, shift=0) -> np.ndarray:
    """Y [M][FF][E] complex128 for frame k (float64 sum over the 128 taps)."""
    ext = extended(frames, resets, k, swap=swap, conj=conj, carry=carry, shift=shift)
    m_count = frames[k].shape[0] // 32
    km = analysis(denominator, alternating)
    g = np.asarray(gain, np.float64)
    out = np.empty((m_count, F, U, E), complex)
    for f0 in range(0, F, 16):
        win = np.lib.stride_tricks.sliding_window_view(ext[:, f0:f0 + 16], 128, axis=0)
        win = win[::32][:m_count]                                   # [M][16][E][128]
        out[:, f0:f0 + 16] = (win @ km).transpose(0, 1, 3, 2) * g[None, None, :, None]
    return out.reshape(m_count, FF, E)


def window_magnitude(frames, resets, k, f0, f1) -> np.ndarray:
    """D[m][f][e] = sum_s |h_s| (|Re x_s| + |Im x_s|) for coarse channels f0..f1-1."""
    m_count = frames[k].shape[0] // 32
    x = decode(frames[k][:, f0:f1])
    if k == 0 or k in resets:
        hist = np.zeros((96, f1 - f0, E), complex)
    else:
        hist = decode(frames[k - 1][-96:, f0:f1])
    ext = np.concatenate([hist, x], axis=0)
    mag = np.abs(ext.real) + np.abs(ext.imag)
    win = np.lib.stride_tricks.sliding_window_view(mag, 128, axis=0)[::32][:m_count]
    return win @ np.abs(window())


# --------------------------------------------------------------------------- comparison

def ulp16(a: np.ndarray) -> np.ndarray:
    """fp16 spacing at magnitude a (2^-24 in the subnormal range)."""
    _, e = np.frexp(a)
    return np.where(a < 2.0 ** -14, 2.0 ** -24, np.ldexp(1.0, e - 11))


def production_bound(ref: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Allowed |X_prod - X_ref| per component."""
    a = np.abs(ref)
    return delta + 0.5 * ulp16(a + delta) + EPS32 * a


class Tally:
    """Accumulates the 10.4 statistics over chunks."""

    def __init__(self):
        self.n = 0
        self.violations = 0
        self.exact = 0
        self.adjacent = 0
        self.larger = 0
        self.max_ratio = 0.0
        self.max_fp32_over_delta = 0.0
        self.first_violation = None

    def add(self, prod: np.ndarray, ref: np.ndarray, delta: np.ndarray, where: str = ""):
        """prod: fp16 values as float64; ref: reference float64 (float32-stored values)."""
        bound = production_bound(ref, delta)
        err = np.abs(prod - ref)
        bad = err > bound
        self.n += prod.size
        nbad = int(bad.sum())
        if nbad and self.first_violation is None:
            i = np.unravel_index(int(np.argmax(bad)), bad.shape)
            self.first_violation = {"where": where, "index": [int(v) for v in i],
                                    "prod": float(prod[i]), "ref": float(ref[i]),
                                    "delta": float(delta[i]), "bound": float(bound[i])}
        self.violations += nbad
        rounded = ref.astype(np.float32).astype(np.float16).astype(np.float64)
        step = ulp16(np.abs(rounded))
        diff = np.abs(prod - rounded)
        exact = diff == 0
        adjacent = (~exact) & (diff <= step * 1.0000001)
        self.exact += int(exact.sum())
        self.adjacent += int(adjacent.sum())
        self.larger += int((~exact & ~adjacent).sum())
        self.max_ratio = max(self.max_ratio, float(np.max(err / bound)))
        # fp32 part of the error: what remains after the fp16 rounding allowance.
        pos = delta > 0
        if pos.any():
            excess = np.maximum(err - 0.5 * ulp16(np.abs(ref) + delta), 0.0)
            self.max_fp32_over_delta = max(self.max_fp32_over_delta,
                                           float(np.max(excess[pos] / delta[pos])))

    def summary(self) -> dict:
        return {"components": self.n, "violations": self.violations,
                "exact": self.exact, "adjacent": self.adjacent, "larger": self.larger,
                "exact_fraction": self.exact / max(self.n, 1),
                "max_err_over_bound": self.max_ratio,
                "max_fp32_excess_over_delta": self.max_fp32_over_delta,
                "first_violation": self.first_violation}


def compare_production(frames, resets, k, gain, prod, ref_re, ref_im, f_chunk=21) -> dict:
    """prod [M][FF][E][2] float16; ref_re/ref_im [M][FF][E] float32 or float64."""
    g = np.asarray(gain, np.float64)
    tally = Tally()
    for f0 in range(0, F, f_chunk):
        f1 = min(F, f0 + f_chunk)
        d = window_magnitude(frames, resets, k, f0, f1)                 # [M][fc][E]
        delta = FP32_FINE_ERROR * d[:, :, None, :] * g[None, None, :, None]
        sl = slice(f0 * U, f1 * U)
        m_count = prod.shape[0]
        delta = delta.reshape(m_count, (f1 - f0) * U, E)
        p = prod[:, sl].astype(np.float64)
        tally.add(p[..., 0], np.asarray(ref_re[:, sl], np.float64), delta, f"re f{f0}")
        tally.add(p[..., 1], np.asarray(ref_im[:, sl], np.float64), delta, f"im f{f0}")
    return tally.summary()


# --------------------------------------------------------------------------- fixtures

def gain_profile(shard: int, seed: int) -> list[float]:
    if shard == 1:
        return [1.0] * U
    rng = np.random.default_rng(seed)
    return [float(np.float32(round(float(v), 6))) for v in rng.uniform(0.5, 3.0, U)]


def analytic_gain() -> list[float]:
    """G = 1/H_amp(u), the firmware PFB scalloping correction used by the gain numerics test
    (band centre at unity)."""
    from test_charts.tests.test_upchan_gain_numerics_gpu import G_PROFILE
    return [float(v) for v in G_PROFILE]


IMPULSES = [  # (t offset from frame start or end (<0), coarse f, element e, byte)
    (0, 40, 0, 0x17), (5, 41, 3, 0x88), (500, 42, 17, 0x71), (-1, 43, 63, 0x0F),
    (-37, 44, 9, 0xF0), (-96, 45, 30, 0x29), (-97, 46, 31, 0x80), (95, 47, 1, 0x08),
]


def make_frames(t_raw: int, n_frames: int, shard: int, seed: int) -> list[np.ndarray]:
    """Frames with continuous time base. Coarse channels: 0-31 every byte value;
    32-39 zero; 40-47 isolated impulses (one per channel); 48-63 zero; 64-127 tones at fine
    bins 0, 15, 16, 31 and 19.5; 128-319 seeded noise sigma 2; 320-335 extreme bytes."""
    rng = np.random.default_rng(seed + 1000 * shard)
    frames = []
    elements = np.arange(E)
    bins = [0.0, 15.0, 16.0, 31.0, 19.5]
    for k in range(n_frames):
        t = np.arange(k * t_raw, (k + 1) * t_raw, dtype=np.int64)
        fr = np.zeros((t_raw, F, E), np.uint8)
        fr[:, 0:32] = ((t[:, None, None] * 37 + np.arange(32)[None, :, None] * 11
                        + elements[None, None, :] * 3 + 5 * k) % 256).astype(np.uint8)
        for (t0, f, e, byte) in IMPULSES:
            fr[t0 if t0 >= 0 else t_raw + t0, f, e] = byte
        for i, f in enumerate(range(64, 128)):
            nu = (bins[i % len(bins)] - 15.5) / 32
            amp = 3.0 + 4.0 * ((i // len(bins)) % 2)
            # encode() packs s = low + i*high = i*conj(x_raw) directly; RF offset +nu is -nu in s.
            ph = 2 * np.pi * (-nu * t[:, None] + 0.37 * elements[None, :] + 0.11 * f)
            z = amp * np.exp(1j * ph)
            fr[:, f] = encode(np.clip(np.rint(z.real), -8, 7), np.clip(np.rint(z.imag), -8, 7))
        noise = rng.standard_normal((t_raw, 192, E, 2), dtype=np.float32) * 2
        q = np.clip(np.rint(noise), -8, 7).astype(np.int64)
        fr[:, 128:320] = encode(q[..., 0], q[..., 1])
        ext = np.array([0x88, 0x77, 0x08, 0x80, 0x78, 0x87, 0x00, 0xFF], np.uint8)
        fr[:, 320:336] = ext[rng.integers(0, len(ext), (t_raw, 16, E))]
        frames.append(fr)
    return frames


def encode(re, im) -> np.ndarray:
    re = np.asarray(re, np.int64)
    im = np.asarray(im, np.int64)
    return ((re & 0xF) | ((im & 0xF) << 4)).astype(np.uint8)


# --------------------------------------------------------------------------- Kotekan runs

def stage_keys(cfg: dict) -> list[str]:
    return [k for k, v in cfg.items()
            if isinstance(v, dict) and ("kotekan_stage" in v or "kotekan_buffer" in v)]


def merge_shards(cfgs: list[dict]) -> dict:
    """One Kotekan config with both shards: suffix every stage and buffer with _s{shard}."""
    merged: dict = {}
    for shard, cfg in enumerate(cfgs):
        ren = {k: f"{k}_s{shard}" for k in stage_keys(cfg)}
        for key, value in cfg.items():
            if key not in ren:
                merged.setdefault(key, value)
                continue
            if isinstance(value, dict):
                for field in ("buf", "in_buf"):
                    if isinstance(value.get(field), str) and value[field] in ren:
                        value[field] = ren[value[field]]
                for field in ("in_buffers", "out_buffers"):
                    if isinstance(value.get(field), dict):
                        value[field] = {a: ren.get(b, b) for a, b in value[field].items()}
            merged[ren[key]] = value
    return merged


def run_pipeline(work: Path, frames_by_shard, *, t_raw: int, depth: int, sequences,
                 gains=None, fine_output=False, reference=False, fmt="float32",
                 binary: Path | None = None, qparams=False, edit=None) -> dict:
    """Both shards (or the shards given) in one Kotekan. Returns rc, log and output files."""
    shutil.rmtree(work, ignore_errors=True)
    out = work / "out"
    out.mkdir(parents=True)
    cfgs = []
    for shard, frames in frames_by_shard.items():
        inp = work / f"in{shard}"
        inp.mkdir(parents=True)
        for i, (frame, seq) in enumerate(zip(frames, sequences)):
            write_frame(inp / f"voltage.shard{shard}_{i:07d}.bin", frame, seq, shard)
        path = create_beamformer_yaml(
            work / f"shard{shard}.yaml", inp, f"voltage.shard{shard}", out,
            f"intensity.shard{shard}", len(frames), samples_per_data_set=t_raw,
            output_format=fmt, shard_id=shard, buffer_depth=depth,
            upchan_gain=None if gains is None else gains[shard],
            fine_output=fine_output, reference_upchan=reference)
        cfg = yaml.safe_load(path.read_text())
        if qparams:
            gpu = cfg["gpu_beamformer"]
            command = next(c for c in gpu["commands"]
                           if c["name"] == "cudaChartsBeamformerCommand")
            count = (-(-(t_raw // 32) // 10)) * (FF // 16) * (B // 16)
            cfg["qparams_buf"] = dict(cfg["intensity_buf"], frame_size=count * 8)
            gpu["out_buffers"]["qparams"] = "qparams_buf"
            command.update(gpu_mem_quant_params=f"charts.qparams.shard{shard}",
                           out_buf_quant_params="qparams")
            gpu["commands"].append({"name": "cudaOutputData", "in_buf": "raw",
                                    "gpu_mem": f"charts.qparams.shard{shard}",
                                    "out_buf": "qparams"})
            cfg["write_qparams"] = dict(cfg["write_intensity"], in_buf="qparams_buf",
                                        file_name=f"qparams.shard{shard}")
        if edit:
            edit(cfg, shard)
        cfgs.append(cfg)
    path = work / "run.yaml"
    path.write_text(yaml.safe_dump(merge_shards(cfgs), sort_keys=False))
    t0 = time.perf_counter()
    rc = execute_kotekan(path, binary or BINARY, work / "kotekan.log", timeout_s=1800)
    elapsed = time.perf_counter() - t0
    files = {}
    for name in ("intensity", "qparams", "fine", "fine_ref_re", "fine_ref_im"):
        for shard in frames_by_shard:
            files[name, shard] = sorted(out.glob(f"{name}.shard{shard}_*.bin"))
    return {"rc": rc, "log": (work / "kotekan.log").read_text(errors="replace"),
            "files": files, "elapsed_s": elapsed}


def read_fine(path: Path, t_raw: int):
    meta, x = read_product(path, "float16", (t_raw // 32, FF, E, 2))
    return meta, x


def read_ref(path: Path, t_raw: int):
    return read_product(path, "float32", (t_raw // 32, FF, E))


def record(name: str, payload: dict) -> None:
    if RESULTS:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")


class GpuCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise unittest.SkipTest(f"no kotekan binary at {BINARY}")
        cls.tmp = tempfile.TemporaryDirectory(prefix="r1_ref_upchan_", dir=WORK_ROOT)
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_run(self, run, n_frames, names, shards=(0, 1)):
        self.assertEqual(run["rc"], 0, run["log"][-3000:])
        for name in names:
            for shard in shards:
                self.assertEqual(len(run["files"][name, shard]), n_frames,
                                 f"{name} shard {shard}: {run['log'][-3000:]}")


# =========================================================================== 1 + 2. small size

class SmallSize(GpuCase):
    """Reference vs numpy, production vs both, and the negative controls (T_raw = 1280)."""

    T_RAW = 1280
    N_FRAMES = 4
    JUMP_AT = 3

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        t = cls.T_RAW
        cls.sequences = [i * t + (5 * t if i >= cls.JUMP_AT else 0) for i in range(cls.N_FRAMES)]
        cls.resets = {0, cls.JUMP_AT}
        cls.gains = {s: gain_profile(s, 7) for s in (0, 1)}
        cls.frames = {s: make_frames(t, cls.N_FRAMES, s, 11) for s in (0, 1)}
        cls.small_run = run_pipeline(cls.root / "small", cls.frames, t_raw=t, depth=3,
                               sequences=cls.sequences, gains=cls.gains, fine_output=True,
                               reference=True)

    def outputs(self, shard, k):
        f = self.small_run["files"]
        meta_p, prod = read_fine(f["fine", shard][k], self.T_RAW)
        meta_r, re = read_ref(f["fine_ref_re", shard][k], self.T_RAW)
        meta_i, im = read_ref(f["fine_ref_im", shard][k], self.T_RAW)
        for meta in (meta_p, meta_r, meta_i):
            self.assertEqual(meta.fpga_seq_num, self.sequences[k])
        return prod, re, im

    def test_1_reference_matches_numpy(self):
        self.assert_run(self.small_run, self.N_FRAMES, ("fine", "fine_ref_re", "fine_ref_im"))
        report = {}
        habs = np.abs(window())
        for shard in (0, 1):
            g = np.asarray(self.gains[shard], np.float64)
            for k in range(self.N_FRAMES):
                _, re, im = self.outputs(shard, k)
                y = numpy_fine(self.frames[shard], self.resets, k, g)
                d = np.concatenate([window_magnitude(self.frames[shard], self.resets, k, f0,
                                                     min(F, f0 + 48))
                                    for f0 in range(0, F, 48)], axis=1)
                allow_abs = 1e-12 * d[:, :, None, :] * g[None, None, :, None]
                allow_abs = allow_abs.reshape(y.shape)
                worst = 0.0
                bad = 0
                for got, want in ((re, y.real), (im, y.imag)):
                    err = np.abs(got.astype(np.float64) - want)
                    allow = EPS32 * np.abs(want) + allow_abs
                    bad += int(np.sum(err > allow))
                    worst = max(worst, float(np.max(err / np.maximum(allow, 1e-300))))
                report[f"shard{shard}_frame{k}"] = {"violations": bad,
                                                    "max_err_over_allow": worst}
                self.assertEqual(bad, 0, f"shard {shard} frame {k}: {report}")
        # Closed-form impulses: one nonzero sample x at raw time t0 (frame k) gives
        # Y[m,f*32+u,e] = G[u] h_s x exp(+2 pi i (u-15.5) s/32), s = t0 + 96 - 32m (+T if the
        # impulse is in the previous frame), and zero for every other m.
        h = window()
        checked = 0
        for shard in (0, 1):
            g = self.gains[shard]
            for k in range(self.N_FRAMES):
                _, re, im = self.outputs(shard, k)
                for (t0, f, e, byte) in IMPULSES:
                    x = complex(decode(np.array([byte], np.uint8))[0])
                    want = np.zeros((self.T_RAW // 32, U), complex)
                    sources = [(t0 if t0 >= 0 else self.T_RAW + t0, 0)]
                    if k not in self.resets:
                        sources.append((t0 if t0 >= 0 else self.T_RAW + t0, -self.T_RAW))
                    for (tt, offset) in sources:
                        for m in range(self.T_RAW // 32):
                            s = tt + offset + 96 - 32 * m
                            if 0 <= s < 128:
                                for u in range(U):
                                    ang = 2 * math.pi * (u - 15.5) * s / 32
                                    want[m, u] += g[u] * h[s] * x * complex(math.cos(ang),
                                                                            math.sin(ang))
                    got = (re[:, f * U:(f + 1) * U, e].astype(np.float64)
                           + 1j * im[:, f * U:(f + 1) * U, e].astype(np.float64))
                    err = np.abs(got - want)
                    self.assertTrue(np.all(err <= 4 * EPS32 * np.abs(want) + 1e-12),
                                    f"impulse {t0, f, e} shard {shard} frame {k}: "
                                    f"max err {err.max():.3g}")
                    checked += 1
        report["impulses_checked"] = checked
        record("test1_reference_vs_numpy", report)

    def test_1b_production_small(self):
        """Production vs reference and vs numpy at T_raw = 1280 (same bound as test 3)."""
        self.assert_run(self.small_run, self.N_FRAMES, ("fine", "fine_ref_re", "fine_ref_im"))
        report = {}
        for shard in (0, 1):
            g = self.gains[shard]
            for k in range(self.N_FRAMES):
                prod, re, im = self.outputs(shard, k)
                s_ref = compare_production(self.frames[shard], self.resets, k, g, prod, re, im)
                y = numpy_fine(self.frames[shard], self.resets, k, g)
                s_np = compare_production(self.frames[shard], self.resets, k, g, prod,
                                          y.real, y.imag)
                report[f"shard{shard}_frame{k}"] = {"vs_reference": s_ref, "vs_numpy": s_np}
                self.assertEqual(s_ref["violations"], 0, json.dumps(s_ref))
                self.assertEqual(s_np["violations"], 0, json.dumps(s_np))
        record("test1b_production_small", report)

    def test_2_negative_controls(self):
        """Each deliberate error must violate the production bound in >= 50 % of the
        significant components (|Y| > 1 % of the frame rms) of its affected region."""
        self.assert_run(self.small_run, self.N_FRAMES, ("fine",))
        controls = {
            "window_258": dict(denominator=258),
            "shift_1": dict(shift=1),
            "no_alternating_sign": dict(alternating=False),
            "swapped_nibbles": dict(swap=True),
            "conjugate": dict(conj=True),
            "gain_mirrored": "mirror",
            "gain_ignored": "unity",
            "history_not_carried": dict(carry=False),
        }
        report = {}
        failed = []
        for name, spec in controls.items():
            rates = []
            for shard in (0, 1):
                g = np.asarray(self.gains[shard], np.float64)
                if spec in ("mirror", "unity") and shard == 1:
                    continue  # unity gain on shard 1: G controls are not observable
                frames = (range(self.N_FRAMES) if name != "history_not_carried"
                          else [k for k in range(self.N_FRAMES) if k not in self.resets])
                for k in frames:
                    prod, _, _ = self.outputs(shard, k)
                    if spec == "mirror":
                        y = numpy_fine(self.frames[shard], self.resets, k, g[::-1])
                    elif spec == "unity":
                        y = numpy_fine(self.frames[shard], self.resets, k, np.ones(U))
                    else:
                        y = numpy_fine(self.frames[shard], self.resets, k, g, **spec)
                    region = slice(0, 3) if name == "history_not_carried" else slice(None)
                    d = np.concatenate(
                        [window_magnitude(self.frames[shard], self.resets, k, f0,
                                          min(F, f0 + 48)) for f0 in range(0, F, 48)], axis=1)
                    delta = (FP32_FINE_ERROR * d[:, :, None, :] * g[None, None, :, None]
                             ).reshape(y.shape)
                    p = prod.astype(np.float64)
                    viol = 0
                    count = 0
                    for comp, want in ((p[..., 0], y.real), (p[..., 1], y.imag)):
                        want, comp_r, dl = want[region], comp[region], delta[region]
                        sig = np.abs(want) > 0.01 * np.sqrt(np.mean(want ** 2))
                        viol += int(np.sum((np.abs(comp_r - want) > production_bound(want, dl))
                                           & sig))
                        count += int(sig.sum())
                    rates.append(viol / max(count, 1))
            rate = float(min(rates))
            report[name] = {"min_violation_fraction": rate, "per_frame": rates}
            if rate < 0.5:
                failed.append(name)
        record("test2_negative_controls", report)
        self.assertFalse(failed, f"controls below 50 %: {failed}: {report}")


# =========================================================================== 3. production size

class ProductionSize(GpuCase):
    T_RAW = 15360
    N_FRAMES = 4
    JUMP_AT = 3

    def test_3_production_vs_reference(self):
        t = self.T_RAW
        seqs = [i * t + (7 * t if i >= self.JUMP_AT else 0) for i in range(self.N_FRAMES)]
        resets = {0, self.JUMP_AT}
        gains = {0: analytic_gain(), 1: [1.0] * U}
        frames = {s: make_frames(t, self.N_FRAMES, s, 23) for s in (0, 1)}
        run = run_pipeline(self.root / "full", frames, t_raw=t, depth=2, sequences=seqs,
                           gains=gains, fine_output=True, reference=True)
        self.assert_run(run, self.N_FRAMES, ("fine", "fine_ref_re", "fine_ref_im"))
        report = {"elapsed_s": run["elapsed_s"], "sequences": seqs, "gain_shard0": gains[0]}
        total = Tally()
        failures = []
        for shard in (0, 1):
            for k in range(self.N_FRAMES):
                f = run["files"]
                meta_p, prod = read_fine(f["fine", shard][k], t)
                meta_r, re = read_ref(f["fine_ref_re", shard][k], t)
                meta_i, im = read_ref(f["fine_ref_im", shard][k], t)
                self.assertEqual({meta_p.fpga_seq_num, meta_r.fpga_seq_num,
                                  meta_i.fpga_seq_num}, {seqs[k]})
                s = compare_production(frames[shard], resets, k, gains[shard], prod, re, im)
                report[f"shard{shard}_frame{k}"] = s
                if s["violations"]:
                    failures.append((shard, k, s["first_violation"]))
                del prod, re, im
        record("test3_production_vs_reference", report)
        self.assertFalse(failures, f"bound violations: {failures}")


# =========================================================================== 3b. asymmetric ramp

class AsymmetricRampGain(GpuCase):
    """Production vs the GPU reference with G = 1 and asymmetric ramp G[u] = 1 + u/31.
    A mirrored gain index must fail the production bound."""

    T_RAW = 1280
    N_FRAMES = 2

    def test_3b_asymmetric_ramp_gain_vs_reference(self):
        t = self.T_RAW
        seqs = [i * t for i in range(self.N_FRAMES)]
        resets = {0}
        ramp = [float(np.float32(1.0 + u / (U - 1))) for u in range(U)]
        gains = {0: ramp, 1: [1.0] * U}
        frames = {s: make_frames(t, self.N_FRAMES, s, 41) for s in (0, 1)}
        run = run_pipeline(self.root / "asym_ramp", frames, t_raw=t, depth=2, sequences=seqs,
                           gains=gains, fine_output=True, reference=True)
        self.assert_run(run, self.N_FRAMES, ("fine", "fine_ref_re", "fine_ref_im"))
        report = {"gain_shard0": ramp, "gain_shard1": gains[1]}
        for shard in (0, 1):
            for k in range(self.N_FRAMES):
                f = run["files"]
                _, prod = read_fine(f["fine", shard][k], t)
                _, re = read_ref(f["fine_ref_re", shard][k], t)
                _, im = read_ref(f["fine_ref_im", shard][k], t)
                s_ref = compare_production(frames[shard], resets, k, gains[shard], prod, re, im)
                report[f"shard{shard}_frame{k}"] = s_ref
                self.assertEqual(s_ref["violations"], 0, json.dumps(s_ref))
                if shard == 0:
                    # Negative control: mirrored ramp G[31 - u] must fail on significant components.
                    y_bad = numpy_fine(frames[0], resets, k, np.asarray(ramp[::-1], np.float64))
                    bad = compare_production(frames[0], resets, k, ramp, prod,
                                             y_bad.real, y_bad.imag)
                    report[f"shard0_frame{k}_mirrored_gain_control"] = bad
                    self.assertGreater(bad["violations"], 1000, json.dumps(bad))
        record("test3b_asymmetric_ramp_gain", report)


# =========================================================================== 4. fine output neutral

class FineOutputNeutral(GpuCase):
    T_RAW = 15360
    N_FRAMES = 3

    def test_4_fine_output_is_neutral(self):
        if not BASELINE.is_file():
            self.skipTest(f"no baseline binary at {BASELINE}")
        t = self.T_RAW
        seqs = [0, t, 9 * t]
        frames = {s: make_frames(t, self.N_FRAMES, s, 31) for s in (0, 1)}
        report = {}
        for fmt in ("float32", "int8"):
            runs = {}
            for label, binary, fine in (("baseline", BASELINE, False), ("new", BINARY, False),
                                        ("new_fine", BINARY, True)):
                run = run_pipeline(self.root / f"d2_{fmt}_{label}", frames, t_raw=t, depth=3,
                                   sequences=seqs, fmt=fmt, binary=binary, fine_output=fine,
                                   qparams=fmt == "int8")
                names = ("intensity", "qparams") if fmt == "int8" else ("intensity",)
                self.assert_run(run, self.N_FRAMES, names + (("fine",) if fine else ()))
                runs[label] = {(n, s): [p.read_bytes() for p in run["files"][n, s]]
                               for n in names for s in (0, 1)}
            for (name, shard), data in runs["baseline"].items():
                for label in ("new", "new_fine"):
                    same = data == runs[label][name, shard]
                    report[f"{fmt}_{name}_shard{shard}_{label}_identical"] = same
                    self.assertTrue(same, f"{fmt} {name} shard {shard}: {label} differs")
        record("test4_fine_output_neutral", report)


# =========================================================================== 5. rejections

class Rejections(GpuCase):
    T_RAW = 1280

    def run_bad(self, label, edit, reference=False, fine=False):
        frames = {0: make_frames(self.T_RAW, 1, 0, 3)}
        return run_pipeline(self.root / f"bad_{label}", frames, t_raw=self.T_RAW, depth=2,
                            sequences=[0], fine_output=fine, reference=reference, edit=edit)

    def test_5_rejected_configurations(self):
        def bf(**keys):
            def edit(cfg, shard):
                c = next(c for c in cfg["gpu_beamformer"]["commands"]
                         if c["name"] == "cudaChartsBeamformerCommand")
                for k, v in keys.items():
                    if v is None:
                        c.pop(k, None)
                    else:
                        c[k] = v
            return edit

        def ref(**keys):
            def edit(cfg, shard):
                c = next(c for c in cfg["gpu_beamformer"]["commands"]
                         if c["name"] == "cudaChartsReferenceUpchannelizer")
                c.update(keys)
            return edit

        def small_fine_buffer(cfg, shard):
            cfg["fine_buf"]["frame_size"] -= 4

        def small_ref_buffer(cfg, shard):
            cfg["fine_ref_im_buf"]["frame_size"] += 4

        cases = {
            "fine_without_buffer": (dict(fine=True, edit=bf(out_buf_fine=None)),
                                    "gpu_mem_fine and out_buf_fine must be set together"),
            "buffer_without_fine": (dict(fine=True, edit=bf(gpu_mem_fine=None)),
                                    "gpu_mem_fine and out_buf_fine must be set together"),
            "fine_buffer_size": (dict(fine=True, edit=small_fine_buffer),
                                 "out_buf_fine frame_size mismatch"),
            "fine_name_collision": (dict(fine=True, edit=bf(gpu_mem_fine="charts.voltage.shard0")),
                                    "gpu_mem_fine must be distinct"),
            "ref_buffer_size": (dict(reference=True, edit=small_ref_buffer),
                                "out_buf_imag frame_size must be"),
            "ref_t_raw_not_32": (dict(reference=True, edit=ref(samples_per_data_set=330)),
                                 "samples_per_data_set must be a multiple of 32"),
            "ref_t_raw_small": (dict(reference=True, edit=ref(samples_per_data_set=64)),
                                "samples_per_data_set must be a multiple of 32 and >= 96"),
            "ref_elements": (dict(reference=True, edit=ref(num_elements=32)),
                             "num_elements must be 64"),
            "ref_gain_length": (dict(reference=True, edit=ref(upchan_gain=[1.0] * 31)),
                                "upchan_gain must have 32 values"),
            "ref_gain_nonpositive": (dict(reference=True,
                                          edit=ref(upchan_gain=[1.0] * 31 + [0.0])),
                                     "upchan_gain values must be finite and > 0"),
        }
        report = {}
        for label, (kwargs, message) in cases.items():
            run = self.run_bad(label, **kwargs)
            ok = run["rc"] != 0 and message in run["log"]
            report[label] = {"rc": run["rc"], "message_found": message in run["log"]}
            self.assertTrue(ok, f"{label}: rc={run['rc']}, expected '{message}':\n"
                                f"{run['log'][-2000:]}")
        record("test5_rejections", report)


def main():
    global RESULTS, BINARY, BASELINE, WORK_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--kotekan-bin", type=Path)
    parser.add_argument("--baseline-bin", type=Path)
    parser.add_argument("--work-dir", type=Path)
    args, rest = parser.parse_known_args()
    RESULTS = args.results_dir
    BINARY = args.kotekan_bin or BINARY
    BASELINE = args.baseline_bin or BASELINE
    WORK_ROOT = args.work_dir or WORK_ROOT
    if RESULTS:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "environment.json").write_text(json.dumps({
            "host": socket.gethostname(), "binary": str(BINARY), "baseline": str(BASELINE),
            "argv": sys.argv}, indent=2) + "\n")
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)


if __name__ == "__main__":
    main()
