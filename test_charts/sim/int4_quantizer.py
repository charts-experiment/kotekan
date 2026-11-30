"""Reference of the CHARTS int4 FRB quantizer and of its two outputs (pirate, s-engine).

PIRATE_INT4_OUTPUT_PLAN.md sections 3-5 and 9 (WP10, WP14). This module is the contract that
`cudaChartsInt4Quantizer.cu` implements: the same float32 operations in the same order, so the
GPU codes must equal these bit for bit (no tolerance). It is a test reference, never a
runtime dependency.

Input per raw frame and shard: the fp32 intensity [T][F][B] of the beamformer (T windows of
K = 10 fine spectra, F = 10752 local fine channels, B = 128 or 256 beams, beam fastest) and the
exposure [T][336] (valid fine spectra per window and coarse channel). A sample is valid iff its
exposure is 10 and its intensity is finite.

Per (channel g, beam b) series the quantizer keeps a centre m, a spread s (an estimate of the
noise sigma) and two counters, all updated once per frame after the frame is quantized
(causal: frame n uses the statistics of frames < n).

Codes (int4, two's complement):
    q = clip(rint((x - m) * (2 / s)), -7, 7)        2 levels per sigma, rint = half to even
    q = -8 (masked) if the sample is invalid, the channel is in the static mask, the series
          is not warm (fewer than warmup_frames updates) or its statistics are degenerate
          (not finite, s <= 0, s <= 1e-6 * |m|, or 2 / s not finite: denormal s).

Statistics update from the samples accepted in this frame:
    accepted = valid and (first update or |x - m| <= k * s)
    frame centre/spread with `center`:
        "median":       c = p50, d = (p84 - p16) / 2 of the accepted samples; percentile
                        p of n sorted values v at the 0-based position
                        h = clamp(p * (n + 1/3) - 2/3, 0, n - 1) (Hyndman-Fan type 8, numpy
                        "median_unbiased"), v[lo] + (h - lo) * (v[lo + 1] - v[lo]). Type 7
                        (numpy "linear", the pirate reference over long blocks) narrows the
                        spread by ~3.5 % at n = 48 samples per frame.
        "clipped_mean": c = mean, d = sqrt(sum (x - c)^2 / (n - 1)) of the accepted samples
    if n_accepted >= min_update_samples:
        first update: m = c, s = d
        later:        alpha = 1 / (n_updates + 1) while n_updates + 1 < window_frames,
                      else 1 / window_frames;  m += alpha (c - m), s += alpha (d - s)
    elif n_valid >= min_update_samples (frame rejected by the clip): stale += 1, and after
        window_frames consecutive stale frames the series restarts (warm-up again).
A gap of at least reset_gap_frames missing raw frames restarts every series (host side).

Outputs written from the same codes:
- pirate (section 3): minichunk [B][F][256] int4, Part A float16 [B][F][2] = (0.5 c, 0) for
  good channels and (0.5, 0) for statically masked ones, c = sqrt(N / N_good) over the whole
  band (N = 21504) from the shared static mask; byte k = q[2k] & 0xF | (q[2k+1] & 0xF) << 4.
  Sample w of a frame starting at `seq` is global FRB sample seq / 320 + w, minichunk
  (seq / 320 + w) // 256, position (seq / 320 + w) % 256. Never-written positions are -8.
- s-engine (section 9): per frame uint8 [T][B][F / 2]; level = q + 7, 15 for q = -8; the
  shard's channels in descending frequency, local g at pos = F - 1 - g, byte pos // 2, low
  nibble for even pos.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

F_LOCAL = 10752                      # fine channels per shard
F_TOTAL = 2 * F_LOCAL                # whole band, both shards
COARSE_LOCAL = 336
U = 32
K = 10                               # fine spectra per FRB sample (exposure of a valid sample)
SEQ_PER_SAMPLE = U * K               # 320 raw ticks per FRB sample
MINICHUNK = 256                      # FRB samples per pirate minichunk
MINICHUNK_SEQ = MINICHUNK * SEQ_PER_SAMPLE            # 81920
FIRST_MINICHUNK_SEQ = 2048 * SEQ_PER_SAMPLE           # 655360: pirate chunk alignment
MAX_WINDOWS = 48                     # T at T_raw = 15360, the largest supported frame
MASKED = -8
SENGINE_MASK_LEVEL = 15
SENGINE_LEVEL_OFFSET = 7             # level = q + 7
SENGINE_Q4_SCALE, SENGINE_Q4_OFFSET, SENGINE_FILL_LEVEL = 5, 90, 7   # s-engine charts_constants
CENTERS = ("median", "clipped_mean")
DEGENERATE_REL = np.float32(1e-6)
P16, P50, P84 = np.float32(0.16), np.float32(0.5), np.float32(0.84)
COUNT_MAX = 0xFFFF                   # counters saturate at 16 bits (packed in one uint32)
F32 = np.float32


@dataclass(frozen=True)
class Int4Params:
    center: str = "median"
    window_frames: int = 20          # tau of the exponential update, in raw frames (~1 s)
    clip_sigma: float = 4.0          # k
    warmup_frames: int = 20          # updates before a series emits data codes
    min_update_samples: int = 16     # accepted samples needed to update a series in a frame
    reset_gap_frames: int = 20       # missing raw frames that restart every series

    def __post_init__(self):
        if self.center not in CENTERS:
            raise ValueError(f"center must be one of {CENTERS}")
        if self.window_frames < 1 or self.warmup_frames < 1 or self.reset_gap_frames < 1:
            raise ValueError("window_frames, warmup_frames and reset_gap_frames must be >= 1")
        if not (np.isfinite(self.clip_sigma) and self.clip_sigma > 0):
            raise ValueError("clip_sigma must be finite and > 0")
        if self.min_update_samples < 2:
            raise ValueError("min_update_samples must be >= 2")


# ------------------------------------------------------------------------------ quantizer
class Int4QuantizerReference:
    """Bit-exact model of the GPU quantizer for one shard (all B beams)."""

    def __init__(self, n_beams: int, params: Int4Params = Int4Params(),
                 channel_flags: np.ndarray | None = None, n_freq: int = F_LOCAL):
        if n_freq % 16 or n_beams % 32:
            raise ValueError("n_freq must be a multiple of 16 and n_beams of 32")
        self.p = params
        self.n_beams, self.n_freq = n_beams, n_freq
        flags = np.zeros(n_freq, bool) if channel_flags is None else np.asarray(channel_flags)
        if flags.shape != (n_freq,):
            raise ValueError(f"channel_flags must have shape ({n_freq},)")
        self.flags = flags.astype(bool)
        self.reset()

    def reset(self) -> None:
        shape = (self.n_freq, self.n_beams)
        self.m = np.zeros(shape, F32)
        self.s = np.zeros(shape, F32)
        self.n_upd = np.zeros(shape, np.uint32)
        self.stale = np.zeros(shape, np.uint32)

    def state(self) -> dict:
        return {"m": self.m.copy(), "s": self.s.copy(), "n_upd": self.n_upd.copy(),
                "stale": self.stale.copy()}

    def _valid(self, intensity: np.ndarray, exposure: np.ndarray) -> np.ndarray:
        n_time = intensity.shape[0]
        if intensity.shape != (n_time, self.n_freq, self.n_beams) or intensity.dtype != F32:
            raise ValueError("intensity must be float32 [T][F][B]")
        if n_time < 1 or n_time > MAX_WINDOWS:
            raise ValueError(f"1 <= T <= {MAX_WINDOWS} windows")
        if exposure.shape != (n_time, self.n_freq // U):
            raise ValueError("exposure must be [T][F/32]")
        window_ok = np.repeat(exposure == K, U, axis=1)                 # [T][F]
        return window_ok[:, :, None] & np.isfinite(intensity)           # [T][F][B]

    def codes(self, intensity: np.ndarray, exposure: np.ndarray) -> np.ndarray:
        """Codes of one frame with the current statistics (no update)."""
        ok = self._valid(intensity, exposure)
        m, s = self.m, self.s
        with np.errstate(all="ignore"):
            inv_raw = (F32(2) / s).astype(F32)
            good = (np.isfinite(m) & np.isfinite(s) & (s > 0)
                    & (s > DEGENERATE_REL * np.abs(m)) & np.isfinite(inv_raw))
            emit = good & (self.n_upd >= self.p.warmup_frames) & ~self.flags[:, None]
            inv = np.where(good, inv_raw, F32(0)).astype(F32)
            y = np.rint((intensity - m) * inv)
        q = np.clip(np.where(ok & emit, y, 0), -7, 7).astype(np.int8)
        q[~(ok & emit)] = MASKED
        return q

    def update(self, intensity: np.ndarray, exposure: np.ndarray) -> None:
        """Update the statistics with one frame (after its codes were taken)."""
        p = self.p
        ok = self._valid(intensity, exposure)
        x, m, s = intensity, self.m, self.s
        first = self.n_upd == 0
        with np.errstate(all="ignore"):
            thr = F32(p.clip_sigma) * s
            dev = np.abs(x - m)
        accept = ok & (first | (dev <= thr))
        n_acc = accept.sum(axis=0).astype(np.uint32)
        n_valid = ok.sum(axis=0).astype(np.uint32)
        c, d = frame_statistics(x, accept, n_acc, p.center)

        upd = n_acc >= p.min_update_samples
        boot = first & upd
        cont = ~first & upd
        k_next = (self.n_upd + 1).astype(F32)
        with np.errstate(all="ignore"):
            alpha = np.where(self.n_upd + 1 < p.window_frames, F32(1) / k_next,
                             F32(1) / F32(p.window_frames)).astype(F32)
            m_new = m + alpha * (c - m)
            s_new = s + alpha * (d - s)
        self.m = np.where(boot, c, np.where(cont, m_new, m)).astype(F32)
        self.s = np.where(boot, d, np.where(cont, s_new, s)).astype(F32)
        n_upd = np.where(upd, np.minimum(self.n_upd + 1, COUNT_MAX), self.n_upd)
        stale = np.where(upd, 0, self.stale)
        rejected = ~first & ~upd & (n_valid >= p.min_update_samples)
        stale = np.where(rejected, np.minimum(stale + 1, COUNT_MAX), stale)
        restart = stale >= p.window_frames
        self.m = np.where(restart, F32(0), self.m).astype(F32)
        self.s = np.where(restart, F32(0), self.s).astype(F32)
        self.n_upd = np.where(restart, 0, n_upd).astype(np.uint32)
        self.stale = np.where(restart, 0, stale).astype(np.uint32)

    def process_frame(self, intensity: np.ndarray, exposure: np.ndarray) -> np.ndarray:
        q = self.codes(intensity, exposure)
        self.update(intensity, exposure)
        return q


def frame_statistics(x: np.ndarray, accept: np.ndarray, n_acc: np.ndarray, center: str):
    """Frame centre and spread of the accepted samples of every series (float32, GPU order).
    Series with fewer than 2 accepted samples give values that are never used."""
    n_time = x.shape[0]
    if center == "clipped_mean":
        acc = np.zeros(x.shape[1:], F32)
        for w in range(n_time):                       # sequential sum in window order
            acc = (acc + np.where(accept[w], x[w], F32(0))).astype(F32)
        with np.errstate(all="ignore"):
            mean = (acc / n_acc.astype(F32)).astype(F32)
            ss = np.zeros(x.shape[1:], F32)
            for w in range(n_time):
                dd = np.where(accept[w], x[w] - mean, F32(0)).astype(F32)
                ss = (ss + dd * dd).astype(F32)
            var = (ss / (n_acc.astype(F32) - F32(1))).astype(F32)
            return mean, np.sqrt(var).astype(F32)
    if center == "median":
        v = np.sort(np.where(accept, x, F32(np.inf)).astype(F32), axis=0)
        p16 = _percentile_sorted(v, n_acc, P16)
        p50 = _percentile_sorted(v, n_acc, P50)
        p84 = _percentile_sorted(v, n_acc, P84)
        with np.errstate(all="ignore"):
            return p50, (F32(0.5) * (p84 - p16)).astype(F32)
    raise ValueError(f"center must be one of {CENTERS}")


THIRD, TWO_THIRDS = F32(1.0 / 3.0), F32(2.0 / 3.0)


def _percentile_sorted(v: np.ndarray, n: np.ndarray, p: np.float32) -> np.ndarray:
    """v sorted along axis 0 with the n accepted values first. Hyndman-Fan type 8 position
    h = clamp(p * (n + 1/3) - 2/3, 0, n - 1) and linear interpolation, float32 in the GPU
    order: a + frac * (b - a)."""
    nm1 = np.maximum(n.astype(np.int64) - 1, 0)
    h = (p * (n.astype(F32) + THIRD) - TWO_THIRDS).astype(F32)
    h = np.minimum(np.maximum(h, F32(0)), nm1.astype(F32)).astype(F32)
    lo = np.floor(h).astype(np.int64)
    frac = (h - lo.astype(F32)).astype(F32)
    hi = np.minimum(lo + 1, nm1)
    a = np.take_along_axis(v, lo[None], axis=0)[0]
    b = np.take_along_axis(v, hi[None], axis=0)[0]
    with np.errstate(all="ignore"):
        return (a + frac * (b - a)).astype(F32)


# ------------------------------------------------------------------------------ static mask
def load_static_mask(path: Path) -> np.ndarray:
    """Global static channel mask: .npy bool or uint8 (0/1) of shape (21504,), indexed by the
    global fine channel g = 10752 * shard + 32 f + u, True = flagged."""
    a = np.load(Path(path), allow_pickle=False)
    if a.shape != (F_TOTAL,) or a.dtype not in (np.bool_, np.uint8):
        raise ValueError(f"static mask must be bool/uint8 with shape ({F_TOTAL},)")
    if a.dtype == np.uint8 and np.any(a > 1):
        raise ValueError("static mask values must be 0 or 1")
    return a.astype(bool)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shard_flags(global_mask: np.ndarray | None, shard: int) -> np.ndarray:
    if global_mask is None:
        return np.zeros(F_LOCAL, bool)
    return np.asarray(global_mask[shard * F_LOCAL:(shard + 1) * F_LOCAL], bool)


def scale_correction(global_mask: np.ndarray | None) -> float:
    """c = sqrt(N / N_good) over the whole band (pirate assumes unit variance per channel)."""
    if global_mask is None:
        return 1.0
    good = int(F_TOTAL - np.count_nonzero(global_mask))
    if good == 0:
        raise ValueError("static mask flags every channel")
    return float(np.sqrt(F_TOTAL / good))


# ------------------------------------------------------------------------------ pirate
def pack_int4(codes: np.ndarray) -> np.ndarray:
    """Two's-complement int4 along the last axis, two per byte (sample 2k low nibble)."""
    c = np.asarray(codes).astype(np.int8).view(np.uint8)
    return ((c[..., 0::2] & 0x0F) | ((c[..., 1::2] & 0x0F) << 4)).astype(np.uint8)


def pirate_part_a(n_beams: int, flags_local: np.ndarray, c: float) -> np.ndarray:
    """float16 [B][F][2] = (scale, offset): (fp16(fp32(0.5 c)), 0) for good channels,
    (0.5, 0) for statically flagged ones (their codes are all -8)."""
    n_freq = flags_local.shape[0]
    a = np.zeros((n_beams, n_freq, 2), np.float16)
    a[..., 0] = np.where(flags_local[None, :], np.float16(0.5),
                         np.float16(np.float32(0.5 * c)))
    return a


def pirate_frame_bytes(n_beams: int, n_freq: int = F_LOCAL) -> int:
    return 132 * n_beams * n_freq


def pirate_frame(part_a: np.ndarray, codes: np.ndarray) -> bytes:
    """Host frame of pirateNetworkSend: Part A then Part B, codes int8 [B][F][256]."""
    if codes.shape[2] != MINICHUNK or part_a.shape[:2] != codes.shape[:2]:
        raise ValueError("codes must be [B][F][256] matching Part A")
    return part_a.astype("<f2").tobytes() + pack_int4(codes).tobytes()


class PirateMinichunks:
    """Places frame codes in minichunks by FRB sample index, as the GPU ring does: a
    minichunk is created (all -8) when a frame first touches it; frames must not go back."""

    def __init__(self, n_beams: int, n_freq: int = F_LOCAL):
        self.n_beams, self.n_freq = n_beams, n_freq
        self.chunks: dict[int, np.ndarray] = {}       # minichunk index -> int8 [B][F][256]
        self.next_sample: int | None = None

    def add_frame(self, seq: int, q: np.ndarray) -> list[int]:
        """q int8 [T][F][B]. Returns the minichunk indices the frame touched."""
        if seq % SEQ_PER_SAMPLE:
            raise ValueError("seq must be a multiple of 320")
        s0 = seq // SEQ_PER_SAMPLE
        if self.next_sample is not None and s0 < self.next_sample:
            raise ValueError("frames must not go back")
        n_time = q.shape[0]
        touched = []
        for w in range(n_time):
            m, pos = divmod(s0 + w, MINICHUNK)
            if m not in self.chunks:
                self.chunks[m] = np.full((self.n_beams, self.n_freq, MINICHUNK), MASKED,
                                         np.int8)
            if not touched or touched[-1] != m:
                touched.append(m)
            self.chunks[m][:, :, pos] = q[w].T
        self.next_sample = s0 + n_time
        return touched


# ------------------------------------------------------------------------------ s-engine
def sengine_rows(q: np.ndarray) -> np.ndarray:
    """uint8 [T][B][F/2] rows of sengineNetworkSend from codes int8 [T][F][B]."""
    n_time, n_freq, n_beams = q.shape
    level = np.where(q == MASKED, SENGINE_MASK_LEVEL, q.astype(np.int16) + SENGINE_LEVEL_OFFSET)
    if np.any((level < 0) | (level > 15)):
        raise ValueError("codes outside -8..7")
    by_pos = level[:, ::-1, :].transpose(0, 2, 1).astype(np.uint8)   # [T][B][pos], pos = F-1-g
    return (by_pos[..., 0::2] | (by_pos[..., 1::2] << 4)).astype(np.uint8)


def sengine_levels(rows: np.ndarray) -> np.ndarray:
    """Levels [T][B][pos] (pos = F - 1 - g) from rows [T][B][F/2]."""
    lv = np.empty(rows.shape[:-1] + (2 * rows.shape[-1],), np.uint8)
    lv[..., 0::2] = rows & 0x0F
    lv[..., 1::2] = rows >> 4
    return lv


def sengine_codes(rows: np.ndarray) -> np.ndarray:
    """Inverse of sengine_rows: codes int8 [T][F][B]."""
    lv = sengine_levels(rows).astype(np.int16)
    q = np.where(lv == SENGINE_MASK_LEVEL, MASKED, lv - SENGINE_LEVEL_OFFSET).astype(np.int8)
    return q[:, :, ::-1].transpose(0, 2, 1)


def sengine_decode_counts(rows: np.ndarray) -> np.ndarray:
    """s-engine's 8-bit decoding (q4_decode_level, s-engine 33ea5e2): level u -> 90 + 5u,
    level 15 -> the fill level 7 (125). Returns uint8 [T][B][pos]."""
    lv = sengine_levels(rows).astype(np.int32)
    lv = np.where(lv == SENGINE_MASK_LEVEL, SENGINE_FILL_LEVEL, lv)
    return np.minimum(SENGINE_Q4_OFFSET + SENGINE_Q4_SCALE * lv, 255).astype(np.uint8)


def sengine_frame_bytes(n_beams: int, n_time: int = MAX_WINDOWS, n_freq: int = F_LOCAL) -> int:
    return n_time * n_beams * n_freq // 2


# ------------------------------------------------------------------------------ WP11 emission
ALIGN_MINICHUNKS = FIRST_MINICHUNK_SEQ // MINICHUNK_SEQ      # 8: first emitted m % 8 == 0


class PirateEmissionSchedule:
    """Which pirate minichunks cudaChartsMinichunkOutput copies, frame by frame
    (WP11_MINICHUNK_COPY_PLAN.md section 3.1; written from the rule, not from the C++).

    In frame n every opened, not yet handled minichunk m < M_first(n) is handled: emitted if it
    was eligible when it opened, discarded otherwise. A minichunk is eligible when it opens if
    256 m >= warm_sample (first FRB sample of the (W+1)-th frame of the statistics epoch) and,
    before the first emission of the run, m % 8 == 0. A gap of >= G frames starts a new epoch
    (the beamformer's reset rule)."""

    def __init__(self, raw_n_time: int, warmup_frames: int, reset_gap_frames: int):
        if raw_n_time <= 0 or raw_n_time % SEQ_PER_SAMPLE or raw_n_time // SEQ_PER_SAMPLE > MAX_WINDOWS:
            raise ValueError("T_raw must be a positive multiple of 320 and <= 15360")
        if warmup_frames < 1 or reset_gap_frames < 1:
            raise ValueError("warmup_frames and reset_gap_frames must be >= 1")
        self.t_raw, self.n_time = raw_n_time, raw_n_time // SEQ_PER_SAMPLE
        self.w, self.g = warmup_frames, reset_gap_frames
        self.expected = self.prev_seq = self.open = self.warm_sample = None
        self.epoch_frames = 0
        self.started = False
        self.unhandled: dict[int, dict] = {}         # m -> {"eligible", "covered"}

    def next_frame(self, seq: int) -> dict:
        if seq < 0 or seq % SEQ_PER_SAMPLE:
            raise ValueError(f"FPGA_SEQ_NUM {seq} must be >= 0 and a multiple of 320")
        if self.expected is not None and seq < self.expected:
            raise ValueError(f"FPGA_SEQ_NUM {seq} goes back or overlaps the previous frame")
        s = seq // SEQ_PER_SAMPLE
        last = s + self.n_time - 1
        mf, ml = s // MINICHUNK, last // MINICHUNK
        open_before = self.open
        handled = []
        for m in sorted(k for k in self.unhandled if k < mf):
            u = self.unhandled.pop(m)
            handled.append((m, u["eligible"], MINICHUNK - u["covered"]))
        reset = self.expected is not None and (seq - self.expected) // self.t_raw >= self.g
        if reset:
            self.epoch_frames, self.warm_sample = 0, None
        if self.warm_sample is None and self.epoch_frames >= self.w:
            self.warm_sample = s
        opened = []
        for m in range(mf, ml + 1):
            n = min(last, MINICHUNK * m + MINICHUNK - 1) - max(s, MINICHUNK * m) + 1
            if m not in self.unhandled:
                eligible = (self.warm_sample is not None and MINICHUNK * m >= self.warm_sample
                            and (self.started or m % ALIGN_MINICHUNKS == 0))
                self.started = self.started or eligible
                self.unhandled[m] = {"eligible": eligible, "covered": 0}
                opened.append(m)
            self.unhandled[m]["covered"] += n
        self.open, self.prev_seq = ml, seq
        self.expected = seq + self.t_raw
        self.epoch_frames += 1
        return dict(handled=handled, opened=opened, reset=reset, mf=mf, ml=ml,
                    open_before=open_before)


def plan_emissions(seqs, raw_n_time: int, warmup_frames: int, reset_gap_frames: int,
                   decisions: list | None = None):
    """[(frame index, m, fpga_seq_num, unwritten)] of the emitted minichunks, in host-frame
    order. `decisions`, if given, receives every frame's next_frame result."""
    sched = PirateEmissionSchedule(raw_n_time, warmup_frames, reset_gap_frames)
    out = []
    for i, seq in enumerate(seqs):
        d = sched.next_frame(int(seq))
        if decisions is not None:
            decisions.append(d)
        out += [(i, m, m * MINICHUNK_SEQ, unwritten) for m, emit, unwritten in d["handled"] if emit]
    return out


def read_pirate_frame(path: Path, n_beams: int, n_freq: int = F_LOCAL):
    """One rawFileWrite record of the pirate host buffer: (chartsMetadata, Part A float16
    [nb][F][2], codes int8 [nb][F][256]); sample 2k is the low nibble of byte k."""
    from .packet_loss import read_product
    meta, raw = read_product(Path(path), "uint8", (pirate_frame_bytes(n_beams, n_freq),))
    a_bytes = 4 * n_beams * n_freq
    part_a = raw[:a_bytes].view("<f2").reshape(n_beams, n_freq, 2)
    b = raw[a_bytes:].reshape(n_beams, n_freq, MINICHUNK // 2)
    lo = (b & 0x0F).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    codes = np.empty((n_beams, n_freq, MINICHUNK), np.int8)
    codes[..., 0::2] = np.where(lo > 7, lo - 16, lo)
    codes[..., 1::2] = np.where(hi > 7, hi - 16, hi)
    return meta, part_a, codes
