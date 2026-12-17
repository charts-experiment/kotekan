"""GPU producer for the `rfiall` variant: the site RFI in every beam, on the common clock, generated and quantized
in real time. Same output as producer.py (rawFileRead records <outdir>/s<shard>/mc_<n>.bin, at most --ahead files
ahead of rawFileRead, read files deleted), same mask (m1) and Part A as the rfi variant.

Per 48-sample quantizer frame of one shard, for all 256 beams at once:
  noise   .fil-like counts: rint(32 + 4 N(0,1)), independent per beam
  RFI     SiteRfi (seed 1, the same bootstrap of the 2026-09-02 capture as prepare.py) on the global sample
          clock, the same r_p(f) and e(t,f) in every beam times a per-beam gain g_b; radiometer noise
          independent per beam. g_b = 1 for all beams by default; --gain-sigma-db draws a fixed log-normal
          gain per beam (noise-only runs: the prepared FRB blocks were made with g = 1)
  dither  uniform(-0.5, 0.5), as prepare.py
  int4    gpu_quant.GpuQuantizer (bit-exact port of Kotekan's reference quantizer, clipped_mean), warmed
          with WARM_FRAMES frames before the first minichunk
FRBs (unless --noise-only) replace their beam's block with the prepared prep_rfi/frb blocks (same RFI clock).

    ~/venv-frb/bin/python producer_gpu.py --shard 0|1 [--outdir /dev/shm/frbinj] [--noise-only] [--gain-sigma-db 0]
    ~/venv-frb/bin/python producer_gpu.py --shard 0 --bench 20      # time 20 minichunks, write nothing
"""

import argparse
import os
import time
from pathlib import Path

import cupy as cp
import numpy as np

from common import F, FLOOR, M0, MC, NB, NCH, SIGMA0, T, WARM_FRAMES, HERE, global_mask, iq, make_rfi, \
    read_csv, record_header
from gpu_quant import GpuQuantizer

F32 = np.float32


# SiteRfi.apply for every beam at once (same formulas; float32), then the uniform dither of prepare.py.
_GEN = cp.ElementwiseKernel(
    "float32 n1, float32 n2, float32 u, float16 e, float32 g, float32 rp, bool visible, float32 psys",
    "float32 xq",
    """
    float noise = fminf(fmaxf(rintf(32.0f + 4.0f * n1), 0.0f), 255.0f);
    float x = noise - 32.0f;
    float re = (float)e * g;
    float rpb = rp * g;
    float tot = 1.0f + rpb + re;
    float y = x + psys * re + 4.0f * sqrtf(fmaxf(tot * tot - 1.0f, 0.0f)) * n2;
    y = visible ? y + psys * rpb : y * (1.0f / (1.0f + rpb));
    xq = fminf(fmaxf(rintf(y + 32.0f), 0.0f), 255.0f) + (u - 0.5f);
    """, "noise_rfi_dither")


# codes [256][F][B] int8 -> Part B [B][F][128]: transpose through shared memory, 32 beams per block.
_PACK = cp.RawKernel(r"""
extern "C" __global__ void pack_int4(const signed char* c, unsigned char* o, int F, int B) {
    __shared__ unsigned char sh[32][257];
    int f = blockIdx.x, b0 = blockIdx.y * 32;
    for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
        int t = i / 32, bl = i % 32;
        sh[bl][t] = (unsigned char)c[((size_t)t * F + f) * B + b0 + bl];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * 128; i += blockDim.x) {
        int bl = i / 128, k = i % 128;
        o[((size_t)(b0 + bl) * F + f) * 128 + k] = (sh[bl][2 * k] & 0x0F) | ((sh[bl][2 * k + 1] & 0x0F) << 4);
    }
}
""", "pack_int4")


class Generator:
    """Noise + common site RFI + dither + int4 for one shard; next_minichunk() gives Part B [B][F][128] uint8."""

    def __init__(self, shard, seed, gain_sigma_db, t_first):
        rfi = make_rfi()
        g = shard * F + np.arange(F)                     # ascending global channel
        fil = NCH - 1 - g                                 # .fil order is descending
        self.rfi = rfi
        self.psys = F32(rfi.psys)
        self.rp = cp.asarray(rfi.rp.get() if hasattr(rfi.rp, "get") else rfi.rp)[fil].astype(F32)
        self.visible = cp.asarray(np.asarray(rfi.visible))[fil]
        self.e = cp.asarray(np.asarray(rfi.e)[:, fil])    # float16 [4096][F]
        rng_g = np.random.default_rng(4242)               # same gains on both shards
        gain = 10 ** (rng_g.normal(0, gain_sigma_db, NB) / 10) if gain_sigma_db > 0 else np.ones(NB)
        self.gain = cp.asarray(gain.astype(F32))
        self.rng = cp.random.default_rng([seed, shard])
        self.q = GpuQuantizer(NB, iq.shard_flags(global_mask("rfi"), shard))
        self.t = t_first - WARM_FRAMES * T                # global sample of the next frame
        self.pend, self.n_pend = [], 0
        for _ in range(WARM_FRAMES):
            self._frame()
        self.pend, self.n_pend = [], 0

    def _frame(self):
        rows = cp.asarray(self.rfi._rows(self.t, T))
        n1 = self.rng.standard_normal((T, F, NB), F32)
        n2 = self.rng.standard_normal((T, F, NB), F32)
        u = self.rng.random((T, F, NB), F32)
        xq = cp.empty((T, F, NB), F32)
        _GEN(n1, n2, u, self.e[rows][:, :, None], self.gain[None, None, :], self.rp[None, :, None],
             self.visible[None, :, None], self.psys, xq)
        del n1, n2, u
        self.pend.append(self.q.process_frame(xq))
        self.n_pend += T
        self.t += T

    def next_minichunk(self):
        while self.n_pend < MC:
            self._frame()
        c = cp.concatenate(self.pend)                     # [n][F][B] int8
        blk, rest = c[:MC], c[MC:]
        self.pend, self.n_pend = ([rest], len(rest)) if len(rest) else ([], 0)
        blk = cp.ascontiguousarray(blk)
        out = cp.empty((NB, F, MC // 2), cp.uint8)        # Part B [B][F][128], sample 2k in the low nibble
        _PACK((F, NB // 32), (256,), (blk, out, np.int32(F), np.int32(NB)))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, choices=[0, 1], required=True)
    ap.add_argument("--outdir", default="/dev/shm/frbinj")
    ap.add_argument("--ahead", type=int, default=10)
    ap.add_argument("--frames", type=int, help="default: the whole schedule")
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--gain-sigma-db", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--bench", type=int, help="time this many minichunks and exit (writes nothing)")
    a = ap.parse_args()
    s = a.shard
    gen = Generator(s, a.seed, a.gain_sigma_db, M0 * MC)
    if a.bench:
        host = cp.cuda.alloc_pinned_memory(NB * F * MC // 2)
        pb = np.frombuffer(host, np.uint8, NB * F * MC // 2).reshape(NB, F, MC // 2)
        gen.next_minichunk().get(out=pb)
        t = time.time()
        for _ in range(a.bench):
            gen.next_minichunk().get(out=pb)
        dt = (time.time() - t) / a.bench
        print(f"shard {s}: {dt * 1e3:.0f} ms per minichunk (real time: 273 ms); "
              f"GPU memory {cp.get_default_memory_pool().total_bytes() / 2**30:.1f} GiB")
        return

    prep = HERE / "prep_rfi"
    sched = [] if a.noise_only else read_csv(HERE / "schedule.csv")
    n_frames = a.frames or int(open(HERE / "schedule.csv.nframes").read())
    out = Path(a.outdir) / f"s{s}"
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*"):
        p.unlink()
    head_a = (prep / f"part_a.s{s}.bin").read_bytes()
    frb = {r["name"]: np.load(prep / "frb" / f"{r['name']}.s{s}.npy", mmap_mode="r") for r in sched}
    by_mc = {}
    for r in sched:
        for m in range(int(r["start_mc"]), int(r["start_mc"]) + int(r["n_mc"])):
            by_mc.setdefault(m, []).append((int(r["beam"]), r["name"], int(r["start_mc"])))
    log = open(HERE / f"producer.rfiall.s{s}.log", "w")
    host = cp.cuda.alloc_pinned_memory(NB * F * MC // 2)
    part_b = np.frombuffer(host, np.uint8, NB * F * MC // 2).reshape(NB, F, MC // 2)

    def path(n):
        return out / f"mc_{n:07d}.bin"

    consumed = -1

    def update_consumed():
        nonlocal consumed
        while True:
            p = path(consumed + 1)
            try:
                st = p.stat()
            except FileNotFoundError:
                return
            if st.st_atime_ns <= st.st_mtime_ns:
                return
            consumed += 1
            old = path(consumed - 2)
            if old.exists():
                old.unlink()

    t_start = time.time()
    for n in range(n_frames):
        while n - consumed > a.ahead:
            time.sleep(0.01)
            update_consumed()
        t0 = time.time()
        m = M0 + n
        gen.next_minichunk().get(out=part_b)
        n_frb = 0
        for beam, name, st in by_mc.get(m, []):
            part_b[beam] = frb[name][m - st]
            n_frb += 1
        tmp = out / f".tmp_{n}"
        with open(tmp, "wb") as f:
            f.write(record_header(m, n))
            f.write(head_a)
            f.write(memoryview(part_b).cast("B"))
        os.rename(tmp, path(n))
        update_consumed()
        log.write(f"{n} {time.time() - t_start:.3f} {time.time() - t0:.3f} {n_frb} {consumed}\n")
        if n % 50 == 0:
            log.flush()
    while consumed < n_frames - 1:
        time.sleep(0.05)
        update_consumed()
    time.sleep(2)
    for p in out.glob("mc_*.bin"):
        p.unlink()
    log.write(f"done {time.time() - t_start:.3f}\n")
    log.close()


if __name__ == "__main__":
    main()
