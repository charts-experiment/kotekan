"""Offline int4 quantization of everything the producer sends (per variant: norfi | rfi).

Each series (one beam) is quantized with Kotekan's reference quantizer (bit-exact model of the GPU one),
causally and continuously, after WARM_FRAMES noise frames that warm its statistics. Output per shard is
packed Part B blocks [n_mc][F][128] (uint8), one per minichunk:
  frb/<name>.s<shard>.npy   the FRB file (noise after its end, up to a whole minichunk)
  pool.s<shard>.npy         NPOOL noise realizations x POOL_MC minichunks, for beams without an FRB
  rfibeam<k>.s<shard>.npy   rfi variant: noise + site RFI for the whole run, for RFI_BEAMS[k]
  part_a.s<shard>.bin       Part A of a whole frame (constant)
In the rfi variant every series gets the site RFI on the common clock (global sample index) and the m1 mask.

    OMP_NUM_THREADS=1 ~/venv-frb/bin/python prepare.py --variant norfi|rfi [--workers 20]
"""

import argparse
import os
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common import (BLOCK, F, HERE, M0, MC, NCH, RFI_BEAMS, T, WARM_FRAMES, iq, make_rfi, noise_u8, part_a,
                    quantizer, read_csv, read_fil)

NPOOL, POOL_MC = 64, 16
K = 10  # valid raw spectra per FRB sample


def run_series(variant, out_paths, n_mc, t0, rows_fn, seed):
    """Quantize one beam: out samples [0, n_mc*MC) start at global sample t0; rows_fn(a, b) gives .fil-order
    uint8 rows for out samples [a, b) (None = noise). Writes packed blocks into out_paths[shard][i]."""
    rng = np.random.default_rng(seed)
    rfi = make_rfi() if variant == "rfi" else None
    qz = [quantizer(variant, s) for s in (0, 1)]
    outs = [np.load(p, mmap_mode="r+") for p in out_paths]
    exposure = np.full((T, F // 32), K, np.uint8)
    pend = [[], []]
    n_out = n_mc * MC
    first = -WARM_FRAMES * T
    written = 0
    for a in range(first, n_out, T):
        b = a + T
        rows = rows_fn(a, b) if a >= 0 else None
        if rows is None or len(rows) < T:
            noise = noise_u8(rng, T - (0 if rows is None else len(rows)))
            rows = noise if rows is None else np.concatenate([rows, noise])
        if rfi is not None:
            rows = rfi.apply(rows, t0 + a, rng=rng)
        # ascending g; uniform dither: integer counts with sigma 4 alias with the 2-levels-per-sigma int4 rounding
        x = np.ascontiguousarray(rows[:, ::-1], dtype=np.float32) + (rng.random(rows.shape, np.float32) - 0.5)
        for s in (0, 1):
            q = qz[s].process_frame(x[:, s * F:(s + 1) * F, None], exposure)[:, :, 0]
            if a >= 0:
                pend[s].append(q)
        if a < 0:
            continue
        while sum(len(p) for p in pend[0]) >= MC or (b >= n_out and pend[0]):
            for s in (0, 1):
                c = np.concatenate(pend[s])
                blk, rest = c[:MC], c[MC:]
                if len(blk) < MC:                                  # never: n_out is a multiple of MC
                    raise RuntimeError("partial minichunk")
                outs[s][written] = iq.pack_int4(blk.T)              # [F][256] -> [F][128]
                pend[s] = [rest] if len(rest) else []
            written += 1
            if written == n_mc:
                break
        if written == n_mc:
            break
    for o in outs:
        o.flush()
    return written


def task_frb(args):
    variant, out, row = args
    data, _ = read_fil(HERE / "fil" / row["fil"])
    n_mc = int(row["n_mc"])
    paths = [out / "frb" / f"{row['name']}.s{s}.npy" for s in (0, 1)]
    for p in paths:
        np.lib.format.open_memmap(p, "w+", np.uint8, (n_mc, F, MC // 2)).flush()

    def rows(a, b):
        return np.asarray(data[a:b]) if a < len(data) else None

    t = time.time()
    run_series(variant, paths, n_mc, int(row["start_mc"]) * MC, rows, zlib.crc32(row["name"].encode()))
    return f"{row['name']} {n_mc} mc {time.time() - t:.0f} s"


def task_pool(args):
    variant, out, r = args
    paths = [out / f"pool_r{r}.s{s}.npy" for s in (0, 1)]
    for p in paths:
        np.lib.format.open_memmap(p, "w+", np.uint8, (POOL_MC, F, MC // 2)).flush()
    # pool series sit at an arbitrary early time; in the rfi variant they get RFI too
    run_series(variant, paths, POOL_MC, 10_000_000 + r * POOL_MC * MC, lambda a, b: None, 1000 + r)
    return f"pool {r}"


def task_rfibeam(args):
    variant, out, k, n_frames = args
    paths = [out / f"rfibeam{k}.s{s}.npy" for s in (0, 1)]
    for p in paths:
        np.lib.format.open_memmap(p, "w+", np.uint8, (n_frames, F, MC // 2)).flush()
    t = time.time()
    run_series(variant, paths, n_frames, M0 * MC, lambda a, b: None, 5000 + k)
    return f"rfibeam {k} {time.time() - t:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["norfi", "rfi"], required=True)
    ap.add_argument("--schedule", default=str(HERE / "schedule.csv"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", choices=["frb", "pool", "rfibeam"])
    a = ap.parse_args()
    out = HERE / f"prep_{a.variant}"
    (out / "frb").mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        (out / f"part_a.s{s}.bin").write_bytes(part_a(a.variant, s))
    sched = read_csv(a.schedule)
    n_frames = int(open(a.schedule + ".nframes").read())
    tasks = []
    if a.variant == "rfi" and a.only in (None, "rfibeam"):
        tasks += [(task_rfibeam, (a.variant, out, k, n_frames)) for k in range(len(RFI_BEAMS))]
    if a.only in (None, "frb"):
        tasks += [(task_frb, (a.variant, out, r)) for r in sorted(sched, key=lambda r: -int(r["n_mc"]))]
    if a.only in (None, "pool"):
        tasks += [(task_pool, (a.variant, out, r)) for r in range(NPOOL)]
    t = time.time()
    with Pool(a.workers) as p:
        for msg in p.imap_unordered(call, tasks):
            print(f"[{time.time() - t:6.0f} s] {msg}", flush=True)
    if a.only in (None, "pool"):
        for s in (0, 1):
            pool = np.lib.format.open_memmap(out / f"pool.s{s}.npy", "w+", np.uint8, (NPOOL * POOL_MC, F, MC // 2))
            for r in range(NPOOL):
                pool[r * POOL_MC:(r + 1) * POOL_MC] = np.load(out / f"pool_r{r}.s{s}.npy")
                os.remove(out / f"pool_r{r}.s{s}.npy")
            pool.flush()
    assert BLOCK == F * MC // 2 and NCH == 2 * F
    print(f"done in {time.time() - t:.0f} s -> {out}")


def call(ft):
    f, args = ft
    return f(args)


if __name__ == "__main__":
    main()
