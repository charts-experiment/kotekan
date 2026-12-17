"""Writes the pirate host frames of one shard as rawFileRead records <outdir>/s<shard>/mc_<n>.bin, staying at
most --ahead files ahead of what rawFileRead has opened (atime > mtime) and deleting the files already read.

Frame n is minichunk M0 + n: Part A (constant) + per beam one Part B block taken from, in order of priority,
the FRB scheduled on that beam, the RFI beam (rfi variant), or a random noise-pool block.

    ~/venv-frb/bin/python producer.py --variant norfi|rfi --shard 0|1 [--outdir /dev/shm/frbinj] [--ahead 10]
"""

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np

from common import HERE, M0, NB, RFI_BEAMS, record_header, read_csv


LOOKAHEAD = 200     # minichunks (~55 s) read into the page cache ahead of the writer


def prefetch(frb, rfib, by_beam, n_frames, progress):
    """Read the FRB and RFI-beam blocks of the next LOOKAHEAD minichunks with pread (outside the GIL), so the
    writer never waits on the HDD when part of the page cache was evicted."""
    fds = {}

    def touch(arr, i):
        key = arr.filename
        if key not in fds:
            fds[key] = os.open(key, os.O_RDONLY)
        nb = arr[0].nbytes
        os.pread(fds[key], nb, arr.offset + i * nb)

    n = 0
    while n < n_frames:
        if n > progress[0] + LOOKAHEAD:
            time.sleep(0.05)
            continue
        m = M0 + n
        for b, spans in by_beam.items():
            for st, en, name in spans:
                if st <= m < en:
                    touch(frb[name], m - st)
        for arr in rfib.values():
            touch(arr, n % len(arr))
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["norfi", "rfi"], required=True)
    ap.add_argument("--shard", type=int, choices=[0, 1], required=True)
    ap.add_argument("--outdir", default="/dev/shm/frbinj")
    ap.add_argument("--ahead", type=int, default=30)
    ap.add_argument("--frames", type=int, help="default: the whole schedule")
    ap.add_argument("--noise-only", action="store_true", help="no FRBs (noise, and RFI beams in the rfi variant)")
    a = ap.parse_args()

    s = a.shard
    prep = HERE / f"prep_{a.variant}"
    sched = [] if a.noise_only else read_csv(HERE / "schedule.csv")
    n_frames = a.frames or int(open(HERE / "schedule.csv.nframes").read())
    out = Path(a.outdir) / f"s{s}"
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*"):
        p.unlink()

    part_a = (prep / f"part_a.s{s}.bin").read_bytes()
    pool = np.load(prep / f"pool.s{s}.npy")                       # in RAM
    frb = {r["name"]: np.load(prep / "frb" / f"{r['name']}.s{s}.npy", mmap_mode="r") for r in sched}
    rfib = {}
    if a.variant == "rfi":
        rfib = {b: np.load(prep / f"rfibeam{k}.s{s}.npy", mmap_mode="r") for k, b in enumerate(RFI_BEAMS)}
    by_beam = {b: [] for b in range(NB)}
    for r in sched:
        by_beam[int(r["beam"])].append((int(r["start_mc"]), int(r["start_mc"]) + int(r["n_mc"]), r["name"]))
    rng = np.random.default_rng(77 + s)
    progress = [0]
    threading.Thread(target=prefetch, args=(frb, rfib, by_beam, n_frames, progress), daemon=True).start()
    log = open(HERE / f"producer.{a.variant}.s{s}.log", "w")

    def path(n):
        return out / f"mc_{n:07d}.bin"

    consumed = -1                       # highest frame whose file rawFileRead has opened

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
        progress[0] = n
        m = M0 + n
        iov = [record_header(m, n), part_a]
        n_frb = 0
        for b in range(NB):
            blk = None
            for st, en, name in by_beam[b]:
                if st <= m < en:
                    blk = frb[name][m - st]
                    n_frb += 1
                    break
            if blk is None:
                # RFI beams repeat their prepared run when the run is longer than it
                blk = rfib[b][n % len(rfib[b])] if b in rfib else pool[rng.integers(len(pool))]
            iov.append(memoryview(np.ascontiguousarray(blk)).cast("B"))
        tmp = out / f".tmp_{n}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        total = sum(len(v) for v in iov)
        done = os.writev(fd, iov)
        if done != total:                                   # partial write: finish piece by piece
            off = 0
            for v in iov:
                if off + len(v) > done:
                    os.write(fd, v[max(0, done - off):])
                off += len(v)
        os.close(fd)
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
