"""Loopback stand-in for pirate: accepts the pirateNetworkSend connections, checks every minichunk against what
the producer was meant to send (seq continuity, Part A, the Part B blocks of FRB and RFI beams) and logs
arrival times. Not a pirate replacement: it never sends acks.

    ~/venv-frb/bin/python sink.py --variant norfi [--port 5500] [--connections 2] [--frames N]
"""

import argparse
import json
import socket
import struct
import threading
import time

import numpy as np

from common import BLOCK, F, HERE, M0, NB, RFI_BEAMS, SEQ_PER_MC, read_csv

MAGIC = 0xF4BF4B02


def recv_exact(conn, view):
    got = 0
    while got < len(view):
        n = conn.recv_into(view[got:])
        if n == 0:
            raise ConnectionError("closed")
        got += n


def serve(conn, a, results, idx, expected):
    hdr = bytearray(12)
    recv_exact(conn, memoryview(hdr))
    magic, flags, nbytes = struct.unpack("<III", hdr)
    text = bytearray(nbytes)
    recv_exact(conn, memoryview(text))
    meta = json.loads(bytes(text).split(b"\0")[0])
    shard = meta["freq_channels"][0] // F
    part_a = (HERE / f"prep_{a.prep}" / f"part_a.s{shard}.bin").read_bytes()
    frb, rfib = expected(shard)
    size = 12 + NB * F * 4 + NB * BLOCK
    buf = bytearray(size)
    mv = memoryview(buf)
    log, errors, last = [], [], None
    while True:
        try:
            recv_exact(conn, mv)
        except ConnectionError:
            break
        t = time.time()
        magic, seq = struct.unpack("<IQ", buf[:12])
        m = seq // SEQ_PER_MC
        if magic != MAGIC or seq % SEQ_PER_MC:
            errors.append(f"bad header seq {seq}")
        if last is not None and m != last + 1:
            errors.append(f"gap {last} -> {m}")
        last = m
        if bytes(mv[12:12 + len(part_a)]) != part_a:
            errors.append(f"part A differs at {m}")
        base = 12 + len(part_a)
        n_checked = 0
        for b, (blocks, st) in frb.get(m, {}).items():
            if mv[base + b * BLOCK: base + (b + 1) * BLOCK] != memoryview(blocks[m - st]).cast("B"):
                errors.append(f"FRB block differs: beam {b} minichunk {m}")
            n_checked += 1
        for b, arr in rfib.items():
            if mv[base + b * BLOCK: base + (b + 1) * BLOCK] != memoryview(np.ascontiguousarray(arr[m - M0])).cast("B"):
                errors.append(f"RFI block differs: beam {b} minichunk {m}")
        log.append((m, t, n_checked))
    results[idx] = {"shard": shard, "meta_keys": sorted(meta), "log": log, "errors": errors[:20],
                    "n_errors": len(errors)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["norfi", "rfi", "rfiall"], required=True)
    ap.add_argument("--port", type=int, default=5500)
    ap.add_argument("--connections", type=int, default=2)
    ap.add_argument("--noise-only", action="store_true")
    a = ap.parse_args()
    a.prep = "rfi" if a.variant == "rfiall" else a.variant      # rfiall: same mask, Part A and FRB blocks as rfi
    prep = HERE / f"prep_{a.prep}"
    sched = [] if a.noise_only else read_csv(HERE / "schedule.csv")

    def expected(shard):
        frb = {}
        for r in sched:
            arr = np.load(prep / "frb" / f"{r['name']}.s{shard}.npy", mmap_mode="r")
            st = int(r["start_mc"])
            for m in range(st, st + int(r["n_mc"])):
                frb.setdefault(m, {})[int(r["beam"])] = (arr, st)
        rfib = {}
        if a.variant == "rfi":
            rfib = {b: np.load(prep / f"rfibeam{k}.s{shard}.npy", mmap_mode="r") for k, b in enumerate(RFI_BEAMS)}
        return frb, rfib

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(a.connections)
    print(f"listening on 127.0.0.1:{a.port}", flush=True)
    results, threads = [None] * a.connections, []
    for i in range(a.connections):
        conn, _ = srv.accept()
        th = threading.Thread(target=serve, args=(conn, a, results, i, expected))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    summary = []
    for r in results:
        log = r["log"]
        dur = log[-1][1] - log[0][1] if len(log) > 1 else 0
        summary.append({"shard": r["shard"], "minichunks": len(log),
                        "first": log[0][0] if log else None, "last": log[-1][0] if log else None,
                        "period_ms": 1e3 * dur / max(1, len(log) - 1),
                        "frb_blocks_checked": sum(x[2] for x in log),
                        "n_errors": r["n_errors"], "errors": r["errors"]})
    if len(results) == 2 and all(r["log"] for r in results):
        t0 = {m: t for m, t, _ in results[0]["log"]}
        skew = [t - t0[m] for m, t, _ in results[1]["log"] if m in t0]
        summary.append({"shard_skew_s_min_max": [min(skew), max(skew)]})
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(HERE / f"sink.{a.variant}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
