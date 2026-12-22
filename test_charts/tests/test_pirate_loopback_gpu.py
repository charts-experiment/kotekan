"""End to end on loopback: both shards -> cudaChartsMinichunkOutput -> pirateNetworkSend -> TCP.

    KOTEKAN_BIN=build/kotekan/kotekan PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python \
        -m unittest test_charts.tests.test_pirate_loopback_gpu -v
(KOTEKAN_BIN defaults to build-tc/kotekan/kotekan, as in test_int4_quantizer_gpu.)

The run is the one of test_minichunk_output_gpu (beamformer with the pirate ring and the copy
command, one rawFileWrite per shard for the pirate host buffer), plus pirateNetworkSend stages
reading the same buffer and sending to receivers in this test that speak pirate's X->FRB
protocol v2 (pirateNetworkSend.hpp; github.com/kmsmith137/pirate, notes/network_protocol.md).
The receiver plays pirate: it reads the header, takes the payload size of each minichunk from
the metadata (len(beam_ids) x len(freq_channels) x 132 bytes) and keeps a SHA-256 of every
payload. Checked on both shards and every connection:

1. the recorded pirate frames are correct (test_minichunk_output_gpu's checks: predicted
   emissions, metadata, bytes against the int4 reference), so they can serve as reference;
2. header: magic 0xf4bf4b02, flags 0 (no ack), metadata length a multiple of 8 with a zero
   terminator; metadata = the configured xengine_metadata plus version 2 and freq_channels =
   the shard's freq_channel_range;
3. one minichunk per recorded frame, in order: magic, seq = the frame's fpga_seq_num (seq_divisor
   1), and payload = the frame's (scale, offset) block then int4 block of the sender's
   beam_range, byte for byte (by SHA-256);
4. no pirate ERROR/FATAL in the log.

drop_frames is false, so nothing may be missing. Synthetic verification only. Skipped while any
Kotekan or a correlator owns the GPU. Artifacts: test_charts/results/pirate_loopback/
(git-excluded), or $PIRATE_LOOPBACK_RESULTS. test_production_frame needs >= 12 GB free in TMPDIR.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import tempfile
import threading
import time
import unittest

import numpy as np

from test_charts.sim import int4_quantizer as iq
from test_charts.sim.packet_loss import read_product
from test_charts.tests import test_minichunk_output_gpu as mo

ROOT = Path(__file__).resolve().parents[2]
BINARY = mo.BINARY
RESULTS = Path(os.environ.get("PIRATE_LOOPBACK_RESULTS",
                              ROOT / "test_charts/results/pirate_loopback"))
F = iq.F_LOCAL
MAGIC = 0xF4BF4B02
SCALES_BYTES = 4                    # float16 (scale, offset) per beam and channel
DATA_BYTES = iq.MINICHUNK // 2      # 256 int4 samples per beam and channel
UNIX_NS_AT_SEQ_0 = 1772483060000000000


def metadata(n_beams: int) -> dict:
    """pirate xengine_metadata for one receiver of n_beams beams (values are only carried)."""
    return {
        "zone_nfreq": [2 * F], "zone_freq_edges": [299.85, 501.45], "beamset": 1,
        "beam_ids": list(range(n_beams)),
        "beam_positions_x": [round(0.01 * b, 6) for b in range(n_beams)],
        "beam_positions_y": [0.0] * n_beams,
        "unix_ns_at_seq_0": UNIX_NS_AT_SEQ_0, "dt_ns_per_seq": 3333,
        "seq_per_frb_time_sample": iq.SEQ_PER_SAMPLE, "noise_variance": 1.0,
        "tel_origin_itrs_lat_deg": -33.42, "tel_origin_itrs_lon_deg": -70.86,
        "tel_grid_x_axis": [1.0, 0.0, 0.0], "tel_grid_y_axis": [0.0, 1.0, 0.0],
        "tel_dish_elev_axis": [1.0, 0.0, 0.0], "tel_dish_vert_axis": [0.0, 0.0, 1.0],
        "tel_dish_coelev_deg": 0.0, "tel_dish_separation_x_m": 0.6,
        "tel_dish_separation_y_m": 0.6,
    }


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            return None if got == 0 else bytes(buf[:got])
        got += k
    return bytes(buf)


class Receiver:
    """A minimal pirate receiver: accepts any number of senders on one port."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.5)
        self.port = self.sock.getsockname()[1]
        self.connections = []           # dicts filled by the connection threads
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.threads = [threading.Thread(target=self.accept_loop, daemon=True)]
        self.threads[0].start()

    def accept_loop(self):
        while not self.stopping.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            record = {"errors": [], "minichunks": []}
            with self.lock:
                self.connections.append(record)
            t = threading.Thread(target=self.serve, args=(conn, record), daemon=True)
            self.threads.append(t)
            t.start()

    def serve(self, conn: socket.socket, record: dict):
        conn.settimeout(None)
        try:
            head = recv_exact(conn, 12)
            if head is None or len(head) < 12:
                record["errors"].append("connection closed in the header")
                return
            magic, flags, text_bytes = struct.unpack("<III", head)
            text = recv_exact(conn, text_bytes) or b""
            record.update(magic=magic, flags=flags, text_bytes=text_bytes,
                          zero_terminated=b"\0" in text)
            meta = json.loads(text.split(b"\0", 1)[0])
            record["metadata"] = meta
            payload = len(meta["beam_ids"]) * len(meta["freq_channels"]) \
                * (SCALES_BYTES + DATA_BYTES)
            record["payload_bytes"] = payload
            while True:
                mh = recv_exact(conn, 12)
                if mh is None:
                    return                  # orderly close by the sender
                if len(mh) < 12:
                    record["errors"].append("truncated minichunk header")
                    return
                m_magic, seq = struct.unpack("<IQ", mh)
                body = recv_exact(conn, payload)
                if body is None or len(body) < payload:
                    record["errors"].append(f"truncated payload at seq {seq}")
                    return
                record["minichunks"].append(
                    (m_magic, seq, hashlib.sha256(body).hexdigest()))
        except Exception as exc:            # reported by the test, never raised in a thread
            record["errors"].append(repr(exc))
        finally:
            conn.close()

    def received(self, n_shard_ranges: int) -> int:
        with self.lock:
            if len(self.connections) < n_shard_ranges:
                return -1
            return min(len(c["minichunks"]) for c in self.connections)

    def close(self):
        self.stopping.set()
        self.sock.close()
        for t in self.threads:
            t.join(timeout=10)


def expected_payload_sha(frame: np.ndarray, nb: int, r0: int, r1: int) -> str:
    """SHA-256 of what pirateNetworkSend sends for beams [r0, r1) of a recorded frame."""
    raw = frame.tobytes()
    scales = raw[r0 * F * SCALES_BYTES:r1 * F * SCALES_BYTES]
    base = nb * F * SCALES_BYTES
    data = raw[base + r0 * F * DATA_BYTES:base + r1 * F * DATA_BYTES]
    return hashlib.sha256(scales + data).hexdigest()


class PirateLoopbackGPU(unittest.TestCase):
    # The recorded-frame checks of test_minichunk_output_gpu, reused as they are.
    check_case = mo.MinichunkOutputGPU.check_case
    check_record = mo.MinichunkOutputGPU.check_record

    @classmethod
    def setUpClass(cls):
        mo.MinichunkOutputGPU.setUpClass.__func__(cls)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="charts-pirate-loopback-"))
        self.report = {"test": self._testMethodName}

    def tearDown(self):
        dest = RESULTS / self._testMethodName
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("run.yaml", "kotekan.txt"):
            if (self.tmp / name).exists():
                shutil.copyfile(self.tmp / name, dest / name)
        (dest / "report.json").write_text(json.dumps(self.report, indent=1, default=str))
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------ running
    def run_case(self, case: mo.Case, ranges, timeout=600):
        """ranges: list of (r0, r1) beam ranges of the copied frame, one receiver each; every
        shard runs one pirateNetworkSend per range."""
        receivers = [Receiver() for _ in ranges]
        senders = {}

        def edit(cfg):
            for shard in (0, 1):
                for j, ((r0, r1), rx) in enumerate(zip(ranges, receivers)):
                    name = f"pirate_send_{shard}_{j}"
                    senders[name] = (shard, r0, r1, j)
                    cfg[name] = {
                        "kotekan_stage": "pirateNetworkSend", "log_level": "info",
                        "in_buf": f"pirate_{shard}", "server_ip": "127.0.0.1",
                        "server_port": rx.port, "num_beams": case.nb, "beam_range": [r0, r1],
                        "freq_channel_range": [F * shard, F * (shard + 1)], "ack": False,
                        "drop_frames": False, "reconnect_time": 1,
                        "xengine_metadata": metadata(r1 - r0)}

        cfg_path, cfg, inp, out = mo.build(self.tmp, case, edit=edit)
        mo.write_inputs(inp, case.starts, case.flags, case.t_raw, case.seed)
        n_expected = len(case.emissions)
        proc = mo.launch(cfg_path, self.tmp / "kotekan.txt", mo.free_port())
        t0 = time.monotonic()
        try:
            ok = mo.wait_outputs(proc, mo.expected_records(case, out, cfg), timeout)
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and proc.poll() is None and \
                    min(rx.received(2) for rx in receivers) < n_expected:
                time.sleep(0.2)
            exited_early = proc.poll()
        finally:
            rc, t_stop = mo.stop(proc)
            for rx in receivers:
                rx.close()
        self.report.update(run_seconds=round(time.monotonic() - t0, 1), rc=rc,
                           exited_before_sigint=exited_early, stop_seconds=round(t_stop, 2),
                           ranges=ranges)
        log = (self.tmp / "kotekan.txt").read_text()
        self.assertIsNone(exited_early, log[-4000:])
        self.assertEqual(rc, 0, log[-4000:])
        self.assertTrue(ok, "incomplete pirate/exposure records")
        return cfg, out, log, receivers, senders

    # ------------------------------------------------------------------ checks
    def check_network(self, case: mo.Case, cfg, out: Path, receivers, senders):
        n = len(case.emissions)
        frames = {}
        for shard in (0, 1):
            frames[shard] = []
            for k in range(n):
                meta, raw = read_product(out / f"pirate.shard{shard}_{k:07d}.bin", "uint8",
                                         (case.frame_bytes,))
                frames[shard].append((int(meta.fpga_seq_num), raw))
        summary = []
        for name, (shard, r0, r1, j) in sorted(senders.items()):
            sent = cfg[name]["xengine_metadata"]
            conns = [c for c in receivers[j].connections
                     if (c.get("metadata") or {}).get("freq_channels", [None])[0] == F * shard]
            self.assertEqual(len(conns), 1, f"{name}: connections {len(conns)}")
            c = conns[0]
            self.assertEqual(c["errors"], [], name)
            # 2. header
            self.assertEqual(c["magic"], MAGIC, name)
            self.assertEqual(c["flags"], 0, name)
            self.assertEqual(c["text_bytes"] % 8, 0, name)
            self.assertTrue(c["zero_terminated"], name)
            want = dict(sent, version=2, freq_channels=list(range(F * shard, F * (shard + 1))))
            self.assertEqual(c["metadata"], want, name)
            self.assertEqual(c["payload_bytes"], (r1 - r0) * F * (SCALES_BYTES + DATA_BYTES))
            # 3. minichunks
            got = c["minichunks"]
            self.assertEqual(len(got), n, f"{name}: minichunks received")
            for k, ((magic, seq, sha), (fseq, raw)) in enumerate(zip(got, frames[shard])):
                self.assertEqual(magic, MAGIC, (name, k))
                self.assertEqual(seq, fseq, (name, k))
                self.assertEqual(seq % iq.MINICHUNK_SEQ, 0, (name, k))
                self.assertEqual(sha, expected_payload_sha(raw, case.nb, r0, r1), (name, k))
            seqs = [s for _, s, _ in got]
            self.assertEqual(seqs, sorted(set(seqs)), f"{name}: seq not increasing")
            summary.append({"sender": name, "shard": shard, "beam_range": [r0, r1],
                            "minichunks": len(got), "first_seq": seqs[0] if seqs else None,
                            "payload_bytes": c["payload_bytes"]})
        self.report["network"] = summary
        return summary

    def run_and_check(self, case, ranges, timeout=600):
        self.assertGreater(len(case.emissions), 0, "case emits no minichunk")
        cfg, out, log, receivers, senders = self.run_case(case, ranges, timeout)
        self.check_case(case, cfg, out, log)            # 1. and part of 4.
        self.check_network(case, cfg, out, receivers, senders)
        bad = [ln for ln in log.splitlines()
               if ("ERROR" in ln or "FATAL" in ln) and "pirate_send" in ln]
        self.assertEqual(bad, [], "pirateNetworkSend errors")

    # ------------------------------------------------------------------ cases
    def test_loopback_b128(self):
        """Unaligned seq plan of test_minichunk_output_gpu (7 minichunks, lost and fully flagged
        frames), all 128 beams to one receiver, both shards."""
        case = mo.Case(mo.PLAN_U, flags=mo.flags_u, seed=1201)
        self.run_and_check(case, [(0, case.nb)])

    def test_split_beam_ranges_b256(self):
        """B = 256, beams [64, 192) copied to the host; each shard sends beams [0, 64) of the
        frame to one receiver and [64, 128) to another (pirate beam subsets)."""
        case = mo.Case(mo.PLAN_U, b=256, r=3, n=2, beams=(64, 192), depth=1, flags=mo.flags_u,
                       seed=1202)
        self.run_and_check(case, [(0, 64), (64, 128)])

    def test_production_frame(self):
        """T_raw = 15360 and B = 128: 4 minichunks of 181 MB per shard."""
        free = shutil.disk_usage(tempfile.gettempdir()).free
        if free < 12 * 2 ** 30:
            self.skipTest(f"TMPDIR has {free / 2 ** 30:.1f} GiB free, need 12")
        case = mo.Case(mo.PLAN_P, t_raw=15360, w=2, g=20, fmt="none", min_update=16,
                       seed=1203)
        self.run_and_check(case, [(0, case.nb)], timeout=1200)


if __name__ == "__main__":
    unittest.main()
