"""Records when Kotekan sends each minichunk, from its REST server (no Kotekan changes).

Per shard and minichunk:
  t_ready     when rawFileRead marked the frame full (buffer `last_frame_arrival_time`, set by Kotekan)
  t_send_end  when pirateNetworkSend's sent_minichunk counter went up, i.e. sendmsg() returned for the whole
              minichunk (data handed to the kernel; polled every POLL_S, so up to POLL_S late)
Writes send_timing_minichunks.csv (every minichunk) and send_timing.csv (one row per chunk = 8 minichunks:
the last minichunk of the chunk), with t_obj = unix_ns_at_seq_0 + (seq + MC_SEQ) * DT_SEQ when given.
"""

import csv
import json
import re
import threading
import time
import urllib.request

POLL_S = 0.002
CHUNK_MC = 8


class SendTiming(threading.Thread):
    def __init__(self, rest_port, first_seq, seq_per_mc, unix0=None, dt_seq=3333):
        super().__init__(daemon=True)
        self.url = f"http://127.0.0.1:{rest_port}"
        self.first_seq, self.mc_seq, self.unix0, self.dt_seq = first_seq, seq_per_mc, unix0, dt_seq
        self.ready = {0: [], 1: []}             # arrival times (unix s), in frame order
        self.sent = {0: [], 1: []}              # (t_send_end, seq)
        self.stop_ev = threading.Event()

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=1) as r:
            return r.read().decode()

    def run(self):
        last_arr = {0: None, 1: None}
        n_sent = {0: 0, 1: 0}
        n_drop = {0: 0, 1: 0}
        nxt = {0: self.first_seq, 1: self.first_seq}
        while not self.stop_ev.is_set():
            try:
                m = self.get("/metrics")
                t = time.time()
                b = json.loads(self.get("/buffers"))
            except Exception:
                time.sleep(0.05)
                continue
            for s in (0, 1):
                arr = b.get(f"pirate_{s}", {}).get("last_frame_arrival_time")
                if arr and arr != last_arr[s]:
                    self.ready[s].append(arr)
                    last_arr[s] = arr
                d = re.search(rf'dropped_frame_count{{stage_name="/pirate_send_{s}"}} (\d+)', m)
                c = re.search(rf'sent_minichunk_count{{stage_name="/pirate_send_{s}"}} (\d+)', m)
                if d:
                    nxt[s] += (int(d[1]) - n_drop[s]) * self.mc_seq
                    n_drop[s] = int(d[1])
                if c:
                    for _ in range(int(c[1]) - n_sent[s]):
                        self.sent[s].append((t, nxt[s]))
                        nxt[s] += self.mc_seq
                    n_sent[s] = int(c[1])
            time.sleep(POLL_S)

    def t_obj(self, seq):
        return (self.unix0 + (seq + self.mc_seq) * self.dt_seq) / 1e9 if self.unix0 else ""

    def write(self, run):
        self.stop_ev.set()
        self.join(timeout=5)
        rows = []
        for s in (0, 1):
            for t_end, seq in self.sent[s]:
                k = (seq - self.first_seq) // self.mc_seq
                t_ready = self.ready[s][k] if k < len(self.ready[s]) else ""
                rows.append({"shard": s, "seq": seq, "t_obj_unix": self.t_obj(seq), "t_ready_unix": t_ready,
                             "t_send_end_unix": t_end})
        cols = ["shard", "seq", "t_obj_unix", "t_ready_unix", "t_send_end_unix"]
        with open(run / "send_timing_minichunks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        chunk = [r for r in rows if ((r["seq"] - self.first_seq) // self.mc_seq) % CHUNK_MC == CHUNK_MC - 1]
        with open(run / "send_timing.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["shard", "seq", "t_obj_unix", "t_send_end_unix"])
            w.writeheader()
            for r in chunk:   # seq = first seq of the chunk; times = its last minichunk
                w.writerow({"shard": r["shard"], "seq": r["seq"] - (CHUNK_MC - 1) * self.mc_seq,
                            "t_obj_unix": r["t_obj_unix"], "t_send_end_unix": r["t_send_end_unix"]})
        return summary(rows, chunk, self.unix0 is not None)


def summary(rows, chunk, has_obj):
    out = [f"minichunks registrados: {len(rows)} (shard 0: {sum(r['shard'] == 0 for r in rows)}, "
           f"shard 1: {sum(r['shard'] == 1 for r in rows)})"]
    for s in (0, 1):
        ch = [r["t_send_end_unix"] for r in chunk if r["shard"] == s]
        if len(ch) > 1:
            out.append(f"shard {s}: período medio entre chunks {(ch[-1] - ch[0]) / (len(ch) - 1):.6f} s "
                       f"({len(ch)} chunks)")
        sr = [r for r in rows if r["shard"] == s and r["t_ready_unix"] != ""]
        if sr:
            dur = sorted(r["t_send_end_unix"] - r["t_ready_unix"] for r in sr)
            out.append(f"shard {s}: duración del envío (listo -> fin) p50 {dur[len(dur) // 2] * 1e3:.1f} ms, "
                       f"máx {dur[-1] * 1e3:.1f} ms")
        if has_obj:
            sr = [r for r in rows if r["shard"] == s and r["t_ready_unix"] != ""]
            late = sorted(r["t_ready_unix"] - r["t_obj_unix"] for r in sr)
            end = sorted(r["t_send_end_unix"] - r["t_obj_unix"] for r in rows if r["shard"] == s)
            if late:
                out.append(f"shard {s}: atraso al quedar listo (listo - t_obj) p50 {late[len(late) // 2] * 1e3:.2f} ms, "
                           f"máx {late[-1] * 1e3:.2f} ms, > 10 ms: {sum(x > 0.010 for x in late)}")
            if end:
                out.append(f"shard {s}: fin del envío - t_obj p50 {end[len(end) // 2] * 1e3:.1f} ms, "
                           f"máx {end[-1] * 1e3:.1f} ms")
    return "\n".join(out)
