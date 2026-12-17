"""Injection schedule: random order, random gaps, random free beam. File sample 0 of each FRB is placed at the
start of minichunk `start_mc`; the truth is given in seq (exact) and refined to UTC by the run.

    ~/venv-frb/bin/python schedule.py selection.csv schedule.csv [--gap-mean-s 11] [--gap-min-s 3]
"""

import argparse
import math

import numpy as np

from common import M0, MC, MC_S, NB, RFI_BEAMS, SEQ_PER_SAMPLE, TSAMP_S, read_csv, write_csv

LEAD_S = 60.0      # noise before the first arrival (pirate start-up, quantizer warm-up downstream)
TAIL_S = 30.0      # noise after the last injection ends
GUARD_MC = 8       # minichunks a beam stays free after an injection ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("out")
    ap.add_argument("--gap-mean-s", type=float, default=12.0)
    ap.add_argument("--gap-min-s", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    sel = read_csv(a.selection)
    order = rng.permutation(len(sel))
    busy = {b: [] for b in range(NB) if b not in RFI_BEAMS}     # beam -> [(start, end + guard)]
    top_target = (M0 * MC_S + LEAD_S) / TSAMP_S             # arrival of the next FRB, in samples
    rows, end_mc = [], 0
    for k, j in enumerate(order):
        s = sel[j]
        if k:
            top_target = rows[-1]["top_sample"] + max(a.gap_min_s, rng.exponential(a.gap_mean_s)) / TSAMP_S
        # file sample 0 at a minichunk start, arrival at or just after the target
        start = math.ceil((top_target - float(s["t_top_s"]) / TSAMP_S) / MC)
        start = max(start, M0 + math.ceil(LEAD_S / MC_S / 2))
        n_mc = math.ceil(int(s["nsamp"]) / MC)
        span = (start - GUARD_MC, start + n_mc + GUARD_MC)
        candidates = [b for b, iv in busy.items() if all(e <= span[0] or st >= span[1] for st, e in iv)]
        beam = int(rng.choice(candidates))
        busy[beam].append(span)
        s0 = start * MC                                    # global sample of file sample 0
        top = s0 + float(s["t_top_s"]) / TSAMP_S           # arrival at 501.4453 MHz, in samples
        rows.append({
            "inj": k, "name": s["name"], "set": s["set"], "beam": beam,
            "start_mc": start, "n_mc": n_mc, "start_seq": s0 * SEQ_PER_SAMPLE,
            "top_sample": round(top, 3), "top_seq": round(top * SEQ_PER_SAMPLE),
            "bottom_seq": round((top + float(s["sweep_s"]) / TSAMP_S) * SEQ_PER_SAMPLE),
            "dm": s["dm"], "sweep_dm": s["sweep_dm"], "in_dm_range": s["in_dm_range"],
            "width_ms": s["width_ms"], "snr_expected": s["snr_expected"], "edge": s["edge"],
            "fil": s["name"] + ".fil",
        })
        end_mc = max(end_mc, start + n_mc)
    tops = sorted(r["top_sample"] for r in rows)
    print(f"min gap between arrivals {min(np.diff(tops)) * TSAMP_S:.1f} s, first arrival "
          f"{(tops[0] - M0 * MC) * TSAMP_S:.1f} s after the first minichunk")
    n_frames = end_mc + math.ceil(TAIL_S / MC_S) - M0
    write_csv(a.out, rows)
    print(f"{len(rows)} injections, last starts at minichunk {start}, run {n_frames} minichunks "
          f"= {n_frames * MC_S / 60:.1f} min; max concurrent beams "
          f"{max(sum(r['start_mc'] <= m < r['start_mc'] + r['n_mc'] for r in rows) for m in range(M0, end_mc))}")
    with open(a.out + ".nframes", "w") as f:
        f.write(f"{n_frames}\n")


if __name__ == "__main__":
    main()
