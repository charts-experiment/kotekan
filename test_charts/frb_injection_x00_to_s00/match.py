"""Matches an injection run (injections.csv) with pirate's detections and summarizes recall, recovered S/N, DM
and time, false positives and latency.

A detection matches an injection on the same beam when its fpga time lies within the injected sweep
(arrival at the top of the band - TOL_S, arrival at the bottom + TOL_S). Levels:
  grouper  all_events.log (all grouped events with S/N above the grouper threshold)
  sifter   sifter_events.csv (events that reached the sifter; p_frb when FETCH classified them)
  flag     baseband_flags.csv

    ~/venv-frb/bin/python match.py <kotekan run dir> <pirate run dir copied from ms-s00>
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from common import RFI_BEAMS, SEQ_PER_SAMPLE, TSAMP_S

TOL_S = 2.0
EV = re.compile(r"beam_id=(\d+), dm=([\d.]+), fpga_timestamp=(\d+), width=([\d.]+) ms.*snr=([\d.]+)")


def grouper_events(path):
    out = []
    for line in open(path):
        m = EV.search(line)
        if m:
            out.append({"beam": int(m[1]), "dm": float(m[2]), "fpga": int(m[3]), "width_ms": float(m[4]),
                        "snr": float(m[5])})
    return out


def csv_events(path):
    if not path.exists():
        return []
    return [{"beam": int(r["beam"]), "dm": float(r["dm"]), "fpga": int(r["fpga"]), "snr": float(r["snr"]),
             "p_frb": r.get("p_frb", ""), "latency_s": r.get("latency_s", ""), "flag": r.get("flag", "")}
            for r in csv.DictReader(open(path))]


def best_match(inj, events, used):
    lo = int(inj["top_seq"]) - TOL_S / TSAMP_S * SEQ_PER_SAMPLE
    hi = int(inj["bottom_seq"]) + TOL_S / TSAMP_S * SEQ_PER_SAMPLE
    cands = [i for i, e in enumerate(events) if e["beam"] == int(inj["beam"]) and lo <= e["fpga"] <= hi]
    for i in cands:
        used.add(i)
    return max((events[i] for i in cands), key=lambda e: e["snr"], default=None)


def main():
    krun, prun = Path(sys.argv[1]), Path(sys.argv[2])
    info = yaml.safe_load(open(krun / "run_info.yaml"))
    inj = list(csv.DictReader(open(krun / "injections.csv"))) if (krun / "injections.csv").exists() else []
    levels = {"grouper": grouper_events(prun / "all_events.log"),
              "sifter": csv_events(prun / "sifter_events.csv"),
              "flag": csv_events(prun / "baseband_flags.csv")}
    used = {k: set() for k in levels}
    rows = []
    for r in inj:
        row = dict(r)
        for k, ev in levels.items():
            e = best_match(r, ev, used[k])
            row[f"{k}_found"] = int(e is not None)
            row[f"{k}_snr"] = e["snr"] if e else ""
            row[f"{k}_dm"] = e["dm"] if e else ""
            row[f"{k}_dt_top_s"] = (e["fpga"] - int(r["top_seq"])) / SEQ_PER_SAMPLE * TSAMP_S if e else ""
            row[f"{k}_dt_bottom_s"] = (e["fpga"] - int(r["bottom_seq"])) / SEQ_PER_SAMPLE * TSAMP_S if e else ""
            if k != "grouper":
                row[f"{k}_p_frb"] = e["p_frb"] if e else ""
                row[f"{k}_latency_s"] = e["latency_s"] if e else ""
        rows.append(row)
    if rows:
        with open(krun / "matches.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    seq0, seq1 = info["first_seq"], info["last_seq"]
    dur_h = (seq1 - seq0) / SEQ_PER_SAMPLE * TSAMP_S / 3600
    summ = {"run": krun.name, "pirate_run": prun.name, "injections": len(rows), "duration_min": dur_h * 60}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["set"], r["in_dm_range"])].append(r)
    summ["recall"] = {f"{s} in_range={ir}": {k: f"{sum(int(r[f'{k}_found']) for r in g)}/{len(g)}" for k in levels}
                      for (s, ir), g in sorted(groups.items())}
    found = [r for r in rows if r["grouper_found"] == 1]
    if found:
        dm_err = np.array([float(r["grouper_dm"]) - float(r["sweep_dm"]) for r in found])
        summ["dm_error_p50_abs"] = float(np.median(np.abs(dm_err)))
        summ["dt_top_s_p50"] = float(np.median([float(r["grouper_dt_top_s"]) for r in found]))
        summ["dt_bottom_s_p50"] = float(np.median([float(r["grouper_dt_bottom_s"]) for r in found]))
        ab = [r for r in found if r["set"] in ("A", "B") and r["snr_expected"] not in ("", "nan")]
        if ab:
            ratio = np.array([float(r["grouper_snr"]) / float(r["snr_expected"]) for r in ab
                              if float(r["snr_expected"]) > 0])
            summ["snr_recovered_over_expected_p50"] = float(np.median(ratio))
    for k, ev in levels.items():
        fp = [e for i, e in enumerate(ev) if i not in used[k] and seq0 <= e["fpga"] <= seq1 + 10**8]
        fp_rfi = [e for e in fp if e["beam"] in RFI_BEAMS]
        summ[f"false_positives_{k}"] = {"total": len(fp), "in_rfi_beams": len(fp_rfi),
                                        "per_hour": len(fp) / dur_h if dur_h else None,
                                        "snr_max": max((e["snr"] for e in fp), default=None)}
    lat = [float(r["flag_latency_s"]) for r in rows if r.get("flag_latency_s")]
    if lat:
        summ["flag_latency_s_p50_max"] = [float(np.median(lat)), max(lat)]
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(krun / "match_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
