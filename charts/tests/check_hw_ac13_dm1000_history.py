#!/usr/bin/env python3
"""MANUAL hardware procedure & verifier for AC13 (ms-x00):
DM 1000 window extracted from the oldest history, repeated 5 times, 10 min apart.

Run without --event-dirs to print the manual runbook (and optional --now-spectrum to compute
exact toa_spectrum so channel 0 arrives 2 s before trigger time).
Run with --event-dirs <dir1> ... <dir5> --log <kotekan.log> [--metrics-start <f> --metrics-end <f>]
to check all AC13 criteria and print PASS or FAIL.
"""

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

try:
    import charts_constants as cc
except ModuleNotFoundError:
    fallback = Path.home() / "charts-constants"
    if fallback.is_dir():
        sys.path.insert(0, str(fallback))
        import charts_constants as cc
    else:
        raise


METADATA_STRUCT = struct.Struct("<QQQQQdddqqQii")
METADATA_SIZE = METADATA_STRUCT.size
K_DM = float(cc.K_DM.value)
FREQ_START_MHZ = float(cc.CHAIN_BANDS[0][0])
FREQ_STEP_MHZ = float(cc.CHARTS_CHANNEL_WIDTH_MHZ)
N_FREQ = int(cc.CHARTS_N_FREQ)
SPECTRA_PER_SECOND = round(1.0 / float(cc.DELTA_TIME))
F_TOP_MHZ = FREQ_START_MHZ + (N_FREQ - 1) * FREQ_STEP_MHZ

DM = 1000.0
DM_ERROR = 1.6
WIDTH_S = 0.1
TOA_ERROR_S = 0.016
PAD_S = 0.05
LOST_PKT_RE = re.compile(
    r'^kotekan_dpdk_rx_lost_packets_total\{([^}]*)\}\s+([0-9.eE+-]+)(?:\s+\d+)?\s*$'
)


def normative_plan(toa_spectrum, R=SPECTRA_PER_SECOND):
    b = abs(FREQ_STEP_MHZ) / 2.0
    dms = (max(0.0, DM - DM_ERROR), DM + DM_ERROR)
    channels = []
    for q in range(N_FREQ):
        f = FREQ_START_MHZ + q * FREQ_STEP_MHZ
        delays = [
            K_DM * d * (1.0 / (ff * ff) - 1.0 / (F_TOP_MHZ * F_TOP_MHZ))
            for ff in (f - b, f + b)
            for d in dms
        ]
        lo, hi = min(delays), max(delays)
        start_q = toa_spectrum + math.floor(R * (lo - TOA_ERROR_S - PAD_S))
        end_q = toa_spectrum + math.ceil(R * (hi + WIDTH_S + TOA_ERROR_S + PAD_S))
        channels.append((q, f, start_q, end_q))
    L = max(e - s for _, _, s, e in channels)
    return channels, L


def compute_toa_for_lowest_channel_lag(now_spectrum, lag_s=2.0, R=SPECTRA_PER_SECOND):
    delay_q0 = K_DM * DM * (1.0 / (FREQ_START_MHZ ** 2) - 1.0 / (F_TOP_MHZ ** 2))
    return now_spectrum - round(R * (lag_s + delay_q0))


def parse_lost_packets(path: Path):
    counts = {}
    for line in path.read_text().splitlines():
        m = LOST_PKT_RE.match(line.strip())
        if m:
            counts[m.group(1)] = float(m.group(2))
    return counts


def print_manual_checklist(now_spectrum=None):
    delay_q0 = K_DM * DM * (1.0 / (FREQ_START_MHZ ** 2) - 1.0 / (F_TOP_MHZ ** 2))
    print("[MANUAL — hardware on ms-x00] AC13: DM 1000 window from oldest history (5x, 10 min apart)")
    print(f"Constants from charts_constants: f(0)={FREQ_START_MHZ} MHz, f({N_FREQ-1})={F_TOP_MHZ:.3f} MHz, "
          f"R={SPECTRA_PER_SECOND} spec/s, K_DM={K_DM}")
    print(f"DM={DM} sweep f({N_FREQ-1}) -> f(0): {delay_q0:.4f} s")
    if now_spectrum is not None:
        toa = compute_toa_for_lowest_channel_lag(now_spectrum)
        chs, L = normative_plan(toa)
        print(f"For now_spectrum={now_spectrum}: toa_spectrum={toa}, L={L} ({L / SPECTRA_PER_SECOND:.4f} s), "
              f"start_q({N_FREQ-1})={chs[-1][2]}, start_q(0)={chs[0][2]}")
    print()
    print("Procedure (with user OK to run T1b config on ms-x00):")
    print("  1. Snapshot /metrics before the first trigger:")
    print("       curl -s http://localhost:12048/metrics > /tmp/ac13_metrics_start.txt")
    print("  2. Repeat 5 times, 10 minutes apart (once 34.4 s history is full):")
    print("     a) Read current end_spectrum from GET http://localhost:12048/charts/baseband.")
    print("     b) Compute toa_spectrum so f(0) arrives 2 s before trigger time:")
    print("          ~/charts-utils/.venv/bin/python charts/tests/check_hw_ac13_dm1000_history.py --now-spectrum <end_spectrum>")
    print("     c) Trigger and wait:")
    print("          python3 charts/trigger_baseband.py --mode dispersed --event-id <1301..1305> \\")
    print(f"            --dm {DM} --dm-error {DM_ERROR} --ref-freq-mhz {F_TOP_MHZ:.6f} \\")
    print(f"            --toa-spectrum <toa> --toa-error {TOA_ERROR_S} --width {WIDTH_S} --pad {PAD_S} --wait")
    print("  3. Snapshot /metrics at end of the 5-trigger run:")
    print("       curl -s http://localhost:12048/metrics > /tmp/ac13_metrics_end.txt")
    print("  4. Run verifier:")
    print("       ~/charts-utils/.venv/bin/python charts/tests/check_hw_ac13_dm1000_history.py \\")
    print("         --event-dirs <dir1> <dir2> <dir3> <dir4> <dir5> \\")
    print("         --log <kotekan.log> --metrics-start /tmp/ac13_metrics_start.txt \\")
    print("         --metrics-end /tmp/ac13_metrics_end.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now-spectrum", type=int, help="Compute toa_spectrum for current frontier")
    parser.add_argument("--event-dirs", type=Path, nargs="+", help="5 captured baseband_raw_<id> directories")
    parser.add_argument("--log", type=Path, help="Kotekan log file to check trigger-to-staged extraction times")
    parser.add_argument("--output-spectra-per-frame", type=int, default=15360)
    parser.add_argument("--metrics-start", type=Path)
    parser.add_argument("--metrics-end", type=Path)
    args = parser.parse_args()

    if not args.event_dirs:
        print_manual_checklist(args.now_spectrum)
        return 0

    failures = []
    if len(args.event_dirs) != 5:
        failures.append(f"expected 5 event directories, got {len(args.event_dirs)}")

    for event_dir in args.event_dirs:
        desc_path = event_dir / "dispersion.json"
        if not desc_path.is_file():
            failures.append(f"{event_dir}: missing dispersion.json")
            continue
        desc = json.loads(desc_path.read_text())
        R = float(desc["spectra_per_second"])
        expected_chs, expected_L = normative_plan(int(desc["toa_spectrum"]), R)

        if len(desc["channels"]) != N_FREQ:
            failures.append(f"{event_dir}: expected {N_FREQ} channels, got {len(desc['channels'])}")
            continue
        if int(desc["capture_spectra"]) != expected_L:
            failures.append(
                f"{event_dir}: capture_spectra={desc['capture_spectra']}, expected {expected_L}"
            )

        bad_chs = sum(
            1
            for got, (q, f_exp, s_exp, _) in zip(desc["channels"], expected_chs)
            if got["freq_id"] != q
            or got["start_spectrum"] != s_exp
            or not math.isclose(got["freq_mhz"], f_exp, rel_tol=1e-6)
        )
        if bad_chs:
            failures.append(f"{event_dir}: {bad_chs}/{N_FREQ} channels disagreed with Definitions")
            print(f"FAIL {event_dir.name}: {bad_chs} channel window mismatches")
        else:
            print(
                f"PASS {event_dir.name}: {N_FREQ} channels match Definitions, "
                f"span {expected_chs[-1][2]}..{expected_chs[0][2]}, L={expected_L}"
            )

        raw_files = sorted(event_dir.glob("baseband_*_*.data"))
        if len(raw_files) != 2:
            failures.append(f"{event_dir}: expected 2 stream files, found {len(raw_files)}")
        else:
            output_spf = int(desc.get("output_spectra_per_frame", args.output_spectra_per_frame))
            expected_chunks = math.ceil(expected_L / output_spf)
            for rf in raw_files:
                with rf.open("rb") as fh:
                    meta0 = METADATA_STRUCT.unpack(fh.read(METADATA_SIZE))
                n_ant = meta0[11]
                chunk_bytes = METADATA_SIZE + output_spf * (N_FREQ // 2) * n_ant
                expected_size = expected_chunks * chunk_bytes
                actual_size = rf.stat().st_size
                if actual_size != expected_size:
                    failures.append(
                        f"{rf.name}: size {actual_size} != expected {expected_size} "
                        f"({expected_chunks} chunks x {chunk_bytes} B)"
                    )

    if args.log:
        log_text = args.log.read_text(errors="replace")
        # Look for lines reporting staged / extraction duration in seconds or ms.
        times_s = []
        for line in log_text.splitlines():
            if "staged" in line.lower() or "extract" in line.lower():
                m_s = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", line)
                if m_s:
                    val = float(m_s.group(1))
                    if m_s.group(2) == "ms":
                        val /= 1000.0
                    times_s.append((val, line.strip()))
        if not times_s:
            print("WARN extraction_time: could not parse extraction duration from log; inspect manually")
        else:
            over = [(t, ln) for t, ln in times_s if t >= 2.0]
            if over:
                failures.append(f"extraction time >= 2.0 s: {over}")
                print(f"FAIL extraction_time: {len(over)} event(s) >= 2.0 s")
            else:
                print(f"PASS extraction_time: max {max(t for t, _ in times_s):.3f} s (< 2.0 s)")
    else:
        print("WARN extraction_time: --log not provided; verify trigger-to-staged < 2 s manually")

    if args.metrics_start and args.metrics_end:
        m0 = parse_lost_packets(args.metrics_start)
        m1 = parse_lost_packets(args.metrics_end)
        deltas = {k: m1[k] - m0.get(k, 0.0) for k in m1}
        if len(deltas) < 2 or any(v != 0.0 for v in deltas.values()):
            failures.append(f"lost packets check failed: {deltas}")
            print(f"FAIL lost_packets: {deltas}")
        else:
            print(f"PASS lost_packets: 0 lost packets across all ports ({len(deltas)} ports)")
    else:
        print("WARN lost_packets: --metrics-start/--metrics-end not provided; verify 0 lost packets manually")

    if failures:
        print("\nAC13 FAIL:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nAC13 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
