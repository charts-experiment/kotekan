#!/usr/bin/env python3
"""MANUAL hardware procedure & verifier for AC12 (ms-x00):
per-channel dispersed windows equal slices of a rectangular spectrum dump.

Run without --e1-dir/--e2-dir to print the manual runbook for ms-x00.
Run with --e1-dir <E1> --e2-dir <E2> [--metrics-start <f> --metrics-end <f>] after
stopping kotekan to verify byte-for-byte identity across all 672 channels and 0 lost packets.
"""

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

try:
    import numpy as np
except ModuleNotFoundError as exc:
    sys.stderr.write(
        f"error: {exc}. Run with ~/charts-utils/.venv/bin/python (needs numpy and charts_constants).\n"
    )
    sys.exit(2)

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
LOST_PKT_RE = re.compile(
    r'^kotekan_dpdk_rx_lost_packets_total\{([^}]*)\}\s+([0-9.eE+-]+)(?:\s+\d+)?\s*$'
)


def normative_window(q, dm, dm_error, ref_freq_mhz, toa_spectrum, toa_error_s, width_s, pad_s, R):
    f = FREQ_START_MHZ + q * FREQ_STEP_MHZ
    b = abs(FREQ_STEP_MHZ) / 2.0
    dms = (max(0.0, dm - dm_error), dm + dm_error)
    delays = [
        K_DM * d * (1.0 / (ff * ff) - 1.0 / (ref_freq_mhz * ref_freq_mhz))
        for ff in (f - b, f + b)
        for d in dms
    ]
    lo, hi = min(delays), max(delays)
    start_q = toa_spectrum + math.floor(R * (lo - toa_error_s - pad_s))
    end_q = toa_spectrum + math.ceil(R * (hi + width_s + toa_error_s + pad_s))
    return f, start_q, end_q


def load_raw_channels(event_dir: Path, n_streams_expected=2, chunk_spectra_override=None):
    raw_files = sorted(
        (int(p.stem.split("_")[-1]), p) for p in event_dir.glob("baseband_*_*.data")
    )
    if len(raw_files) != n_streams_expected:
        raise RuntimeError(
            f"{event_dir}: expected {n_streams_expected} raw .data files, found {len(raw_files)}"
        )
    local_nf = N_FREQ // len(raw_files)
    channels = {}
    first_seq_by_stream = {}
    for stream_f0, path in raw_files:
        size = path.stat().st_size
        with path.open("rb") as fh:
            first_meta = METADATA_STRUCT.unpack(fh.read(METADATA_SIZE))
            event_start = first_meta[2]
            event_end = first_meta[3]
            L = event_end - event_start
            valid0 = first_meta[9]
            n_ant = first_meta[11]
            if chunk_spectra_override is not None:
                chunk_spectra = int(chunk_spectra_override)
            elif valid0 < L:
                chunk_spectra = valid0
            else:
                chunk_spectra = (size - METADATA_SIZE) // (local_nf * n_ant)
            record_bytes = METADATA_SIZE + chunk_spectra * local_nf * n_ant
            if size % record_bytes != 0:
                raise RuntimeError(f"{path}: size {size} not a multiple of record_bytes {record_bytes}")
            n_chunks = size // record_bytes
            fh.seek(0)
            parts = []
            for _ in range(n_chunks):
                meta = METADATA_STRUCT.unpack(fh.read(METADATA_SIZE))
                valid = meta[9]
                arr = np.frombuffer(fh.read(chunk_spectra * local_nf * n_ant), dtype=np.uint8)
                parts.append(arr.reshape(chunk_spectra, local_nf, n_ant)[:valid])
        full = np.concatenate(parts, axis=0)  # [time, local_freq, ant]
        first_seq_by_stream[stream_f0] = first_meta[8]
        for lf in range(local_nf):
            channels[stream_f0 + lf] = full[:, lf, :]
    return channels, first_seq_by_stream


def parse_lost_packets(path: Path):
    counts = {}
    for line in path.read_text().splitlines():
        m = LOST_PKT_RE.match(line.strip())
        if m:
            counts[m.group(1)] = float(m.group(2))
    return counts


def print_manual_checklist():
    sweep_s = K_DM * 10.0 * (1.0 / (FREQ_START_MHZ ** 2) - 1.0 / (F_TOP_MHZ ** 2))
    print("[MANUAL — hardware on ms-x00] AC12: dispersed windows vs rectangular spectrum dump")
    print(f"Constants from charts_constants: f(0)={FREQ_START_MHZ} MHz, f({N_FREQ-1})={F_TOP_MHZ:.3f} MHz, "
          f"R={SPECTRA_PER_SECOND} spec/s, K_DM={K_DM}")
    print(f"Expected DM=10 sweep across band: {sweep_s:.4f} s (lies inside 1.0 s E1 dump)")
    print()
    print("Procedure (with user OK to run the T1b config on ms-x00):")
    print("  1. Wait until retained history holds 34.4 s (check GET http://localhost:12048/charts/baseband).")
    print("  2. Snapshot Prometheus metrics before E1:")
    print("       curl -s http://localhost:12048/metrics > /tmp/ac12_metrics_start.txt")
    print("  3. Pick S inside retained history with >= 1.2 s after S, and trigger E1 (spectrum, 1.0 s):")
    print("       python3 charts/trigger_baseband.py --mode spectrum --event-id 1201 \\")
    print("         --start-spectrum <S> --duration 1.0 --wait")
    print(f"  4. Trigger E2 (dispersed, DM=10, ref={F_TOP_MHZ:.3f}, toa=S+{int(SPECTRA_PER_SECOND * 0.1)}, width=0.05):")
    print("       python3 charts/trigger_baseband.py --mode dispersed --event-id 1202 \\")
    print(f"         --dm 10 --ref-freq-mhz {F_TOP_MHZ:.6f} --toa-spectrum <S+{int(SPECTRA_PER_SECOND * 0.1)}> \\")
    print("         --width 0.05 --wait")
    print("  5. Snapshot Prometheus metrics after E2 finishes, then stop kotekan:")
    print("       curl -s http://localhost:12048/metrics > /tmp/ac12_metrics_end.txt")
    print("  6. Run verifier:")
    print("       ~/charts-utils/.venv/bin/python charts/tests/check_hw_ac12_dispersed_vs_spectrum.py \\")
    print("         --e1-dir <path>/baseband_raw_1201 --e2-dir <path>/baseband_raw_1202 \\")
    print("         --metrics-start /tmp/ac12_metrics_start.txt --metrics-end /tmp/ac12_metrics_end.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-dir", type=Path, help="Event directory for rectangular spectrum dump E1")
    parser.add_argument("--e2-dir", type=Path, help="Event directory for dispersed dump E2")
    parser.add_argument("--metrics-start", type=Path, help="Prometheus /metrics snapshot before E1")
    parser.add_argument("--metrics-end", type=Path, help="Prometheus /metrics snapshot after E2")
    args = parser.parse_args()

    if not args.e1_dir or not args.e2_dir:
        print_manual_checklist()
        return 0

    failures = []
    desc = json.loads((args.e2_dir / "dispersion.json").read_text())
    e1_ch, e1_seq = load_raw_channels(args.e1_dir)
    e2_ch, _ = load_raw_channels(
        args.e2_dir, chunk_spectra_override=desc.get("output_spectra_per_frame")
    )

    S = min(e1_seq.values())
    L = int(desc["capture_spectra"])
    R = float(desc["spectra_per_second"])

    if len(desc["channels"]) != N_FREQ:
        failures.append(f"dispersion.json has {len(desc['channels'])} channels, expected {N_FREQ}")

    ch_map = {ch["freq_id"]: ch for ch in desc["channels"]}
    mismatched_normative = 0
    mismatched_bytes = 0
    for q in range(N_FREQ):
        f_exp, start_exp, _ = normative_window(
            q,
            desc["dm"],
            desc.get("dm_error", 0.0),
            desc["ref_freq_mhz"],
            desc["toa_spectrum"],
            desc.get("toa_error_s", 0.0),
            desc["width_s"],
            desc.get("pad_s", 0.0),
            R,
        )
        if q not in ch_map or ch_map[q]["start_spectrum"] != start_exp or not math.isclose(
            ch_map[q]["freq_mhz"], f_exp, rel_tol=1e-6
        ):
            mismatched_normative += 1
        start_q = ch_map[q]["start_spectrum"]
        off = start_q - S
        e1_slice = e1_ch[q][off : off + L, :]
        if e1_slice.shape != e2_ch[q].shape or not np.array_equal(e2_ch[q], e1_slice):
            mismatched_bytes += 1

    if mismatched_normative:
        failures.append(f"{mismatched_normative}/{N_FREQ} channels disagreed with normative Definitions")
        print(f"FAIL normative_windows: {mismatched_normative} mismatches")
    else:
        print(f"PASS normative_windows: all {N_FREQ} channels match Definitions")

    if mismatched_bytes:
        failures.append(f"{mismatched_bytes}/{N_FREQ} channels did not match E1 slice byte-for-byte")
        print(f"FAIL byte_identity: {mismatched_bytes} channels mismatched")
    else:
        print(f"PASS byte_identity: all {N_FREQ} channels byte-identical to E1 slices")

    if args.metrics_start and args.metrics_end:
        m0 = parse_lost_packets(args.metrics_start)
        m1 = parse_lost_packets(args.metrics_end)
        if len(m1) < 2:
            failures.append(f"expected >= 2 DPDK ports in metrics, found {len(m1)}")
            print(f"FAIL lost_packets: found ports {sorted(m1)}")
        else:
            deltas = {k: m1[k] - m0.get(k, 0.0) for k in m1}
            if any(v != 0.0 for v in deltas.values()):
                failures.append(f"non-zero lost packets: {deltas}")
                print(f"FAIL lost_packets: {deltas}")
            else:
                print(f"PASS lost_packets: 0 lost packets across all ports ({len(deltas)} ports)")
    else:
        print("WARN lost_packets: --metrics-start/--metrics-end not supplied; verify 0 lost packets manually")

    if failures:
        print("\nAC12 FAIL:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nAC12 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
