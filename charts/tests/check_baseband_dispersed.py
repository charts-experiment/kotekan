#!/usr/bin/env python3
"""AC11 black-box test for charts/scripts/baseband_dispersed.py.

Verifies merging dispersed baseband event directories across nodes:
- Merged complex64 array data[freq, time, antenna] equals the combined single-node dump
  and matches CHARTS 4+4-bit signed two's-complement decoding (real=high nibble, imag=low nibble).
- freq_id, freq_mhz, start_spectrum, dm, ref_freq_mhz, toa_spectrum match dispersion.json,
  with frequencies sorted by freq_id regardless of CLI directory order.
- When nodes have different capture lengths L, merged arrays cover the shorter L.
- Exits non-zero when two directories share a freq_id or have different event_ids.
- Also exercises real C++ AC6 dumps when the boost test binary is available.
"""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ModuleNotFoundError as exc:
    sys.stderr.write(
        f"error: {exc}. Run with an environment that has numpy and charts_constants "
        "(e.g. ~/charts-utils/.venv/bin/python).\n"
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


REPO_ROOT = Path(__file__).resolve().parents[2]
READER_SCRIPT = REPO_ROOT / "charts" / "scripts" / "baseband_dispersed.py"
METADATA_STRUCT = struct.Struct("<QQQQQdddqqQii")
METADATA_SIZE = METADATA_STRUCT.size  # 96 bytes
K_DM = float(cc.K_DM.value)


def decode_4bit_complex(u8: np.ndarray) -> np.ndarray:
    """Decode CHARTS packed 4+4-bit bytes (real=high nibble, imag=low nibble, 4-bit two's complement)."""
    real = (u8 >> 4).astype(np.int8)
    imag = (u8 & 0x0F).astype(np.int8)
    real[real >= 8] -= 16
    imag[imag >= 8] -= 16
    return (real.astype(np.float32) + 1j * imag.astype(np.float32)).astype(np.complex64)


def compute_normative_plan(
    freq_ids,
    freqs_per_stream,
    freq_start_mhz,
    freq_step_mhz,
    dm,
    dm_error,
    ref_freq_mhz,
    toa_spectrum,
    toa_error_s,
    width_s,
    pad_s,
    spectra_per_second,
):
    half = abs(freq_step_mhz) / 2.0
    dms = (max(0.0, dm - dm_error), dm + dm_error)
    channels = []
    for base_id in freq_ids:
        for k in range(freqs_per_stream):
            q = base_id + k
            f = freq_start_mhz + q * freq_step_mhz
            delays = [
                K_DM * d * (1.0 / (ff * ff) - 1.0 / (ref_freq_mhz * ref_freq_mhz))
                for ff in (f - half, f + half)
                for d in dms
            ]
            lo, hi = min(delays), max(delays)
            start_q = toa_spectrum + math.floor(spectra_per_second * (lo - toa_error_s - pad_s))
            end_q = toa_spectrum + math.ceil(
                spectra_per_second * (hi + width_s + toa_error_s + pad_s)
            )
            channels.append(
                {
                    "freq_id": q,
                    "freq_mhz": f,
                    "start_spectrum": start_q,
                    "end_spectrum": end_q,
                }
            )
    channels.sort(key=lambda ch: ch["freq_id"])
    L = max(ch["end_spectrum"] - ch["start_spectrum"] for ch in channels)
    min_start = min(ch["start_spectrum"] for ch in channels)
    return channels, L, min_start


def write_synthetic_event_dir(
    out_dir: Path,
    event_id: int,
    stream_freq_ids,
    freqs_per_stream: int,
    selected_antennas,
    chunk_spectra: int,
    raw_by_freq: dict,
    channels,
    capture_spectra: int,
    min_start: int,
    params: dict,
    include_output_spectra_per_frame: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ant = len(selected_antennas)
    ch_map = {ch["freq_id"]: ch for ch in channels}

    (out_dir / "antenna_selection.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "event_id": event_id,
                "selected_antennas": list(selected_antennas),
                "index_convention": "charts_logical",
            },
            indent=2,
        )
    )
    dispersion_doc = {
        "event_id": event_id,
        "mode": "dispersed",
        "dm": params["dm"],
        "dm_error": params["dm_error"],
        "ref_freq_mhz": params["ref_freq_mhz"],
        "toa_spectrum": params["toa_spectrum"],
        "toa_error_s": params["toa_error_s"],
        "width_s": params["width_s"],
        "pad_s": params["pad_s"],
        "capture_spectra": capture_spectra,
        "spectra_per_second": params["spectra_per_second"],
        "k_dm": K_DM,
        "channels": [
            {
                "freq_id": ch["freq_id"],
                "freq_mhz": ch["freq_mhz"],
                "start_spectrum": ch["start_spectrum"],
            }
            for ch in channels
        ],
    }
    if include_output_spectra_per_frame:
        dispersion_doc["output_spectra_per_frame"] = chunk_spectra
    (out_dir / "dispersion.json").write_text(json.dumps(dispersion_doc, indent=2))

    us_per_spectrum = round(1e6 / params["spectra_per_second"])
    base_time0_us = 1_700_000_000_000_000
    n_chunks = (capture_spectra + chunk_spectra - 1) // chunk_spectra
    for base_q in stream_freq_ids:
        raw_path = out_dir / f"baseband_{event_id}_{base_q}.data"
        base_start = ch_map[base_q]["start_spectrum"]
        with raw_path.open("wb") as fh:
            for k in range(n_chunks):
                valid = min(chunk_spectra, capture_spectra - k * chunk_spectra)
                frame_seq = base_start + k * chunk_spectra
                meta = METADATA_STRUCT.pack(
                    event_id,
                    base_q,
                    min_start,
                    min_start + capture_spectra,
                    base_time0_us + frame_seq * us_per_spectrum,
                    0.0,
                    0.0,
                    0.0,
                    frame_seq,
                    valid,
                    0,
                    n_ant,
                    0,
                )
                payload = np.zeros((chunk_spectra, freqs_per_stream, n_ant), dtype=np.uint8)
                for lf in range(freqs_per_stream):
                    q = base_q + lf
                    ch_start = ch_map[q]["start_spectrum"]
                    t0 = ch_start + k * chunk_spectra
                    payload[:valid, lf, :] = raw_by_freq[q][t0 : t0 + valid, :]
                fh.write(meta)
                fh.write(payload.tobytes())


def run_reader(dirs, out_path):
    cmd = [sys.executable, str(READER_SCRIPT)] + [str(d) for d in dirs] + ["--out", str(out_path)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


def read_raw_event_for_reference(event_dir: Path):
    """Independent raw reader using dispersion.json + 96-byte BasebandMetadata."""
    desc = json.loads((event_dir / "dispersion.json").read_text())
    event_id = desc["event_id"]
    L = desc["capture_spectra"]
    channels = sorted(desc["channels"], key=lambda ch: ch["freq_id"])
    raw_files = sorted(
        (int(p.stem.split("_")[-1]), p) for p in event_dir.glob(f"baseband_{event_id}_*.data")
    )
    assert raw_files, f"no raw .data files in {event_dir}"

    by_freq = {}
    for idx, (stream_f0, path) in enumerate(raw_files):
        next_f0 = raw_files[idx + 1][0] if idx + 1 < len(raw_files) else None
        stream_chs = [
            ch["freq_id"]
            for ch in channels
            if ch["freq_id"] >= stream_f0 and (next_f0 is None or ch["freq_id"] < next_f0)
        ]
        local_nf = len(stream_chs)
        size = path.stat().st_size
        with path.open("rb") as fh:
            first_meta = METADATA_STRUCT.unpack(fh.read(METADATA_SIZE))
            valid0 = first_meta[9]
            n_ant = first_meta[11]
            if "output_spectra_per_frame" in desc:
                chunk_spectra = int(desc["output_spectra_per_frame"])
            elif valid0 < L:
                chunk_spectra = valid0
            else:
                chunk_spectra = (size - METADATA_SIZE) // (local_nf * n_ant)
            record_bytes = METADATA_SIZE + chunk_spectra * local_nf * n_ant
            assert size % record_bytes == 0
            n_chunks = size // record_bytes
            fh.seek(0)
            parts = []
            for _ in range(n_chunks):
                meta = METADATA_STRUCT.unpack(fh.read(METADATA_SIZE))
                valid = meta[9]
                arr = np.frombuffer(fh.read(chunk_spectra * local_nf * n_ant), dtype=np.uint8)
                arr = arr.reshape(chunk_spectra, local_nf, n_ant)[:valid]
                parts.append(arr)
        full = np.concatenate(parts, axis=0)  # [time, local_freq, antenna]
        assert full.shape[0] == L
        for lf, q in enumerate(stream_chs):
            by_freq[q] = decode_4bit_complex(full[:, lf, :])
    return desc, by_freq


def test_merge_split_vs_combined_synthetic():
    rng = np.random.default_rng(20261207)
    params = {
        "dm": 5.0,
        "dm_error": 0.2,
        "ref_freq_mhz": 450.0,
        "toa_spectrum": 40,
        "toa_error_s": 0.01,
        "width_s": 0.05,
        "pad_s": 0.01,
        "spectra_per_second": 100.0,
    }
    selected_antennas = [0, 2]
    chunk_spectra = 5
    event_id = 900

    # Generate 90 spectra of 4+4-bit bytes for channels 0..3 with explicit nibble corner values.
    raw_by_freq = {
        q: rng.integers(0, 256, size=(90, len(selected_antennas)), dtype=np.uint8) for q in range(4)
    }
    corners = np.array([0x00, 0x77, 0x7F, 0x80, 0x88, 0xF1, 0x1F, 0xFF], dtype=np.uint8)
    for q in range(4):
        for i, val in enumerate(corners):
            raw_by_freq[q][35 + i, 0] = val
            raw_by_freq[q][35 + i, 1] = np.uint8(val ^ 0x5A)

    ch_c, L_c, min_c = compute_normative_plan(
        [0, 2], 2, 300.0, 50.0, **params
    )
    ch_a, L_a, min_a = compute_normative_plan(
        [0], 2, 300.0, 50.0, **params
    )
    ch_b, L_b, min_b = compute_normative_plan(
        [2], 2, 300.0, 50.0, **params
    )
    assert L_a > L_b, f"expected L_a ({L_a}) > L_b ({L_b})"
    L_short = min(L_a, L_b)

    with tempfile.TemporaryDirectory(prefix="charts-ac11-synth-") as tmp:
        tmp_path = Path(tmp)
        dir_a = tmp_path / "node_a" / f"baseband_raw_{event_id}"
        dir_b = tmp_path / "node_b" / f"baseband_raw_{event_id}"
        dir_c = tmp_path / "combined" / f"baseband_raw_{event_id}"

        write_synthetic_event_dir(
            dir_a, event_id, [0], 2, selected_antennas, chunk_spectra, raw_by_freq, ch_a, L_a, min_a, params
        )
        write_synthetic_event_dir(
            dir_b, event_id, [2], 2, selected_antennas, chunk_spectra, raw_by_freq, ch_b, L_b, min_b, params
        )
        write_synthetic_event_dir(
            dir_c, event_id, [0, 2], 2, selected_antennas, chunk_spectra, raw_by_freq, ch_c, L_c, min_c, params
        )

        merged_npz = tmp_path / "merged.npz"
        merged_rev_npz = tmp_path / "merged_rev.npz"
        combined_npz = tmp_path / "combined.npz"

        for dirs, out in [
            ([dir_a, dir_b], merged_npz),
            ([dir_b, dir_a], merged_rev_npz),
            ([dir_c], combined_npz),
        ]:
            proc = run_reader(dirs, out)
            assert proc.returncode == 0, (
                f"baseband_dispersed.py failed (rc={proc.returncode}) for {dirs}:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

        merged = np.load(merged_npz)
        merged_rev = np.load(merged_rev_npz)
        combined = np.load(combined_npz)

        required_keys = {"data", "freq_id", "freq_mhz", "start_spectrum", "dm", "ref_freq_mhz", "toa_spectrum"}
        assert required_keys.issubset(set(merged.files)), (
            f"missing keys in merged.npz: expected {required_keys}, got {set(merged.files)}"
        )
        assert merged["data"].dtype == np.complex64, f"expected complex64, got {merged['data'].dtype}"
        assert merged["data"].shape == (4, L_short, 2), (
            f"expected shape (4, {L_short}, 2), got {merged['data'].shape}"
        )

        # Merged split arrays must equal combined arrays truncated to shorter L.
        assert np.array_equal(merged["data"], combined["data"][:, :L_short, :]), (
            "merged data disagrees with combined dump"
        )
        assert np.array_equal(merged["data"], merged_rev["data"]), (
            "CLI directory order affected merged output"
        )

        # Verify independent 4+4-bit decoding against raw inputs.
        expected_data = np.stack(
            [
                decode_4bit_complex(
                    raw_by_freq[ch["freq_id"]][
                        ch["start_spectrum"] : ch["start_spectrum"] + L_short, :
                    ]
                )
                for ch in ch_c
            ],
            axis=0,
        )
        assert np.array_equal(merged["data"], expected_data), (
            "decoded complex64 values do not match CHARTS 4+4-bit decoding (real=high nibble, imag=low nibble)"
        )

        # Verify metadata arrays from dispersion.json.
        assert np.array_equal(merged["freq_id"], np.array([ch["freq_id"] for ch in ch_c]))
        assert np.allclose(merged["freq_mhz"], np.array([ch["freq_mhz"] for ch in ch_c]))
        assert np.array_equal(
            merged["start_spectrum"], np.array([ch["start_spectrum"] for ch in ch_c])
        )
        assert np.array_equal(merged_rev["freq_id"], merged["freq_id"])
        assert np.isclose(float(np.asarray(merged["dm"]).item()), params["dm"])
        assert np.isclose(float(np.asarray(merged["ref_freq_mhz"]).item()), params["ref_freq_mhz"])
        assert int(np.asarray(merged["toa_spectrum"]).item()) == params["toa_spectrum"]


def test_dimension_inference_fallback_and_single_chunk():
    """Verify Clarification 5: fallback without output_spectra_per_frame, and single-chunk with it."""
    rng = np.random.default_rng(20261209)
    params = {
        "dm": 5.0,
        "dm_error": 0.2,
        "ref_freq_mhz": 450.0,
        "toa_spectrum": 40,
        "toa_error_s": 0.01,
        "width_s": 0.05,
        "pad_s": 0.01,
        "spectra_per_second": 100.0,
    }
    raw_by_freq = {q: rng.integers(0, 256, size=(90, 2), dtype=np.uint8) for q in range(4)}
    ch_a, L_a, min_a = compute_normative_plan([0], 2, 300.0, 50.0, **params)
    ch_b, L_b, min_b = compute_normative_plan([2], 2, 300.0, 50.0, **params)
    L_short = min(L_a, L_b)
    expected_data = np.stack(
        [
            decode_4bit_complex(
                raw_by_freq[ch["freq_id"]][
                    ch["start_spectrum"] : ch["start_spectrum"] + L_short, :
                ]
            )
            for ch in sorted(ch_a + ch_b, key=lambda c: c["freq_id"])
        ],
        axis=0,
    )

    with tempfile.TemporaryDirectory(prefix="charts-ac11-dims-") as tmp:
        tmp_path = Path(tmp)

        # 1. Multi-chunk without output_spectra_per_frame in dispersion.json (fallback to valid_to).
        dir_a = tmp_path / "fallback_a" / "baseband_raw_910"
        dir_b = tmp_path / "fallback_b" / "baseband_raw_910"
        write_synthetic_event_dir(
            dir_a, 910, [0], 2, [0, 2], 5, raw_by_freq, ch_a, L_a, min_a, params,
            include_output_spectra_per_frame=False,
        )
        write_synthetic_event_dir(
            dir_b, 910, [2], 2, [0, 2], 5, raw_by_freq, ch_b, L_b, min_b, params,
            include_output_spectra_per_frame=False,
        )
        out_fb = tmp_path / "fallback.npz"
        proc_fb = run_reader([dir_a, dir_b], out_fb)
        assert proc_fb.returncode == 0, (
            f"fallback without output_spectra_per_frame failed (rc={proc_fb.returncode}):\n"
            f"stdout:\n{proc_fb.stdout}\nstderr:\n{proc_fb.stderr}"
        )
        assert np.array_equal(np.load(out_fb)["data"], expected_data)

        # 2. Single-chunk capture where L < output_spectra_per_frame (padded tail in chunk 0).
        big_chunk = max(L_a, L_b) + 10
        dir_sa = tmp_path / "single_a" / "baseband_raw_911"
        dir_sb = tmp_path / "single_b" / "baseband_raw_911"
        write_synthetic_event_dir(
            dir_sa, 911, [0], 2, [0, 2], big_chunk, raw_by_freq, ch_a, L_a, min_a, params,
            include_output_spectra_per_frame=True,
        )
        write_synthetic_event_dir(
            dir_sb, 911, [2], 2, [0, 2], big_chunk, raw_by_freq, ch_b, L_b, min_b, params,
            include_output_spectra_per_frame=True,
        )
        out_sc = tmp_path / "single_chunk.npz"
        proc_sc = run_reader([dir_sa, dir_sb], out_sc)
        assert proc_sc.returncode == 0, (
            f"single-chunk with output_spectra_per_frame failed (rc={proc_sc.returncode}):\n"
            f"stdout:\n{proc_sc.stdout}\nstderr:\n{proc_sc.stderr}"
        )
        assert np.array_equal(np.load(out_sc)["data"], expected_data)


def test_reject_duplicate_freq_id_and_mismatched_event_id():
    assert READER_SCRIPT.is_file(), f"reader script not found: {READER_SCRIPT}"
    rng = np.random.default_rng(20261208)
    params = {
        "dm": 5.0,
        "dm_error": 0.2,
        "ref_freq_mhz": 450.0,
        "toa_spectrum": 40,
        "toa_error_s": 0.01,
        "width_s": 0.05,
        "pad_s": 0.01,
        "spectra_per_second": 100.0,
    }
    raw_by_freq = {q: rng.integers(0, 256, size=(90, 2), dtype=np.uint8) for q in range(4)}
    ch_a, L_a, min_a = compute_normative_plan([0], 2, 300.0, 50.0, **params)
    ch_b, L_b, min_b = compute_normative_plan([2], 2, 300.0, 50.0, **params)

    with tempfile.TemporaryDirectory(prefix="charts-ac11-err-") as tmp:
        tmp_path = Path(tmp)
        dir_a1 = tmp_path / "a1" / "baseband_raw_901"
        dir_a2 = tmp_path / "a2" / "baseband_raw_901"
        dir_b_other = tmp_path / "b_other" / "baseband_raw_902"

        write_synthetic_event_dir(
            dir_a1, 901, [0], 2, [0, 2], 5, raw_by_freq, ch_a, L_a, min_a, params
        )
        write_synthetic_event_dir(
            dir_a2, 901, [0], 2, [0, 2], 5, raw_by_freq, ch_a, L_a, min_a, params
        )
        write_synthetic_event_dir(
            dir_b_other, 902, [2], 2, [0, 2], 5, raw_by_freq, ch_b, L_b, min_b, params
        )

        # Duplicate freq_id must exit non-zero.
        proc_dup = run_reader([dir_a1, dir_a2], tmp_path / "dup.npz")
        assert proc_dup.returncode != 0, (
            f"expected non-zero exit on duplicate freq_id, got 0\nstdout:\n{proc_dup.stdout}"
        )

        # Different event_ids must exit non-zero.
        proc_ev = run_reader([dir_a1, dir_b_other], tmp_path / "ev.npz")
        assert proc_ev.returncode != 0, (
            f"expected non-zero exit on mismatched event_id, got 0\nstdout:\n{proc_ev.stdout}"
        )


def test_merge_real_ac6_boost_dumps(boost_bin: Path):
    with tempfile.TemporaryDirectory(prefix="charts-ac11-ac6-") as tmp:
        tmp_path = Path(tmp)
        dump_root = tmp_path / "ac6_dumps"
        env = os.environ.copy()
        env["CHARTS_AC6_DUMP_DIR"] = str(dump_root)
        proc = subprocess.run(
            [str(boost_bin), "--run_test=dispersed_split_nodes_match_combined"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"AC6 boost test failed (rc={proc.returncode}), cannot verify real AC6 dumps:\n"
            f"{proc.stdout}\n{proc.stderr}"
        )

        dir_a = dump_root / "node_a"
        dir_b = dump_root / "node_b"
        dir_c = dump_root / "combined"
        merged_npz = tmp_path / "ac6_merged.npz"
        combined_npz = tmp_path / "ac6_combined.npz"

        for dirs, out in [([dir_a, dir_b], merged_npz), ([dir_c], combined_npz)]:
            r = run_reader(dirs, out)
            assert r.returncode == 0, (
                f"baseband_dispersed.py failed on real AC6 dump (rc={r.returncode}):\n"
                f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
            )

        desc_a, by_a = read_raw_event_for_reference(dir_a)
        desc_b, by_b = read_raw_event_for_reference(dir_b)
        desc_c, by_c = read_raw_event_for_reference(dir_c)
        L_short = min(desc_a["capture_spectra"], desc_b["capture_spectra"])

        merged = np.load(merged_npz)
        combined = np.load(combined_npz)
        assert merged["data"].dtype == np.complex64
        assert merged["data"].shape[1] == L_short
        assert np.array_equal(merged["data"], combined["data"][:, :L_short, :])

        # Cross-check against independent decode of the raw AC6 files.
        expected_ref = np.stack(
            [by_c[ch["freq_id"]][:L_short, :] for ch in desc_c["channels"]], axis=0
        )
        assert np.array_equal(merged["data"], expected_ref)
        assert np.array_equal(
            merged["freq_id"], np.array([ch["freq_id"] for ch in desc_c["channels"]])
        )
        assert np.allclose(
            merged["freq_mhz"], np.array([ch["freq_mhz"] for ch in desc_c["channels"]])
        )
        assert np.array_equal(
            merged["start_spectrum"], np.array([ch["start_spectrum"] for ch in desc_c["channels"]])
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--boost-bin",
        type=Path,
        default=REPO_ROOT / "build" / "tests" / "boost" / "test_chartsTriggeredBasebandReadout",
        help="Path to test_chartsTriggeredBasebandReadout binary for end-to-end AC6 dump check",
    )
    parser.add_argument(
        "--skip-boost",
        action="store_true",
        help="Run only the self-contained synthetic fixture checks",
    )
    args = parser.parse_args()

    checks = [
        ("test_merge_split_vs_combined_synthetic", test_merge_split_vs_combined_synthetic),
        (
            "test_dimension_inference_fallback_and_single_chunk",
            test_dimension_inference_fallback_and_single_chunk,
        ),
        (
            "test_reject_duplicate_freq_id_and_mismatched_event_id",
            test_reject_duplicate_freq_id_and_mismatched_event_id,
        ),
    ]
    if not args.skip_boost and args.boost_bin.is_file():
        checks.append(
            ("test_merge_real_ac6_boost_dumps", lambda: test_merge_real_ac6_boost_dumps(args.boost_bin))
        )

    failed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")

    if failed:
        print(f"\nAC11 FAILED ({failed}/{len(checks)} checks failed)")
        return 1
    print(f"\nAC11 PASSED ({len(checks)}/{len(checks)} checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
