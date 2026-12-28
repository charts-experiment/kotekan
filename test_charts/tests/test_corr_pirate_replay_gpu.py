#!/usr/bin/env python3
"""GPU replay test: visibilities are invariant to frame size (15360 vs 153600) and beamformer.

Replays the same 3,072,000 voltage spectra on both shards through:
  1. Combined beamformer + correlator GPU commands (200 frames x 15360 spectra,
     cudaChartsBeamformerCommand + cudaShuffleAstron + cudaCorrelatorAstron)
  2. Correlator-only GPU commands (20 frames x 153600 spectra,
     cudaShuffleAstron + cudaCorrelatorAstron)

Asserts that the accumulated int32 visibilities on both shard 0 and shard 1 are
byte-for-byte identical.

SAFETY: This test uses the GPU. On a production node where another kotekan uses the GPU,
set CHARTS_ALLOW_GPU_TESTS=1 (or pass --run-gpu) only with explicit operator approval.

Run with:
  CHARTS_ALLOW_GPU_TESTS=1 ~/charts-utils/.venv/bin/python -m test_charts.tests.test_corr_pirate_replay_gpu \\
      [--baseband-dir /data/corr/corr_1212/baseband_raw_1] [--integration 1397] [--synthetic]
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from test_charts.sim.packet_loss import NativeChartsMetadata, write_frame  # noqa: E402
from test_charts.sim.pipeline import execute_kotekan  # noqa: E402

COMBINED_CONFIG = REPO / "charts" / "config" / "64antennas_corr_beamform_pirate.yaml"
CORR_CONFIG = REPO / "charts" / "config" / "64antennas_corr_triggered_baseband.yaml"
KOTEKAN_BIN = REPO / "build" / "kotekan" / "kotekan"

N_ELEM = 64
N_FREQ = 336
COMBINED_T = 15360
CORR_T = 153600
COMBINED_INTEGRATION = 200
CORR_INTEGRATION = 20
TOTAL_SPECTRA = COMBINED_T * COMBINED_INTEGRATION  # 3,072,000 == 20 * 153600
NUM_BLOCKS = 528
BLOCK_SIZE = 2
CORR_FRAME_BYTES = N_FREQ * NUM_BLOCKS * (BLOCK_SIZE * BLOCK_SIZE) * 2 * 4

DEFAULT_BASEBAND_DIR = Path(
    os.environ.get("CHARTS_REPLAY_BASEBAND_DIR", "/data/corr/corr_1212/baseband_raw_1")
)
ALLOW_GPU = os.environ.get("CHARTS_ALLOW_GPU_TESTS", "0") == "1"
USE_SYNTHETIC = os.environ.get("CHARTS_REPLAY_SYNTHETIC", "0") == "1"
INTEGRATION_INDEX = int(os.environ.get("CHARTS_REPLAY_INTEGRATION", "1397"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _make_replay_weights(weights_dir: Path, num_beams: int = 256) -> Path:
    """Create valid deterministic complex64 weights for cudaChartsBeamformerCommand."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    angles = np.linspace(0.0, 2.0 * np.pi, num_beams, endpoint=False)
    radii = np.linspace(0.05, 0.45, num_beams)
    directions = [[round(float(r * np.cos(a)), 6), round(float(r * np.sin(a)), 6)]
                  for r, a in zip(radii, angles)]
    dir_path = weights_dir / "directions.json"
    dir_path.write_text(json.dumps({"directions": directions}, indent=2) + "\n")
    dir_sha = _sha256_file(dir_path)

    # Shape [num_beams, 10752, 64] complex64; unit real weight on element 0 keeps memory simple.
    w = np.zeros((num_beams, 10752, N_ELEM), dtype=np.complex64)
    w[:, :, 0] = 1.0 + 0.0j
    for shard in (0, 1):
        npy_path = weights_dir / f"weights_fine_shard{shard}.npy"
        np.save(npy_path, w)
        desc = {
            "format": "charts_beamformer_weights",
            "mode": "fine",
            "shard": shard,
            "shape": [num_beams, 10752, N_ELEM],
            "beams": {"defined": num_beams},
            "inputs": {"directions": str(dir_path), "directions_sha256": dir_sha},
        }
        (weights_dir / f"weights_fine_shard{shard}.json").write_text(
            json.dumps(desc, indent=2) + "\n"
        )
    return weights_dir


def _read_raw_visibilities(path: Path) -> bytes:
    """Strip NativeChartsMetadata header from a rawFileWrite visibility file."""
    data = path.read_bytes()
    (size,) = struct.unpack_from("=I", data, 0)
    if size != ct.sizeof(NativeChartsMetadata):
        raise ValueError(f"{path}: unexpected metadata size {size} != {ct.sizeof(NativeChartsMetadata)}")
    payload = data[4 + size :]
    if len(payload) != CORR_FRAME_BYTES:
        raise ValueError(f"{path}: payload size {len(payload)} != {CORR_FRAME_BYTES}")
    return payload


def _iter_synthetic_chunks(shard: int, n_frames: int, t_frame: int):
    """Yield deterministic packed 4+4-bit voltage frames [t_frame, 336, 64] uint8."""
    # Fixed per-shard seed; stream identically regardless of frame chunking.
    rng = np.random.default_rng(1000 + shard)
    # Generate in 15360-spectrum blocks so chunking by 15360 vs 153600 produces identical bytes.
    sub_blocks_per_frame = t_frame // COMBINED_T
    for _ in range(n_frames):
        parts = [
            rng.integers(0, 256, size=(COMBINED_T, N_FREQ, N_ELEM), dtype=np.uint8)
            for _ in range(sub_blocks_per_frame)
        ]
        yield parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def _load_recorded_spectra(baseband_dir: Path, shard: int, total_spectra: int) -> np.ndarray:
    """Load recorded raw voltage frames for one shard from baseband_dir."""
    candidates = sorted(baseband_dir.glob(f"*shard{shard}*.bin"))
    if not candidates:
        candidates = sorted(baseband_dir.glob(f"*freq_{shard}*.bin"))
    if not candidates:
        candidates = sorted(baseband_dir.glob(f"*_{shard}_*.bin"))
    if not candidates:
        raise FileNotFoundError(
            f"no shard-{shard} voltage files found in {baseband_dir}"
        )
    chunks = []
    collected = 0
    bytes_per_spectrum = N_FREQ * N_ELEM
    for path in candidates:
        data = path.read_bytes()
        (size,) = struct.unpack_from("=I", data, 0)
        payload = data[4 + size :] if size == ct.sizeof(NativeChartsMetadata) else data
        n_spec = len(payload) // bytes_per_spectrum
        arr = np.frombuffer(payload[: n_spec * bytes_per_spectrum], dtype=np.uint8).reshape(
            n_spec, N_FREQ, N_ELEM
        )
        need = total_spectra - collected
        chunks.append(arr[:need])
        collected += min(n_spec, need)
        if collected >= total_spectra:
            break
    if collected < total_spectra:
        raise ValueError(
            f"recorded baseband in {baseband_dir} shard {shard} has only {collected} spectra, "
            f"need {total_spectra}"
        )
    return np.concatenate(chunks, axis=0)


def _write_replay_inputs(
    in_dir: Path,
    shard: int,
    n_frames: int,
    t_frame: int,
    *,
    recorded: np.ndarray | None,
    with_mask: bool,
) -> None:
    if recorded is not None:
        chunks = [recorded[i * t_frame : (i + 1) * t_frame] for i in range(n_frames)]
    else:
        chunks = _iter_synthetic_chunks(shard, n_frames, t_frame)

    zeros_mask = np.zeros(t_frame, dtype=np.uint8)
    for i, frame in enumerate(chunks):
        seq = i * t_frame
        write_frame(in_dir / f"voltage.shard{shard}_{i:07d}.bin", frame, seq, shard)
        if with_mask:
            write_frame(in_dir / f"missing.shard{shard}_{i:07d}.bin", zeros_mask, seq, shard, mask=True)


def _build_combined_replay_yaml(
    yaml_path: Path,
    in_dir: Path,
    out_dir: Path,
    weights_dir: Path,
    n_frames: int,
    t_frame: int,
) -> Path:
    """Build a replay YAML using the exact GPU command lists from 64antennas_corr_beamform_pirate.yaml."""
    base = yaml.safe_load(COMBINED_CONFIG.read_text())
    cfg: dict = {
        "type": "config",
        "log_level": "info",
        "cpu_affinity": [],
        "num_elements": N_ELEM,
        "num_local_freq": N_FREQ,
        "num_beams": 256,
        "samples_per_data_set": t_frame,
        "spectra_per_second": 300000.0,
        "frame_arrival_period": "samples_per_data_set / spectra_per_second",
        "num_data_sets": 1,
        "block_size": BLOCK_SIZE,
        "num_blocks": NUM_BLOCKS,
        "sizeof_int": 4,
        "data_format": "cuda_wmma",
        "buffer_depth": 4,
        "gpu_buffer_depth": 3,
        "integration_frames": n_frames,
        "exposure_frame_bytes": f"48 * num_local_freq",
        "pirate_frame_bytes": "132 * num_beams * 10752",
        "pirate_buffer_frames": 4,
        "main_pool": {
            "kotekan_metadata_pool": "chartsMetadata",
            "num_metadata_objects": 128,
        },
        "gpu": {
            "profiling": False,
            "kernel_path": base.get("gpu", {}).get("kernel_path", "lib/cuda/kernels"),
        },
    }

    for shard in (0, 1):
        cfg[f"network_capture_buf_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": "samples_per_data_set * num_local_freq * num_elements",
            "numa_node": 0,
            "metadata_pool": "main_pool",
            "zero_new_frames": True,
        }
        cfg[f"mask_buffer_zeros_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": "samples_per_data_set",
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"exposure_buf_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": "exposure_frame_bytes",
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"pirate_buf_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "pirate_buffer_frames",
            "frame_size": "pirate_frame_bytes",
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"host_correlation_buffer_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": CORR_FRAME_BYTES,
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"integrated_correlation_buffer_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": CORR_FRAME_BYTES,
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"read_voltage_{shard}"] = {
            "kotekan_stage": "rawFileRead",
            "buf": f"network_capture_buf_{shard}",
            "base_dir": str(in_dir),
            "file_name": f"voltage.shard{shard}",
            "file_ext": "bin",
            "prefix_hostname": False,
            "end_interrupt": False,
        }
        cfg[f"read_missing_{shard}"] = {
            "kotekan_stage": "rawFileRead",
            "buf": f"mask_buffer_zeros_{shard}",
            "base_dir": str(in_dir),
            "file_name": f"missing.shard{shard}",
            "file_ext": "bin",
            "prefix_hostname": False,
            "end_interrupt": False,
        }

        gpu_stage = dict(base["gpu"][f"gpu_{shard}"])
        cmds = []
        for cmd in gpu_stage["commands"]:
            c = dict(cmd)
            if c["name"] == "cudaChartsBeamformerCommand":
                c["weights_file"] = str(weights_dir / f"weights_fine_shard{shard}.npy")
                c["weights_descriptor"] = str(weights_dir / f"weights_fine_shard{shard}.json")
                c["product_descriptor_file"] = str(out_dir / f"product.shard{shard}.json")
            cmds.append(c)
        gpu_stage["commands"] = cmds
        cfg["gpu"][f"gpu_{shard}"] = gpu_stage

        cfg[f"drop_exposure_{shard}"] = {
            "kotekan_stage": "dropAllFrames",
            "in_buf": f"exposure_buf_{shard}",
        }
        cfg[f"drop_pirate_{shard}"] = {
            "kotekan_stage": "dropAllFrames",
            "in_buf": f"pirate_buf_{shard}",
        }
        cfg[f"charts_accumulate_{shard}"] = {
            "kotekan_stage": "chartsAccumulate",
            "in_buf": f"host_correlation_buffer_{shard}",
            "out_buf": f"integrated_correlation_buffer_{shard}",
            "num_frames_to_accumulate": "integration_frames",
        }
        cfg[f"raw_file_write_{shard}"] = {
            "kotekan_stage": "rawFileWrite",
            "in_buf": f"integrated_correlation_buffer_{shard}",
            "base_dir": str(out_dir),
            "file_name": f"corr_freq_{shard}",
            "file_ext": "bin",
            "prefix_hostname": False,
            "num_frames_per_file": 1,
            "exit_after_n_files": 1,
        }

    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yaml_path


def _build_corr_only_replay_yaml(
    yaml_path: Path,
    in_dir: Path,
    out_dir: Path,
    n_frames: int,
    t_frame: int,
) -> Path:
    """Build a replay YAML using the exact GPU command lists from 64antennas_corr_triggered_baseband.yaml."""
    base = yaml.safe_load(CORR_CONFIG.read_text())
    cfg: dict = {
        "type": "config",
        "log_level": "info",
        "cpu_affinity": [],
        "num_elements": N_ELEM,
        "num_local_freq": N_FREQ,
        "samples_per_data_set": t_frame,
        "spectra_per_second": 300000.0,
        "frame_arrival_period": "samples_per_data_set / spectra_per_second",
        "num_data_sets": 1,
        "block_size": BLOCK_SIZE,
        "num_blocks": NUM_BLOCKS,
        "sizeof_int": 4,
        "data_format": "cuda_wmma",
        "buffer_depth": 4,
        "integration_frames": n_frames,
        "main_pool": {
            "kotekan_metadata_pool": "chartsMetadata",
            "num_metadata_objects": 64,
        },
        "gpu": {
            "profiling": False,
            "kernel_path": base["gpu"].get("kernel_path", "lib/cuda/kernels"),
        },
    }

    for shard in (0, 1):
        cfg[f"network_capture_buf_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": "samples_per_data_set * num_local_freq * num_elements",
            "numa_node": 0,
            "metadata_pool": "main_pool",
            "zero_new_frames": True,
        }
        cfg[f"host_correlation_buffer_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": CORR_FRAME_BYTES,
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"integrated_correlation_buffer_{shard}"] = {
            "kotekan_buffer": "standard",
            "num_frames": "buffer_depth",
            "frame_size": CORR_FRAME_BYTES,
            "numa_node": 0,
            "metadata_pool": "main_pool",
        }
        cfg[f"read_voltage_{shard}"] = {
            "kotekan_stage": "rawFileRead",
            "buf": f"network_capture_buf_{shard}",
            "base_dir": str(in_dir),
            "file_name": f"voltage.shard{shard}",
            "file_ext": "bin",
            "prefix_hostname": False,
            "end_interrupt": False,
        }
        cfg["gpu"][f"gpu_{shard}"] = dict(base["gpu"][f"gpu_{shard}"])
        cfg[f"charts_accumulate_{shard}"] = {
            "kotekan_stage": "chartsAccumulate",
            "in_buf": f"host_correlation_buffer_{shard}",
            "out_buf": f"integrated_correlation_buffer_{shard}",
            "num_frames_to_accumulate": "integration_frames",
        }
        cfg[f"raw_file_write_{shard}"] = {
            "kotekan_stage": "rawFileWrite",
            "in_buf": f"integrated_correlation_buffer_{shard}",
            "base_dir": str(out_dir),
            "file_name": f"corr_freq_{shard}",
            "file_ext": "bin",
            "prefix_hostname": False,
            "num_frames_per_file": 1,
            "exit_after_n_files": 1,
        }

    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yaml_path


class TestCorrPirateReplayGpu(unittest.TestCase):
    """Verify combined GPU pipeline produces byte-identical int32 visibilities to correlator-only."""

    def test_visibilities_invariant_to_frame_size_and_beamformer(self):
        if not ALLOW_GPU:
            self.skipTest(
                "GPU test skipped by default (GPU may be shared with production kotekan); "
                "set CHARTS_ALLOW_GPU_TESTS=1 or pass --run-gpu with operator OK"
            )
        self.assertTrue(KOTEKAN_BIN.is_file(), f"kotekan binary not found at {KOTEKAN_BIN}")
        self.assertTrue(COMBINED_CONFIG.is_file(), f"combined config not found at {COMBINED_CONFIG}")

        recorded: dict[int, np.ndarray | None] = {0: None, 1: None}
        if not USE_SYNTHETIC:
            if not DEFAULT_BASEBAND_DIR.is_dir():
                self.fail(
                    f"recorded baseband directory not found: {DEFAULT_BASEBAND_DIR} "
                    "(set CHARTS_REPLAY_BASEBAND_DIR or use --synthetic)"
                )
            for shard in (0, 1):
                recorded[shard] = _load_recorded_spectra(
                    DEFAULT_BASEBAND_DIR, shard, TOTAL_SPECTRA
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_replay_weights(root / "weights", num_beams=256)

            comb_in = root / "comb_in"
            comb_out = root / "comb_out"
            corr_in = root / "corr_in"
            corr_out = root / "corr_out"
            for d in (comb_in, comb_out, corr_in, corr_out):
                d.mkdir(parents=True, exist_ok=True)

            for shard in (0, 1):
                _write_replay_inputs(
                    comb_in,
                    shard,
                    COMBINED_INTEGRATION,
                    COMBINED_T,
                    recorded=recorded[shard],
                    with_mask=True,
                )
                _write_replay_inputs(
                    corr_in,
                    shard,
                    CORR_INTEGRATION,
                    CORR_T,
                    recorded=recorded[shard],
                    with_mask=False,
                )

            comb_yaml = _build_combined_replay_yaml(
                root / "combined_replay.yaml",
                comb_in,
                comb_out,
                weights_dir,
                COMBINED_INTEGRATION,
                COMBINED_T,
            )
            corr_yaml = _build_corr_only_replay_yaml(
                root / "corr_only_replay.yaml",
                corr_in,
                corr_out,
                CORR_INTEGRATION,
                CORR_T,
            )

            rc_comb = execute_kotekan(comb_yaml, KOTEKAN_BIN, root / "combined.log", timeout_s=600)
            self.assertEqual(rc_comb, 0, f"combined replay failed (rc={rc_comb}); see combined.log")

            rc_corr = execute_kotekan(corr_yaml, KOTEKAN_BIN, root / "corr_only.log", timeout_s=600)
            self.assertEqual(rc_corr, 0, f"correlator-only replay failed (rc={rc_corr}); see corr_only.log")

            for shard in (0, 1):
                comb_files = sorted(comb_out.glob(f"corr_freq_{shard}_*.bin"))
                corr_files = sorted(corr_out.glob(f"corr_freq_{shard}_*.bin"))
                self.assertEqual(len(comb_files), 1, f"expected 1 combined file for shard {shard}")
                self.assertEqual(len(corr_files), 1, f"expected 1 corr-only file for shard {shard}")
                comb_bytes = _read_raw_visibilities(comb_files[0])
                corr_bytes = _read_raw_visibilities(corr_files[0])
                self.assertEqual(
                    comb_bytes,
                    corr_bytes,
                    f"int32 visibility mismatch on shard {shard}",
                )


def main() -> int:
    global ALLOW_GPU, USE_SYNTHETIC, DEFAULT_BASEBAND_DIR, KOTEKAN_BIN, INTEGRATION_INDEX
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-gpu", action="store_true", help="enable GPU execution")
    ap.add_argument("--synthetic", action="store_true", help="use deterministic synthetic voltages")
    ap.add_argument("--baseband-dir", type=Path, default=DEFAULT_BASEBAND_DIR)
    ap.add_argument("--integration", type=int, default=INTEGRATION_INDEX)
    ap.add_argument("--kotekan-bin", type=Path, default=KOTEKAN_BIN)
    args, remaining = ap.parse_known_args()
    if args.run_gpu:
        ALLOW_GPU = True
    if args.synthetic:
        USE_SYNTHETIC = True
    DEFAULT_BASEBAND_DIR = args.baseband_dir
    INTEGRATION_INDEX = args.integration
    KOTEKAN_BIN = args.kotekan_bin
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCorrPirateReplayGpu)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
