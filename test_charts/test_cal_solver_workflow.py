#!/usr/bin/env python3
"""End-to-end offline calibration solver workflow test (Phase 4A).

Simulates a 5-epoch calibrator transit across 64 antennas (56 active, 8 dead)
with random cable delays (+/-15 ns), phase offsets, and amplitude scatter,
correlates the quantized INT4X2 (low=Re, high=Im) frames through real Kotekan
(cudaShuffleAstron + cudaCorrelatorAstron), solves complex gains via
charts/scripts/solve_cal_gains.py, hot-reloads the solved .npy into a running Kotekan
cudaDirectBeamTrackerCommand instance, and verifies >10 dB beamformer SNR gain.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "charts" / "scripts"))

from solve_cal_gains import (  # noqa: E402
    DEFAULT_FREQS_MHZ,
    charts_grid_positions,
    read_corr_bin,
    reload_kotekan_gains,
    save_gains_atomic,
    solve_calibrator_gains,
    steering_vector,
)

KOTEKAN_BIN = REPO_ROOT / "build" / "kotekan" / "kotekan"
N_TIME = 3072
N_FREQ = 336
N_ELEM = 64
DEAD_ANTS = [7, 15, 23, 31, 39, 47, 55, 63]
REST_ADDR = "127.0.0.1:12055"


def _pack_int4x2(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    """Pack signed [-7, +7] real/imag arrays into INT4X2 uint8 (low=Re, high=Im)."""
    re_q = np.clip(np.rint(re), -7, 7).astype(np.int32)
    im_q = np.clip(np.rint(im), -7, 7).astype(np.int32)
    return (((im_q & 0x0F) << 4) | (re_q & 0x0F)).astype(np.uint8)


def _write_raw_frame(path: Path, packed_u8: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 0))
        f.write(packed_u8.tobytes())


def _post_corr_config(in_dir: Path, file_prefix: str, out_dir: Path, n_frames: int) -> Path:
    cmds = [
        {"name": "cudaInputData", "in_buf": "host_voltage", "gpu_mem": "voltage_0"},
        {"name": "cudaSyncInput"},
        {
            "name": "cudaShuffleAstron",
            "gpu_mem_voltage": "voltage_0",
            "gpu_mem_ordered_voltage": "ordered_voltage_0",
            "apply_antenna_mask": False,
            "apply_rfi_mask_to_correlator": False,
            "time_chunk_size": 256,
            "num_elements": N_ELEM,
            "num_local_freq": N_FREQ,
            "samples_per_data_set": N_TIME,
            "num_data_sets": 1,
            "block_size": 2,
            "num_blocks": 528,
            "buffer_depth": 2,
        },
        {
            "name": "cudaCorrelatorAstron",
            "gpu_mem_voltage": "ordered_voltage_0",
            "gpu_mem_correlation_matrix": "correlation_matrix_0",
            "num_elements": N_ELEM,
            "num_local_freq": N_FREQ,
            "samples_per_data_set": N_TIME,
            "num_data_sets": 1,
            "block_size": 2,
            "num_blocks": 528,
            "elements_per_thread_block": 32,
            "buffer_depth": 2,
        },
        {"name": "cudaSyncOutput"},
        {
            "name": "cudaOutputData",
            "in_buf": "host_voltage",
            "gpu_mem": "correlation_matrix_0",
            "out_buf": "host_correlation",
        },
    ]
    cfg = {
        "type": "config",
        "log_level": "warn",
        "cpu_affinity": [18, 19, 20, 21],
        "num_elements": N_ELEM,
        "num_local_freq": N_FREQ,
        "samples_per_data_set": N_TIME,
        "frame_arrival_period": 0.02,
        "buffer_depth": 8,
        "gpu_buffer_depth": 2,
        "num_data_sets": 1,
        "block_size": 2,
        "num_blocks": 528,
        "elements_per_thread_block": 32,
        "sizeof_int": 4,
        "main_pool": {"kotekan_metadata_pool": "chartsMetadata", "num_metadata_objects": 64},
        "network_capture_buf": {
            "kotekan_buffer": "standard",
            "num_frames": 8,
            "frame_size": N_TIME * N_FREQ * N_ELEM,
            "numa_node": 0,
            "metadata_pool": "main_pool",
            "zero_new_frames": True,
        },
        "host_correlation_buffer": {
            "kotekan_buffer": "standard",
            "num_frames": 8,
            "frame_size": N_FREQ * 528 * 4 * 2 * 4,
            "numa_node": 0,
            "metadata_pool": "main_pool",
            "zero_new_frames": True,
        },
        "reader": {
            "kotekan_stage": "rawFileRead",
            "buf": "network_capture_buf",
            "base_dir": str(in_dir),
            "file_name": file_prefix,
            "file_ext": "bin",
            "prefix_hostname": False,
            "loop_files": False,
            "frame_period_us": 10000,
            "end_interrupt": True,
        },
        "gpu": {
            "profiling": False,
            "kernel_path": "lib/cuda/kernels",
            "commands_0": cmds,
            "gpu_0": {
                "kotekan_stage": "cudaProcess",
                "gpu_id": 0,
                "cuda_stream_base": 2,
                "num_cuda_streams": 9,
                "buffer_depth": 2,
                "commands": cmds,
                "in_buffers": {"host_voltage": "network_capture_buf"},
                "out_buffers": {"host_correlation": "host_correlation_buffer"},
            },
        },
        "write_corr": {
            "kotekan_stage": "rawFileWrite",
            "in_buf": "host_correlation_buffer",
            "base_dir": str(out_dir),
            "file_name": f"corr_{file_prefix}",
            "file_ext": "bin",
            "num_frames_per_file": max(1, n_frames),
            "prefix_hostname": False,
            "skip_zero_frames": False,
        },
    }
    cp = out_dir.parent / f"cfg_corr_{file_prefix}.yaml"
    cp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cp


def _get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=1.0) as r:
            return json.load(r)
    except Exception:
        return None


def run_test():
    assert KOTEKAN_BIN.exists(), f"Missing kotekan binary at {KOTEKAN_BIN}"
    rng = np.random.default_rng(20261206)
    work = Path(tempfile.mkdtemp(prefix="pr65_cal_workflow_", dir="/tmp"))
    try:
        freqs_hz = DEFAULT_FREQS_MHZ[:N_FREQ] * 1.0e6
        pos_phys = charts_grid_positions(N_ELEM, spacing_m=0.6)

        active_mask = np.ones(N_ELEM, dtype=bool)
        active_mask[DEAD_ANTS] = False

        # True complex gains in physical order: random delays (+/-15 ns), phase offsets, amp scatter
        delays_s = rng.uniform(-15.0e-9, 15.0e-9, size=N_ELEM)
        phi0 = rng.uniform(-math.pi, math.pi, size=N_ELEM)
        amp_true = rng.uniform(0.6, 1.5, size=N_ELEM)
        delays_s[0] = 0.0
        phi0[0] = 0.0
        amp_true /= float(np.median(amp_true[active_mask]))

        # v_obs = g_true * v_sky
        phases_true = phi0[None, :] - 2.0 * math.pi * freqs_hz[:, None] * delays_s[None, :]
        g_true = (amp_true[None, :] * np.exp(1j * phases_true)).astype(np.complex128)
        g_true[:, ~active_mask] = 0.0 + 0.0j

        # 5 transit epochs across Sky
        epoch_lm = [(-0.30, 0.05), (-0.15, 0.05), (0.0, 0.05), (0.15, 0.05), (0.30, 0.05)]
        epoch_lmn = np.array(
            [[l, m, math.sqrt(1.0 - l * l - m * m)] for (l, m) in epoch_lm], dtype=np.float64
        )

        corr_files = []
        beam_in_dir = work / "in_beam_test"
        beam_in_dir.mkdir(parents=True)

        for ep_idx, lmn in enumerate(epoch_lmn):
            ep_dir = work / f"ep_{ep_idx}"
            ep_out = work / f"out_ep_{ep_idx}"
            ep_dir.mkdir()
            ep_out.mkdir()

            a_sky = steering_vector(pos_phys, freqs_hz, lmn)  # (F, N)
            # Generate 2 frames per epoch and correlate via real kotekan
            for fid in range(2):
                sig = (
                    rng.standard_normal((N_TIME, N_FREQ)) + 1j * rng.standard_normal((N_TIME, N_FREQ))
                ) * (1.8 / math.sqrt(2.0))
                noise = (
                    rng.standard_normal((N_TIME, N_FREQ, N_ELEM))
                    + 1j * rng.standard_normal((N_TIME, N_FREQ, N_ELEM))
                ) * (0.45 / math.sqrt(2.0))
                v_phys = sig[:, :, None] * (g_true * a_sky)[None, :, :] + noise
                v_phys[:, :, ~active_mask] = 0.0
                # Pack in descending raw element order (raw = 63 - phys)
                v_raw = v_phys[:, :, ::-1]
                packed = _pack_int4x2(v_raw.real, v_raw.imag)
                _write_raw_frame(ep_dir / f"sim_ep{ep_idx}_{fid:07d}.bin", packed)
                if ep_idx == 2 and fid == 0:
                    # Save center-transit baseband frames for beamformer hot-reload test
                    for bf in range(4):
                        _write_raw_frame(beam_in_dir / f"cal_center_{bf:07d}.bin", packed)

            cfg_p = _post_corr_config(ep_dir, f"sim_ep{ep_idx}", ep_out, n_frames=2)
            res = subprocess.run(
                [str(KOTEKAN_BIN), "-c", str(cfg_p), "-b", REST_ADDR],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert res.returncode == 0, f"Epoch {ep_idx} correlator failed:\n{res.stderr[-800:]}"
            cf = sorted(ep_out.glob(f"corr_sim_ep{ep_idx}_*.bin"))[0]
            corr_files.append(cf)

        # Solve gains from the 5 real Astron correlation files via Python solver
        epochs_R = np.stack(
            [np.mean(read_corr_bin(cf, num_freq=N_FREQ, num_elements=N_ELEM), axis=0) for cf in corr_files],
            axis=0,
        )
        g_solved_sb0, diag = solve_calibrator_gains(
            R_obs=epochs_R,
            ant_positions_m=pos_phys,
            freqs_hz=freqs_hz,
            src_lmn=epoch_lmn,
            active_mask=active_mask,
            ref_ant=0,
            n_iter=25,
            antenna_order="descending",
        )

        # Evaluate accuracy against ground truth (normalized identically per channel)
        g_ref = g_true.copy()
        for f in range(N_FREQ):
            g_ref[f, active_mask] *= np.exp(-1j * np.angle(g_ref[f, 0]))
            g_ref[f, active_mask] /= np.median(np.abs(g_ref[f, active_mask]))

        dead_max = float(np.max(np.abs(g_solved_sb0[:, ~active_mask])))
        phase_err_deg = np.angle(
            g_solved_sb0[:, active_mask] * np.conj(g_ref[:, active_mask]), deg=True
        )
        phase_rms_deg = float(np.sqrt(np.mean(phase_err_deg ** 2)))
        amp_rel_err = (
            np.abs(g_solved_sb0[:, active_mask]) - np.abs(g_ref[:, active_mask])
        ) / np.abs(g_ref[:, active_mask])
        amp_rms = float(np.sqrt(np.mean(amp_rel_err ** 2)))

        print(
            f"[Solver Accuracy] active={len(diag['active_physical_antennas'])}, "
            f"phase_rms={phase_rms_deg:.3f} deg, amp_rel_rms={amp_rms*100:.2f}%, "
            f"dead_max={dead_max:.2e}, med_offdiag_res={diag['median_offdiag_residual']:.4f}"
        )
        assert dead_max == 0.0, f"Dead antennas should be zero, got {dead_max}"
        assert phase_rms_deg < 3.0, f"Phase RMS {phase_rms_deg:.3f} deg >= 3.0 deg"
        assert amp_rms < 0.05, f"Amplitude RMS {amp_rms:.4f} >= 5%"

        # Save full (672, 64) .npy and test live hot-reload into DirectBeamTracker
        gains_unity_full = np.zeros((672, N_ELEM), dtype=np.complex64)
        gains_unity_full[:, active_mask] = 1.0 + 0.0j
        g_init_path = work / "unity_gains.npy"
        save_gains_atomic(g_init_path, gains_unity_full)

        gains_solved_full = np.zeros((672, N_ELEM), dtype=np.complex64)
        gains_solved_full[:N_FREQ, :] = g_solved_sb0
        g_solved_path = work / "solved_gains.npy"
        save_gains_atomic(g_solved_path, gains_solved_full)

        beam_out_dir = work / "out_beam_reload"
        beam_out_dir.mkdir()
        src_l, src_m, _ = epoch_lmn[2]
        beam_cmds = [
            {"name": "cudaInputData", "in_buf": "host_voltage", "gpu_mem": "voltage_0"},
            {"name": "cudaSyncInput"},
            {
                "name": "cudaDirectBeamTrackerCommand",
                "gpu_mem_voltage": "voltage_0",
                "gpu_mem_formed_beams": "formed_beams_0",
                "num_elements": N_ELEM,
                "num_local_freq": N_FREQ,
                "samples_per_data_set": N_TIME,
                "spacing_m": 0.6,
                "antenna_order": "descending",
                "int4x2_real_high_nibble": False,
                "max_beams": 4,
                "initial_active_beams": 1,
                "buffer_depth": 3,
                "time_chunk_size": 256,
                "time_unroll": 4,
                "beam_tile_size": 4,
                "enable_cuda_graph": False,
                "enable_grid_mode": False,
                "enable_tensor_core": True,
                "output_fp16": True,
                "enable_klt_spatial_filter": False,
                "apply_calibration_gains": True,
                "gains_file": str(g_init_path),
                "gains_first_channel": 0,
                "freq_start_hz": float(freqs_hz[0]),
                "freq_step_hz": 300000.0,
                "rest_prefix": "/direct_tracker",
                "source_l0": float(src_l),
                "source_m0": float(src_m),
            },
            {"name": "cudaSyncOutput"},
            {
                "name": "cudaOutputData",
                "in_buf": "host_voltage",
                "gpu_mem": "formed_beams_0",
                "out_buf": "host_formed_beams",
            },
        ]
        beam_cfg = {
            "type": "config",
            "log_level": "warn",
            "cpu_affinity": [18, 19, 20, 21],
            "num_elements": N_ELEM,
            "num_local_freq": N_FREQ,
            "samples_per_data_set": N_TIME,
            "frame_arrival_period": 0.06,
            "buffer_depth": 16,
            "gpu_buffer_depth": 3,
            "data_format": "cuda_wmma",
            "main_pool": {"kotekan_metadata_pool": "chartsMetadata", "num_metadata_objects": 120},
            "network_capture_buf": {
                "kotekan_buffer": "standard",
                "num_frames": 16,
                "frame_size": N_TIME * N_FREQ * N_ELEM,
                "numa_node": 0,
                "metadata_pool": "main_pool",
                "zero_new_frames": True,
            },
            "host_formed_beams_buffer": {
                "kotekan_buffer": "standard",
                "num_frames": 16,
                "frame_size": N_TIME * N_FREQ * 4 * 4,
                "numa_node": 0,
                "metadata_pool": "main_pool",
                "zero_new_frames": False,
            },
            "reader": {
                "kotekan_stage": "rawFileRead",
                "buf": "network_capture_buf",
                "base_dir": str(beam_in_dir),
                "file_name": "cal_center",
                "file_ext": "bin",
                "prefix_hostname": False,
                "loop_files": True,
                "max_repeats": 14,
                "frame_period_us": 60000,
                "end_interrupt": True,
            },
            "gpu": {
                "profiling": False,
                "kernel_path": "lib/cuda/kernels",
                "commands_0": beam_cmds,
                "gpu_0": {
                    "kotekan_stage": "cudaProcess",
                    "gpu_id": 0,
                    "cuda_stream_base": 2,
                    "num_cuda_streams": 9,
                    "buffer_depth": 3,
                    "commands": beam_cmds,
                    "in_buffers": {"host_voltage": "network_capture_buf"},
                    "out_buffers": {"host_formed_beams": "host_formed_beams_buffer"},
                },
            },
            "write_beams": {
                "kotekan_stage": "rawFileWrite",
                "in_buf": "host_formed_beams_buffer",
                "base_dir": str(beam_out_dir),
                "file_name": "beams_cal",
                "file_ext": "bin",
                "num_frames_per_file": 128,
                "prefix_hostname": False,
                "skip_zero_frames": False,
            },
        }
        beam_cfg_path = work / "cfg_beam_cal.yaml"
        beam_cfg_path.write_text(yaml.safe_dump(beam_cfg, sort_keys=False))

        proc = subprocess.Popen(
            [str(KOTEKAN_BIN), "-c", str(beam_cfg_path), "-b", REST_ADDR],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        init_gen = None
        t_ready = None
        reloaded = False
        reload_resp = None
        final_st = None
        t0 = time.monotonic()
        while proc.poll() is None:
            st = _get_json(f"http://{REST_ADDR}/direct_tracker/status")
            if st is not None:
                final_st = st
                if init_gen is None:
                    init_gen = st.get("gains_generation")
                    t_ready = time.monotonic()
                elif not reloaded and (time.monotonic() - t_ready > 1.2):
                    reload_resp = reload_kotekan_gains(
                        f"http://{REST_ADDR}/direct_tracker/reload_gains", g_solved_path
                    )
                    reloaded = True
            if time.monotonic() - t0 > 45:
                proc.terminate()
                raise RuntimeError("Beamformer timeout")
            time.sleep(0.1)

        out_txt, _ = proc.communicate(timeout=5)
        assert proc.returncode == 0, f"Beamformer failed:\n{out_txt[-1000:]}"
        assert reloaded and reload_resp is not None
        assert reload_resp["gains_generation"] > init_gen

        b_file = sorted(beam_out_dir.glob("beams_cal_*.bin"))[0]
        raw = b_file.read_bytes()
        fb = N_TIME * N_FREQ * 4 * 4
        msz = struct.unpack_from("<I", raw, 0)[0]
        rsz = 4 + msz + fb
        nf = len(raw) // rsz
        assert nf >= 20, f"Expected >= 20 frames, got {nf}"

        def beam0_pwr(fidx: int) -> float:
            off = fidx * rsz + 4 + msz
            a = np.frombuffer(raw[off : off + fb], dtype=np.float16).reshape(N_TIME, N_FREQ, 4, 2)
            c = a[:, :, 0, 0].astype(np.float32) + 1j * a[:, :, 0, 1].astype(np.float32)
            assert np.isnan(c.real).sum() == 0 and np.isnan(c.imag).sum() == 0
            return float(np.mean(c.real ** 2 + c.imag ** 2))

        pwr_before = beam0_pwr(0)
        pwr_after = beam0_pwr(nf - 1)
        gain_db = 10.0 * math.log10(pwr_after / max(1e-12, pwr_before))
        print(
            f"[Beamformer Hot-Reload] frames={nf}, gains_gen={init_gen}->{final_st.get('gains_generation')}, "
            f"Beam0 pwr uncal={pwr_before:.4f} -> cal={pwr_after:.4f} (+{gain_db:.2f} dB)"
        )
        assert gain_db > 10.0, f"Expected > 10 dB gain after calibration, got {gain_db:.2f} dB"
        print("PASS: Calibration solver + hot-reload workflow verified!")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    run_test()
