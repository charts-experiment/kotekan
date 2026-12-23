#!/usr/bin/env python3
"""Offline complex gain calibration solver for CHARTS (R(f) -> .npy + REST reload).

Unpacks Astron Tensor-Core correlation visibilities R_ij = sum_t v_i(t) conj(v_j(t))
(-Im conjugation matching charts_utils corr_from_astron_storage and chartsMvdr / KLT
for live RFSoC INT4X2 swapped by cudaShuffleAstron), derotates
single- or multi-epoch calibrator visibilities using the beamformer's exact sky steering
convention, runs off-diagonal WALS rank-1 factorization across active antennas, and writes
format-2 voltage-domain gains v_obs = g * v as (672, 64) complex64 .npy for
cudaDirectBeamTracker / POST /direct_tracker/reload_gains.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np


def _load_charts_constants() -> Tuple[float, np.ndarray, float, int]:
    """Load telescope constants from charts_constants with safe local fallback."""
    c_light = 299792458.0
    freqs_mhz = np.linspace(300.0, 501.3, 672, dtype=np.float64)
    spacing_m = 0.6
    n_ant = 64

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [repo_root.parent / "charts-constants", repo_root / "charts-constants"]
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
            break

    try:
        import charts_constants as cc  # type: ignore

        c_raw = getattr(cc, "C_LIGHT", c_light)
        c_light = float(c_raw.value) if hasattr(c_raw, "value") else float(c_raw)
        if hasattr(cc, "FREQ"):
            f_raw = getattr(cc, "FREQ")
            freqs_mhz = np.asarray(
                f_raw.value if hasattr(f_raw, "value") else f_raw, dtype=np.float64
            )
    except Exception:
        pass
    return c_light, freqs_mhz, spacing_m, n_ant


C_LIGHT_MPS, DEFAULT_FREQS_MHZ, DEFAULT_SPACING_M, DEFAULT_NUM_ANTENNAS = _load_charts_constants()


def charts_grid_positions(
    num_antennas: int = DEFAULT_NUM_ANTENNAS,
    spacing_m: float = DEFAULT_SPACING_M,
    grid_cols: int = 8,
) -> np.ndarray:
    """Return physical ENU (x, y, z) coordinates in meters indexed by physical antenna 0..N-1.

    Matches DirectBeamTrackerConfig::set_antenna_grid:
      col = phys_ant % grid_cols, row = phys_ant // grid_cols
      x = -col * spacing_m (East), y = +row * spacing_m (North), z = 0.0
    """
    pos = np.zeros((num_antennas, 3), dtype=np.float64)
    for p in range(num_antennas):
        col = p % grid_cols
        row = p // grid_cols
        pos[p, 0] = -float(col) * spacing_m
        pos[p, 1] = float(row) * spacing_m
    return pos


def raw_to_physical_perm(num_elements: int, antenna_order: str = "descending") -> np.ndarray:
    """Return permutation idx such that R_phys = R_raw[np.ix_(idx, idx)]."""
    if antenna_order == "descending":
        return np.arange(num_elements - 1, -1, -1, dtype=np.int64)
    if antenna_order == "ascending":
        return np.arange(num_elements, dtype=np.int64)
    raise ValueError(f"antenna_order must be 'descending' or 'ascending', got {antenna_order!r}")


def unpack_astron_corr(
    corr_int32: np.ndarray,
    num_elements: int = DEFAULT_NUM_ANTENNAS,
    block_size: int = 2,
) -> np.ndarray:
    """Unpack one Astron correlation frame into full Hermitian matrices (F, N, N) complex128.

    Expects shape (N_freq, num_blocks, block_size*block_size, 2) or flattened equivalent.
    Uses -Im (conjugating stored TCCorrelator output S_ij = conj(R_ij) after cudaShuffleAstron
    swaps INT4X2 bytes), matching charts_utils::corr_from_astron_storage and chartsMvdr / KLT.
    """
    if block_size != 2:
        raise ValueError(f"Only block_size=2 is supported, got {block_size}")
    n_rec = num_elements // block_size
    n_blocks = n_rec * (n_rec + 1) // 2
    arr = np.asarray(corr_int32, dtype=np.int32)
    if arr.ndim == 1:
        n_freq = arr.size // (n_blocks * 4 * 2)
        arr = arr.reshape(n_freq, n_blocks, 4, 2)
    else:
        n_freq = arr.shape[0]
        arr = arr.reshape(n_freq, n_blocks, 4, 2)

    ry, rx = np.tril_indices(n_rec)
    R = np.zeros((n_freq, num_elements, num_elements), dtype=np.complex128)
    vis = arr[..., 0].astype(np.float64) - 1j * arr[..., 1].astype(np.float64)  # (F, n_blocks, 4)

    pairs = ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3))
    for py, px, k in pairs:
        ey = 2 * ry + py
        ex = 2 * rx + px
        R[:, ey, ex] = vis[:, :, k]
        off_diag = ey != ex
        R[:, ex[off_diag], ey[off_diag]] = np.conj(vis[:, off_diag, k])
    # Enforce zero imag on diagonal
    idx = np.arange(num_elements)
    R[:, idx, idx] = R[:, idx, idx].real + 0j
    return R


def read_corr_bin(
    path: Path | str,
    num_freq: int = 336,
    num_elements: int = DEFAULT_NUM_ANTENNAS,
    block_size: int = 2,
    max_frames: Optional[int] = None,
) -> np.ndarray:
    """Read a Kotekan rawFileWrite correlation .bin file into shape (T, F, N, N) complex128."""
    p = Path(path)
    n_rec = num_elements // block_size
    n_blocks = n_rec * (n_rec + 1) // 2
    payload_bytes = num_freq * n_blocks * (block_size * block_size) * 2 * 4
    raw = p.read_bytes()
    if len(raw) < 4 + payload_bytes:
        raise ValueError(f"Correlation file {p} is too small ({len(raw)} bytes)")
    meta_sz = struct.unpack_from("<I", raw, 0)[0]
    rec_sz = 4 + meta_sz + payload_bytes
    n_frames = len(raw) // rec_sz
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)
    frames = np.empty((n_frames, num_freq, num_elements, num_elements), dtype=np.complex128)
    for idx in range(n_frames):
        off = idx * rec_sz + 4 + meta_sz
        c_int32 = np.frombuffer(raw[off : off + payload_bytes], dtype=np.int32)
        frames[idx] = unpack_astron_corr(c_int32, num_elements=num_elements, block_size=block_size)
    return frames


def steering_vector(
    ant_positions_m: np.ndarray,
    freqs_hz: np.ndarray,
    lmn: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute geometric plane-wave arrival vector a[f, ant] = exp(-i * 2*pi*f/c * (r_ant . lmn)).

    Matches CHARTS DirectBeamTracker and sim/sky.py where signal voltage is s(t) * a
    and uncalibrated beamformer weights are conj(a) = exp(+i * 2*pi*f/c * (r_ant . lmn)).
    """
    pos = np.asarray(ant_positions_m, dtype=np.float64)
    f_hz = np.asarray(freqs_hz, dtype=np.float64)
    dir_vec = np.asarray(lmn, dtype=np.float64).reshape(3)
    delays_s = (pos @ dir_vec) / C_LIGHT_MPS  # (N,)
    phases = 2.0 * math.pi * f_hz[:, None] * delays_s[None, :]  # (F, N)
    return np.exp(-1j * phases)


def _solve_wals_rank1(R_sub: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Solve rank-1 Hermitian outer product R_sub ~= g g^H ignoring diagonal terms."""
    n = R_sub.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.complex128)
    if n == 1:
        return np.ones(1, dtype=np.complex128)

    R_off = R_sub.copy()
    np.fill_diagonal(R_off, 0.0 + 0.0j)

    # Initialize from leading eigenvector of off-diagonal matrix
    evals, evecs = np.linalg.eigh(R_off)
    scale = math.sqrt(max(0.0, float(evals[-1])))
    g = evecs[:, -1] * (scale if scale > 0.0 else 1.0)
    if np.linalg.norm(g) == 0.0:
        return np.zeros(n, dtype=np.complex128)

    for _ in range(n_iter):
        g_abs2 = np.abs(g) ** 2
        total_sq = float(np.sum(g_abs2))
        if total_sq <= 1e-30:
            break
        num = R_off @ g
        denom = np.maximum(1e-30, total_sq - g_abs2)
        g_next = num / denom
        # Normalize step against global drift before next iteration
        if np.linalg.norm(g_next) > 0.0:
            g = g_next
    return g


def solve_calibrator_gains(
    R_obs: np.ndarray,
    ant_positions_m: np.ndarray,
    freqs_hz: np.ndarray,
    src_lmn: Sequence[float] | np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    ref_ant: int = 0,
    n_iter: int = 25,
    antenna_order: str = "descending",
    min_diag_power: float = 1e-6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve format-2 complex voltage gains v_obs = g * v from calibrator visibilities.

    Parameters
    ----------
    R_obs:
        Shape (F, N, N) for a single epoch or (T, F, N, N) for a multi-epoch transit,
        indexed in kotekan raw element order specified by ``antenna_order``.
    ant_positions_m:
        Physical ENU coordinates shape (N, 3) indexed by physical antenna 0..N-1.
    freqs_hz:
        Channel center frequencies shape (F,) in Hz.
    src_lmn:
        Calibrator direction cosines (l, m, n) shape (3,) or (T, 3).
    active_mask:
        Optional bool mask shape (N,) in physical antenna order. When omitted, active
        antennas are inferred from positive diagonal power in ``R_obs``.
    ref_ant:
        Physical phase reference antenna index (default 0).
    n_iter:
        WALS off-diagonal iterations per channel.
    antenna_order:
        Element ordering of ``R_obs`` ('descending' matches live RFSoC/kotekan default).

    Returns
    -------
    gains_phys:
        Shape (F, N) complex64 gains in physical antenna order with phase(ref_ant)=0,
        per-channel median active magnitude = 1.0, and inactive antennas set to 0+0j.
    diagnostics:
        Summary dictionary with active indices and off-diagonal fit residuals.
    """
    R_arr = np.asarray(R_obs, dtype=np.complex128)
    if R_arr.ndim == 3:
        R_arr = R_arr[None, ...]
    elif R_arr.ndim != 4:
        raise ValueError(f"Expected R_obs ndim 3 or 4, got {R_arr.ndim}")

    n_epochs, n_freq, n_elem, n_elem2 = R_arr.shape
    if n_elem != n_elem2:
        raise ValueError(f"R_obs matrices must be square, got {n_elem}x{n_elem2}")

    pos = np.asarray(ant_positions_m, dtype=np.float64)
    if pos.shape != (n_elem, 3):
        raise ValueError(f"ant_positions_m must have shape ({n_elem}, 3), got {pos.shape}")

    f_hz = np.asarray(freqs_hz, dtype=np.float64)
    if f_hz.shape != (n_freq,):
        raise ValueError(f"freqs_hz must have shape ({n_freq},), got {f_hz.shape}")

    lmn_arr = np.asarray(src_lmn, dtype=np.float64)
    if lmn_arr.ndim == 1:
        lmn_arr = np.broadcast_to(lmn_arr.reshape(1, 3), (n_epochs, 3))
    elif lmn_arr.shape != (n_epochs, 3):
        raise ValueError(f"src_lmn must have shape (3,) or ({n_epochs}, 3), got {lmn_arr.shape}")

    perm = raw_to_physical_perm(n_elem, antenna_order)
    R_phys = R_arr[:, :, perm[:, None], perm[None, :]]  # (T, F, N, N) in physical order

    # Infer or apply physical active mask
    diag_mean = np.mean(np.real(np.diagonal(R_phys, axis1=-2, axis2=-1)), axis=(0, 1))
    if active_mask is None:
        act = diag_mean > min_diag_power
    else:
        act = np.asarray(active_mask, dtype=bool).reshape(n_elem) & (diag_mean > 0.0)
    act_idx = np.flatnonzero(act)

    if act_idx.size < 2:
        raise ValueError(f"Need at least 2 active antennas to solve gains, got {act_idx.size}")

    ref_idx = int(ref_ant) if act[ref_ant] else int(act_idx[0])
    ref_pos_in_act = int(np.flatnonzero(act_idx == ref_idx)[0])

    gains = np.zeros((n_freq, n_elem), dtype=np.complex64)
    residuals = np.zeros(n_freq, dtype=np.float64)

    # Precompute derotation vectors per epoch: (T, F, N_act)
    pos_act = pos[act_idx]
    for f in range(n_freq):
        R_acc = np.zeros((act_idx.size, act_idx.size), dtype=np.complex128)
        for t in range(n_epochs):
            a_tf = steering_vector(pos_act, f_hz[f : f + 1], lmn_arr[t])[0]
            R_sub = R_phys[t, f][np.ix_(act_idx, act_idx)]
            # R_derot[i, j] = conj(a_i) * R_phys[i, j] * a_j = |s|^2 g_i conj(g_j)
            R_acc += np.conj(a_tf)[:, None] * R_sub * a_tf[None, :]
        R_acc /= float(n_epochs)

        g_sub = _solve_wals_rank1(R_acc, n_iter=n_iter)
        if not np.all(np.isfinite(g_sub)) or np.linalg.norm(g_sub) == 0.0:
            continue

        # Reference phase to ref_idx
        g_ref = g_sub[ref_pos_in_act]
        if abs(g_ref) > 1e-12:
            g_sub *= np.exp(-1j * np.angle(g_ref))

        # Off-diagonal relative Frobenius fit residual (using unnormalized WALS scale)
        R_off = R_acc.copy()
        np.fill_diagonal(R_off, 0.0 + 0.0j)
        model_off = np.outer(g_sub, np.conj(g_sub))
        np.fill_diagonal(model_off, 0.0 + 0.0j)
        denom_norm = float(np.linalg.norm(R_off))
        if denom_norm > 0.0:
            residuals[f] = float(np.linalg.norm(R_off - model_off) / denom_norm)

        # Normalize per-channel median active gain magnitude to 1.0
        med_mag = float(np.median(np.abs(g_sub)))
        if med_mag > 1e-12:
            g_sub /= med_mag

        gains[f, act_idx] = g_sub.astype(np.complex64)

    diagnostics: Dict[str, Any] = {
        "num_epochs": int(n_epochs),
        "num_freq": int(n_freq),
        "num_elements": int(n_elem),
        "ref_ant": int(ref_idx),
        "active_physical_antennas": act_idx.tolist(),
        "median_offdiag_residual": float(np.median(residuals)),
        "max_offdiag_residual": float(np.max(residuals)),
    }
    return gains, diagnostics


def save_gains_atomic(path: Path | str, gains: np.ndarray) -> Path:
    """Atomically write complex64 gains array via temporary file in target directory."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(gains, dtype=np.complex64)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gains_", suffix=".npy", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def reload_kotekan_gains(
    url: str,
    gains_path: Path | str,
    sefd_weights_file: Path | str | None = None,
    gain_weight_mode: str | None = None,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """Trigger kotekan POST /direct_tracker/reload_gains and return JSON reply.

    sefd_weights_file: None keeps the file that the tracker has now, "" turns SEFD weighting
    off. Paths are sent as absolute paths, because kotekan runs in another directory.

    gain_weight_mode ("inverse", "phase_only", or "matched") is forwarded in the POST
    payload so a caller pushing a sefd_weights_file can switch the live tracker to
    "inverse" in the same /reload_gains call (existing YAMLs default to "phase_only").
    """
    payload: Dict[str, Any] = {"gains_file": str(Path(gains_path).resolve())}
    if sefd_weights_file is not None:
        payload["sefd_weights_file"] = (
            str(Path(sefd_weights_file).resolve()) if sefd_weights_file else ""
        )
    if gain_weight_mode is not None:
        payload["gain_weight_mode"] = gain_weight_mode
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.load(resp)


def _embed_into_full_band(
    gains_subband: np.ndarray, first_channel: int, total_channels: int = 672
) -> np.ndarray:
    """Embed subband (F_sub, N) gains into a full (672, N) array for reload_gains."""
    n_sub, n_elem = gains_subband.shape
    if n_sub == total_channels and first_channel == 0:
        return gains_subband
    full = np.zeros((total_channels, n_elem), dtype=np.complex64)
    end = min(total_channels, first_channel + n_sub)
    full[first_channel:end, :] = gains_subband[: end - first_channel, :]
    return full


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Solve CHARTS complex gains from Astron correlation files")
    parser.add_argument("--corr-files", nargs="+", required=True, help="Correlation .bin files (one per epoch)")
    parser.add_argument("--subband", type=int, choices=[0, 1], default=0, help="Subband index (0 or 1)")
    parser.add_argument("--num-freq", type=int, default=336, help="Channels per correlation file")
    parser.add_argument("--num-elements", type=int, default=64, help="Number of elements")
    parser.add_argument("--spacing-m", type=float, default=DEFAULT_SPACING_M, help="Grid spacing (m)")
    parser.add_argument("--antenna-order", default="descending", choices=["descending", "ascending"])
    parser.add_argument("--ref-ant", type=int, default=0, help="Physical reference antenna index")
    parser.add_argument(
        "--src-lmn",
        nargs="+",
        type=float,
        required=True,
        help="Flattened direction cosines l,m,n (3 values or 3*T values matching --corr-files)",
    )
    parser.add_argument("--n-iter", type=int, default=25, help="WALS iterations")
    parser.add_argument("--out", required=True, help="Output (672, 64) complex64 .npy path")
    parser.add_argument("--reload-url", default="", help="Optional kotekan POST reload_gains URL")
    parser.add_argument("--sefd-weights-file", default=None, help="SEFD weights .npy to POST with reload_gains ('' turns SEFD weighting off; default: the tracker keeps its file)")
    parser.add_argument("--gain-weight-mode", default=None, choices=["inverse", "phase_only", "matched"], help="gain_weight_mode to POST with reload_gains")
    args = parser.parse_args(argv)

    epochs = []
    for cf in args.corr_files:
        frames = read_corr_bin(cf, num_freq=args.num_freq, num_elements=args.num_elements)
        epochs.append(np.mean(frames, axis=0))
    R_obs = np.stack(epochs, axis=0)

    lmn = np.asarray(args.src_lmn, dtype=np.float64)
    if lmn.size == 3:
        lmn = np.broadcast_to(lmn.reshape(1, 3), (len(epochs), 3))
    elif lmn.size == 3 * len(epochs):
        lmn = lmn.reshape(len(epochs), 3)
    else:
        raise SystemExit(f"--src-lmn needs 3 or {3 * len(epochs)} floats, got {lmn.size}")

    first_chan = 0 if args.subband == 0 else 336
    freqs_hz = DEFAULT_FREQS_MHZ[first_chan : first_chan + args.num_freq] * 1.0e6
    pos = charts_grid_positions(args.num_elements, spacing_m=args.spacing_m)

    gains_sub, diag = solve_calibrator_gains(
        R_obs=R_obs,
        ant_positions_m=pos,
        freqs_hz=freqs_hz,
        src_lmn=lmn,
        ref_ant=args.ref_ant,
        n_iter=args.n_iter,
        antenna_order=args.antenna_order,
    )
    gains_full = _embed_into_full_band(gains_sub, first_channel=first_chan, total_channels=len(DEFAULT_FREQS_MHZ))
    saved = save_gains_atomic(args.out, gains_full)
    diag["saved_path"] = str(saved)
    if args.reload_url:
        diag["reload_reply"] = reload_kotekan_gains(
            args.reload_url,
            saved,
            sefd_weights_file=args.sefd_weights_file,
            gain_weight_mode=args.gain_weight_mode,
        )
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
