"""Unit tests for charts/scripts/solve_cal_gains.py CLI reload wiring."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import struct
import sys
import threading

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "charts" / "scripts"))

import solve_cal_gains as scg  # noqa: E402


def _pack_astron_frame(R: np.ndarray, block_size: int = 2) -> bytes:
    """Pack Hermitian R (F, N, N) into rawFileWrite Astron correlation bytes (S = conj(R))."""
    n_freq, n_elem, _ = R.shape
    n_rec = n_elem // block_size
    n_blocks = n_rec * (n_rec + 1) // 2
    out = np.zeros((n_freq, n_blocks, 4, 2), dtype=np.int32)
    ry, rx = np.tril_indices(n_rec)
    pairs = ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3))
    for py, px, k in pairs:
        ey = 2 * ry + py
        ex = 2 * rx + px
        val = R[:, ey, ex]
        out[:, :, k, 0] = np.rint(val.real).astype(np.int32)
        out[:, :, k, 1] = np.rint(-val.imag).astype(np.int32)
    return struct.pack("<I", 0) + out.tobytes()


class _RecordingServer:
    def __init__(self) -> None:
        self.payloads: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                nbytes = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                parent.payloads.append(body)
                reply = json.dumps({"status": "ok", "gains_generation": len(parent.payloads)})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(reply.encode("utf-8"))

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._srv = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_port}/direct_tracker/reload_gains"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_RecordingServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def _write_synthetic_corr(path: Path, n_freq: int = 4, n_elem: int = 4) -> None:
    freqs_hz = scg.DEFAULT_FREQS_MHZ[:n_freq] * 1.0e6
    pos = scg.charts_grid_positions(n_elem)
    a = scg.steering_vector(pos, freqs_hz, [0.1, -0.05, np.sqrt(1.0 - 0.1**2 - 0.05**2)])
    g_phys = np.array([1.0, 1.2 * np.exp(0.4j), 0.8 * np.exp(-0.6j), 1.1 * np.exp(1.1j)])
    ga = a * g_phys[None, :]
    R_phys = 1.0e4 * ga[:, :, None] * np.conj(ga)[:, None, :] + 100.0 * np.eye(n_elem)[None]
    # Descending raw order (raw = n_elem - 1 - phys)
    perm = np.arange(n_elem - 1, -1, -1)
    R_raw = R_phys[:, perm[:, None], perm[None, :]]
    path.write_bytes(_pack_astron_frame(R_raw))


def test_main_forwards_sefd_weights_file_and_gain_weight_mode(tmp_path: Path) -> None:
    corr_path = tmp_path / "corr_0000000.bin"
    out_path = tmp_path / "solved_gains.npy"
    sefd_path = tmp_path / "sefd_weights.npy"
    _write_synthetic_corr(corr_path)

    with _RecordingServer() as srv:
        rc = scg.main(
            [
                "--corr-files",
                str(corr_path),
                "--num-freq",
                "4",
                "--num-elements",
                "4",
                "--src-lmn",
                "0.1",
                "-0.05",
                str(np.sqrt(1.0 - 0.1**2 - 0.05**2)),
                "--out",
                str(out_path),
                "--reload-url",
                srv.url,
                "--sefd-weights-file",
                str(sefd_path),
                "--gain-weight-mode",
                "inverse",
            ]
        )

    assert rc == 0
    assert out_path.exists()
    assert len(srv.payloads) == 1
    body = srv.payloads[0]
    assert body["gains_file"] == str(out_path.resolve())
    assert body["sefd_weights_file"] == str(sefd_path.resolve())
    assert body["gain_weight_mode"] == "inverse"


def test_reload_sefd_path_is_absolute_or_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with _RecordingServer() as srv:
        scg.reload_kotekan_gains(srv.url, "gains.npy", sefd_weights_file="sefd.npy")
        scg.reload_kotekan_gains(srv.url, "gains.npy", sefd_weights_file="")
        scg.reload_kotekan_gains(srv.url, "gains.npy")

    absolute, off, keep = srv.payloads
    assert absolute["sefd_weights_file"] == str((tmp_path / "sefd.npy").resolve())
    assert off["sefd_weights_file"] == ""
    assert "sefd_weights_file" not in keep


def test_main_omits_optional_reload_fields_when_unset(tmp_path: Path) -> None:
    corr_path = tmp_path / "corr_0000000.bin"
    out_path = tmp_path / "solved_gains.npy"
    _write_synthetic_corr(corr_path)

    with _RecordingServer() as srv:
        rc = scg.main(
            [
                "--corr-files",
                str(corr_path),
                "--num-freq",
                "4",
                "--num-elements",
                "4",
                "--src-lmn",
                "0.1",
                "-0.05",
                str(np.sqrt(1.0 - 0.1**2 - 0.05**2)),
                "--out",
                str(out_path),
                "--reload-url",
                srv.url,
            ]
        )

    assert rc == 0
    assert len(srv.payloads) == 1
    body = srv.payloads[0]
    assert body["gains_file"] == str(out_path.resolve())
    assert "sefd_weights_file" not in body
    assert "gain_weight_mode" not in body
