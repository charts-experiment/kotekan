#!/usr/bin/env python3
"""Black-box tests for the combined correlator + beamformer-to-pirate pipeline and launcher.

Covers:
- Static config validation (validate_charts_configs.py and check_configs.sh)
- Correlator product parity between 64antennas_corr_beamform_pirate.yaml and
  64antennas_corr_triggered_baseband.yaml
- pirate_live.py live --config filling the combined config (and default mode unchanged)
- charts/run_node_pirate.sh unsafe-start refusals and dry-run behaviour
- Baseband buffer, staging, metadata pool, and CPU affinity capacity checks
- Manual hardware verification helper (--manual-check)

Run automated CPU tests with:
  ~/charts-utils/.venv/bin/python -m pytest charts/tests/check_corr_pirate_run.py -q
  or:
  ~/charts-utils/.venv/bin/python charts/tests/check_corr_pirate_run.py
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]

try:
    import charts_constants as cc
except ModuleNotFoundError:
    fallback = Path.home() / "charts-constants"
    if fallback.is_dir():
        sys.path.insert(0, str(fallback))
        import charts_constants as cc
    else:
        raise

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "charts" / "ci"))
from node_smoke_check import evaluate, walk  # noqa: E402
from test_charts.sim.packet_loss import NativeChartsMetadata  # noqa: E402

COMBINED_CONFIG = REPO / "charts" / "config" / "64antennas_corr_beamform_pirate.yaml"
CORR_CONFIG = REPO / "charts" / "config" / "64antennas_corr_triggered_baseband.yaml"
PIRATE_CONFIG = REPO / "charts" / "config" / "64antennas_beamform_pirate.yaml"
PIRATE_LIVE = REPO / "charts" / "scripts" / "pirate_live.py"
LAUNCHER = REPO / "charts" / "run_node_pirate.sh"
VALIDATE_SCRIPT = REPO / "charts" / "ci" / "validate_charts_configs.py"
CHECK_CONFIGS_SH = REPO / "charts" / "ci" / "check_configs.sh"
KOTEKAN_BIN = REPO / "build" / "kotekan" / "kotekan"

SPECTRA_PER_SECOND = round(1.0 / float(cc.DELTA_TIME))
EXPECTED_INTEGRATION_SPECTRA = 3_072_000
EXPECTED_MAX_BASEBAND_SECONDS = 10
EXPECTED_MAX_DUMP_SAMPLES = EXPECTED_MAX_BASEBAND_SECONDS * SPECTRA_PER_SECOND
PLACEHOLDER = "FILL"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _make_synthetic_weights(weights_dir: Path, num_beams: int = 256) -> Path:
    """Create a minimal valid weights_fine_shard{0,1}.{npy,json} + directions.json fixture."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    angles = np.linspace(0.0, 2.0 * np.pi, num_beams, endpoint=False)
    radii = np.linspace(0.05, 0.45, num_beams)
    directions = [[round(float(r * np.cos(a)), 6), round(float(r * np.sin(a)), 6)]
                  for r, a in zip(radii, angles)]
    dir_path = weights_dir / "directions.json"
    dir_path.write_text(json.dumps({"directions": directions}, indent=2) + "\n")
    dir_sha = _sha256_file(dir_path)

    dummy_arr = rng.standard_normal((1, 1, 1)).astype(np.float32)
    for shard in (0, 1):
        npy_path = weights_dir / f"weights_fine_shard{shard}.npy"
        np.save(npy_path, dummy_arr)
        desc = {
            "format": "charts_beamformer_weights",
            "mode": "fine",
            "shard": shard,
            "shape": [num_beams, int(cc.UPCHANNELIZED_N_FREQ) // 2, 64],
            "beams": {"defined": num_beams},
            "inputs": {
                "directions": str(dir_path),
                "directions_sha256": dir_sha,
            },
        }
        (weights_dir / f"weights_fine_shard{shard}.json").write_text(
            json.dumps(desc, indent=2) + "\n"
        )
    return weights_dir


def _make_synthetic_probe(out_dir: Path, n_frames: int = 5, spectra_per_frame: int = 15360) -> None:
    """Write synthetic shard-0 exposure probe records (NativeChartsMetadata + dummy payload)."""
    probe_dir = out_dir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    base_unix_us = 1_766_900_000_000_000
    base_seq = 1_000_000
    payload = bytes(48 * 336)
    for i in range(n_frames):
        seq = base_seq + i * spectra_per_frame
        time0_us = base_unix_us + round(seq * 10.0 / 3.0)
        meta = NativeChartsMetadata()
        meta.frame_counter = i
        meta.fpga_seq_num = seq
        meta.timestamp_step = 1
        meta.time0_fpga = time0_us
        meta.nfreq = 336
        raw = struct.pack("=I", ct.sizeof(meta)) + bytes(meta) + payload
        (probe_dir / f"exposure.shard0_{i:07d}.bin").write_bytes(raw)


def _find_placeholders(node, path: str = "") -> list[str]:
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            found.extend(_find_placeholders(v, f"{path}/{k}"))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found.extend(_find_placeholders(v, f"{path}/{i}"))
    elif node == PLACEHOLDER:
        found.append(path)
    return found


def _env_with_python_bin(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    py_dir = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
    return env


def _run_check_config(config_path: Path) -> subprocess.CompletedProcess:
    if not KOTEKAN_BIN.is_file():
        raise AssertionError(f"kotekan binary not found at {KOTEKAN_BIN}")
    return subprocess.run(
        [str(KOTEKAN_BIN), "--check-config", "-c", str(config_path)],
        cwd=REPO,
        env=_env_with_python_bin(),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _make_sudo_stub(stub_dir: Path, log_file: Path) -> Path:
    stub_dir.mkdir(parents=True, exist_ok=True)
    sudo_path = stub_dir / "sudo"
    sudo_path.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log_file}"\n'
        "exit 99\n"
    )
    sudo_path.chmod(sudo_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return sudo_path


def _sum_pool_frames(cfg: dict, pool_name: str) -> int:
    total = 0
    for _, block in cfg.items():
        if isinstance(block, dict) and "kotekan_buffer" in block:
            if block.get("metadata_pool") == pool_name:
                total += int(evaluate(cfg, block["num_frames"]))
    return total


class TestCorrPirateRun(unittest.TestCase):
    """Automated local-CPU tests for the combined correlator + pirate config and launcher."""

    def test_static_config_validation(self):
        self.assertTrue(
            COMBINED_CONFIG.is_file(),
            f"missing combined config: {COMBINED_CONFIG}",
        )
        res_all = subprocess.run(
            [sys.executable, str(VALIDATE_SCRIPT)],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            res_all.returncode,
            0,
            f"validate_charts_configs.py failed:\n{res_all.stdout}\n{res_all.stderr}",
        )
        res_one = subprocess.run(
            [sys.executable, str(VALIDATE_SCRIPT), str(COMBINED_CONFIG)],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            res_one.returncode,
            0,
            f"validate_charts_configs.py failed on combined config:\n"
            f"{res_one.stdout}\n{res_one.stderr}",
        )
        self.assertTrue(
            KOTEKAN_BIN.is_file(),
            f"kotekan binary not found at {KOTEKAN_BIN}",
        )
        res_chk = subprocess.run(
            ["bash", str(CHECK_CONFIGS_SH), str(KOTEKAN_BIN)],
            cwd=REPO,
            env=_env_with_python_bin(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            res_chk.returncode,
            0,
            f"check_configs.sh failed:\n{res_chk.stdout}\n{res_chk.stderr}",
        )
        self.assertIn(COMBINED_CONFIG.name, [p.name for p in (REPO / "charts/config").glob("*.yaml")])

    def test_correlator_product_parity(self):
        self.assertTrue(COMBINED_CONFIG.is_file(), f"missing {COMBINED_CONFIG}")
        comb = yaml.safe_load(COMBINED_CONFIG.read_text())
        corr = yaml.safe_load(CORR_CONFIG.read_text())

        comb_spectra = int(evaluate(comb, comb["integration_frames"])) * int(
            evaluate(comb, comb["samples_per_data_set"])
        )
        corr_spectra = int(evaluate(corr, corr["integration_frames"])) * int(
            evaluate(corr, corr["samples_per_data_set"])
        )
        self.assertEqual(comb_spectra, EXPECTED_INTEGRATION_SPECTRA)
        self.assertEqual(comb_spectra, corr_spectra)
        self.assertEqual(int(evaluate(comb, comb["samples_per_data_set"])), 15360)
        self.assertEqual(int(evaluate(comb, comb["integration_frames"])), 200)

        for shard in (0, 1):
            for buf_prefix in ("host_correlation_buffer", "integrated_correlation_buffer"):
                bname = f"{buf_prefix}_{shard}"
                self.assertIn(bname, comb, f"missing buffer {bname} in combined config")
                self.assertEqual(
                    int(evaluate(comb, comb[bname]["frame_size"])),
                    int(evaluate(corr, corr[bname]["frame_size"])),
                    f"frame_size mismatch for {bname}",
                )

            wname = f"raw_file_write_{shard}"
            self.assertIn(wname, comb, f"missing stage {wname} in combined config")
            self.assertEqual(comb[wname]["file_name"], f"corr_freq_{shard}")
            self.assertEqual(comb[wname]["file_name"], corr[wname]["file_name"])
            self.assertEqual(comb[wname]["file_ext"], corr[wname]["file_ext"])
            self.assertEqual(
                int(evaluate(comb, comb[wname]["num_frames_per_file"])),
                int(evaluate(corr, corr[wname]["num_frames_per_file"])),
            )
            self.assertEqual(
                int(evaluate(comb, comb[wname]["exit_after_n_files"])),
                int(evaluate(corr, corr[wname]["exit_after_n_files"])),
            )

            # GPU buffer_depth must be a literal integer 3 (not a string expression).
            gpu_stage = comb["gpu"][f"gpu_{shard}"]
            self.assertIs(type(gpu_stage["buffer_depth"]), int)
            self.assertEqual(gpu_stage["buffer_depth"], 3)

            cmds = gpu_stage["commands"]
            names = [c["name"] for c in cmds]
            idx_bf = names.index("cudaChartsBeamformerCommand")
            idx_shuf = names.index("cudaShuffleAstron")
            idx_corr = names.index("cudaCorrelatorAstron")
            idx_sync = names.index("cudaSyncOutput")
            self.assertLess(idx_bf, idx_shuf)
            self.assertLess(idx_shuf, idx_corr)
            self.assertLess(idx_corr, idx_sync)
            self.assertEqual(cmds[idx_shuf].get("cuda_stream"), 2)
            self.assertEqual(cmds[idx_corr].get("cuda_stream"), 2)
            self.assertEqual(
                cmds[idx_shuf].get("gpu_mem_voltage"), f"charts.voltage.shard{shard}"
            )
            corr_mem = cmds[idx_corr].get("gpu_mem_correlation_matrix")
            d2h_corr = [
                c
                for c in cmds[idx_sync + 1 :]
                if c["name"] == "cudaOutputData" and c.get("gpu_mem") == corr_mem
            ]
            self.assertEqual(len(d2h_corr), 1, f"missing visibility cudaOutputData on gpu_{shard}")
            self.assertEqual(d2h_corr[0].get("cuda_stream"), 1)

            # Pirate sender fault-isolation and no hardcoded addresses.
            ps = comb[f"pirate_send_{shard}"]
            self.assertIs(ps.get("drop_frames"), True)
            self.assertEqual(ps.get("send_timeout"), 5)
            for addr_key in ("server_ip", "local_ip", "server_port"):
                self.assertEqual(ps.get(addr_key), PLACEHOLDER)

    def test_pirate_live_fills_combined_config(self):
        self.assertTrue(COMBINED_CONFIG.is_file(), f"missing {COMBINED_CONFIG}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_synthetic_weights(root / "weights", num_beams=256)
            out_dir = root / "run_out"
            _make_synthetic_probe(out_dir)
            antennas = list(range(11))
            res = subprocess.run(
                [
                    sys.executable,
                    str(PIRATE_LIVE),
                    "live",
                    "--config",
                    str(COMBINED_CONFIG),
                    "--out",
                    str(out_dir),
                    "--weights-dir",
                    str(weights_dir),
                    "--signal-antennas",
                    ",".join(map(str, antennas)),
                    "--server-ip",
                    "192.0.2.1",
                    "--local-ip",
                    "192.0.2.2",
                    "--port",
                    "5000",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"pirate_live.py live --config failed:\n{res.stdout}\n{res.stderr}",
            )
            live_yaml = out_dir / "live.yaml"
            self.assertTrue(live_yaml.is_file(), "live.yaml was not created")
            cfg = yaml.safe_load(live_yaml.read_text())

            self.assertEqual(_find_placeholders(cfg), [], "unfilled placeholders remain in live.yaml")

            expected_dir = str(out_dir.resolve())
            for parent, key in walk(cfg):
                if key in ("output_dir", "base_dir", "root_path"):
                    self.assertEqual(
                        parent[key],
                        expected_dir,
                        f"{key} is {parent[key]!r}, expected {expected_dir!r}",
                    )

            ranges = []
            for shard in (0, 1):
                ps = cfg[f"pirate_send_{shard}"]
                self.assertEqual(ps["server_ip"], "192.0.2.1")
                self.assertEqual(ps["local_ip"], "192.0.2.2")
                self.assertEqual(ps["server_port"], 5000)
                lo, hi = ps["freq_channel_range"]
                self.assertLess(lo, hi)
                ranges.append((lo, hi))
            ranges.sort()
            self.assertLessEqual(
                ranges[0][1],
                ranges[1][0],
                f"pirate_send freq_channel_range overlaps: {ranges}",
            )

            chk = _run_check_config(live_yaml)
            self.assertEqual(
                chk.returncode,
                0,
                f"kotekan --check-config failed on live.yaml:\n{chk.stdout}\n{chk.stderr}",
            )

    def test_pirate_live_unchanged_without_config(self):
        """Running pirate_live.py without --config produces byte-identical probe.yaml and live.yaml."""
        base_ref = subprocess.run(
            ["git", "show", "origin/kotekan_charts_next:charts/scripts/pirate_live.py"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        if base_ref.returncode != 0:
            self.skipTest("origin/kotekan_charts_next baseline not available in git")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_synthetic_weights(root / "weights", num_beams=256)
            out_dir = root / "run_out"
            probe_argv = [
                "probe",
                "--out",
                str(out_dir),
                "--weights-dir",
                str(weights_dir),
                "--signal-antennas",
                "0,1,2,3",
            ]
            live_argv = [
                "live",
                "--out",
                str(out_dir),
                "--weights-dir",
                str(weights_dir),
                "--signal-antennas",
                "0,1,2,3",
                "--server-ip",
                "192.0.2.1",
                "--local-ip",
                "192.0.2.2",
                "--port",
                "5000",
            ]

            # Run baseline pirate_live.py in-process (loaded from git ref, pointing at REPO).
            baseline_file = root / "baseline_pirate_live.py"
            baseline_file.write_text(base_ref.stdout)
            scripts_dir = str(REPO / "charts" / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            spec = importlib.util.spec_from_file_location("baseline_pirate_live", baseline_file)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.REPO = REPO
            mod.BASE = PIRATE_CONFIG

            mod.main(probe_argv)
            expected_probe = (out_dir / "probe.yaml").read_bytes()
            _make_synthetic_probe(out_dir)
            mod.main(live_argv)
            expected_live = (out_dir / "live.yaml").read_bytes()

            # Clean generated YAMLs and run current pirate_live.py against the same out_dir.
            (out_dir / "probe.yaml").unlink()
            (out_dir / "live.yaml").unlink()
            (out_dir / "live.json").unlink()

            r_probe = subprocess.run(
                [sys.executable, str(PIRATE_LIVE), *probe_argv],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_probe.returncode, 0, f"probe failed:\n{r_probe.stderr}")
            actual_probe = (out_dir / "probe.yaml").read_bytes()

            r_live = subprocess.run(
                [sys.executable, str(PIRATE_LIVE), *live_argv],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_live.returncode, 0, f"live failed:\n{r_live.stderr}")
            actual_live = (out_dir / "live.yaml").read_bytes()

            self.assertEqual(actual_probe, expected_probe, "probe.yaml changed without --config")
            self.assertEqual(actual_live, expected_live, "live.yaml changed without --config")

    def test_launcher_refuses_unsafe_starts(self):
        self.assertTrue(LAUNCHER.is_file(), f"missing launcher: {LAUNCHER}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_synthetic_weights(root / "weights", num_beams=256)
            sudo_log = root / "sudo.log"
            stub_dir = root / "bin"
            _make_sudo_stub(stub_dir, sudo_log)

            base_env = _env_with_python_bin()
            base_env["PATH"] = f"{stub_dir}:{base_env['PATH']}"
            for var in (
                "CHARTS_PIRATE_SERVER_IP",
                "CHARTS_PIRATE_LOCAL_IP",
                "CHARTS_PIRATE_PORT",
                "CHARTS_BEAM_WEIGHTS",
            ):
                base_env.pop(var, None)

            def assert_refused(res: subprocess.CompletedProcess, out_dir: Path, expected_files: set[str], label: str):
                self.assertEqual(
                    res.returncode,
                    2,
                    f"{label}: expected exit 2, got {res.returncode}\n"
                    f"stdout={res.stdout!r}\nstderr={res.stderr!r}",
                )
                self.assertTrue(res.stderr.strip(), f"{label}: expected error message on stderr")
                self.assertFalse(
                    sudo_log.exists() and sudo_log.read_text().strip(),
                    f"{label}: sudo was called: {sudo_log.read_text() if sudo_log.exists() else ''}",
                )
                actual_files = {p.name for p in out_dir.iterdir()} if out_dir.exists() else set()
                self.assertEqual(
                    actual_files,
                    expected_files,
                    f"{label}: output directory modified: {actual_files} != {expected_files}",
                )

            # (a) running as root (simulated safely with fakeroot so EUID == 0)
            fakeroot = shutil.which("fakeroot")
            self.assertIsNotNone(fakeroot, "fakeroot is required to test EUID==0 refusal safely")
            out_root = root / "out_root"
            res_root = subprocess.run(
                [
                    fakeroot,
                    "bash",
                    str(LAUNCHER),
                    "-w",
                    str(weights_dir),
                    "-s",
                    "192.0.2.1",
                    "-l",
                    "192.0.2.2",
                    "-P",
                    "5000",
                    "-o",
                    str(out_root),
                    "-a",
                    "0,1,2,3",
                    "-p",
                    sys.executable,
                    "-n",
                ],
                cwd=REPO,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert_refused(res_root, out_root, set(), "as-root")

            # (b) non-empty output directory
            out_nonempty = root / "out_nonempty"
            out_nonempty.mkdir()
            (out_nonempty / "keep.txt").write_text("existing\n")
            res_nonempty = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "-w",
                    str(weights_dir),
                    "-s",
                    "192.0.2.1",
                    "-l",
                    "192.0.2.2",
                    "-P",
                    "5000",
                    "-o",
                    str(out_nonempty),
                    "-a",
                    "0,1,2,3",
                    "-p",
                    sys.executable,
                    "-n",
                ],
                cwd=REPO,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert_refused(res_nonempty, out_nonempty, {"keep.txt"}, "non-empty-outdir")

            # (c1) missing weights directory
            out_noweights = root / "out_noweights"
            res_noweights = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "-w",
                    str(root / "does_not_exist"),
                    "-s",
                    "192.0.2.1",
                    "-l",
                    "192.0.2.2",
                    "-P",
                    "5000",
                    "-o",
                    str(out_noweights),
                    "-a",
                    "0,1,2,3",
                    "-p",
                    sys.executable,
                    "-n",
                ],
                cwd=REPO,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert_refused(res_noweights, out_noweights, set(), "missing-weights")

            # (c2) missing pirate address
            out_noaddr = root / "out_noaddr"
            res_noaddr = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "-w",
                    str(weights_dir),
                    "-o",
                    str(out_noaddr),
                    "-a",
                    "0,1,2,3",
                    "-p",
                    sys.executable,
                    "-n",
                ],
                cwd=REPO,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert_refused(res_noaddr, out_noaddr, set(), "missing-pirate-address")

            # (d) dummy process named 'kotekan' exists (never touch a real kotekan)
            dummy_kotekan = root / "kotekan"
            dummy_kotekan.write_text("#!/bin/sh\nsleep 30\n")
            dummy_kotekan.chmod(0o755)
            out_running = root / "out_running"
            proc = subprocess.Popen([str(dummy_kotekan)])
            try:
                time.sleep(0.2)
                res_running = subprocess.run(
                    [
                        "bash",
                        str(LAUNCHER),
                        "-w",
                        str(weights_dir),
                        "-s",
                        "192.0.2.1",
                        "-l",
                        "192.0.2.2",
                        "-P",
                        "5000",
                        "-o",
                        str(out_running),
                        "-a",
                        "0,1,2,3",
                        "-p",
                        sys.executable,
                    ],
                    cwd=REPO,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert_refused(res_running, out_running, set(), "kotekan-already-running")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    def test_launcher_dry_run(self):
        self.assertTrue(LAUNCHER.is_file(), f"missing launcher: {LAUNCHER}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_synthetic_weights(root / "weights", num_beams=256)
            sudo_log = root / "sudo.log"
            stub_dir = root / "bin"
            _make_sudo_stub(stub_dir, sudo_log)
            out_dir = root / "dry_out"

            env = _env_with_python_bin()
            env["PATH"] = f"{stub_dir}:{env['PATH']}"

            res = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "-n",
                    "-w",
                    str(weights_dir),
                    "-s",
                    "192.0.2.1",
                    "-l",
                    "192.0.2.2",
                    "-P",
                    "5000",
                    "-o",
                    str(out_dir),
                    "-a",
                    "0,1,2,3",
                    "-p",
                    sys.executable,
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"dry run failed:\nstdout={res.stdout}\nstderr={res.stderr}",
            )
            probe_yaml = out_dir / "probe.yaml"
            self.assertTrue(probe_yaml.is_file(), "dry run did not write probe.yaml")
            self.assertFalse(
                sudo_log.exists() and sudo_log.read_text().strip(),
                f"sudo was called during dry run: {sudo_log.read_text() if sudo_log.exists() else ''}",
            )
            chk = _run_check_config(probe_yaml)
            self.assertEqual(
                chk.returncode,
                0,
                f"kotekan --check-config failed on probe.yaml:\n{chk.stdout}\n{chk.stderr}",
            )

    def test_baseband_capacity(self):
        self.assertTrue(COMBINED_CONFIG.is_file(), f"missing {COMBINED_CONFIG}")
        base_cfg = yaml.safe_load(COMBINED_CONFIG.read_text())

        def verify_capacity(cfg: dict, label: str, expected_antennas: list[int] | None = None):
            spectra_per_sec = float(evaluate(cfg, cfg["spectra_per_second"]))
            self.assertEqual(round(spectra_per_sec), SPECTRA_PER_SECOND, label)
            samples_per_ds = int(evaluate(cfg, cfg["samples_per_data_set"]))
            bb_cap = cfg["baseband_capture"]
            bb_save = cfg["baseband_save"]

            max_dump_samples = int(evaluate(cfg, bb_cap["max_dump_samples"]))
            self.assertEqual(
                max_dump_samples,
                EXPECTED_MAX_DUMP_SAMPLES,
                f"{label}: max_dump_samples={max_dump_samples} != {EXPECTED_MAX_DUMP_SAMPLES}",
            )

            history_frames = int(evaluate(cfg, bb_cap["num_frames_buffer"]))
            self.assertGreaterEqual(
                history_frames * samples_per_ds,
                max_dump_samples + samples_per_ds,
                f"{label}: history ({history_frames}*{samples_per_ds}) too short for 10s + 1 frame",
            )
            for shard in (0, 1):
                raw_frames = int(evaluate(cfg, cfg[f"network_capture_buf_{shard}"]["num_frames"]))
                self.assertLess(
                    history_frames,
                    raw_frames,
                    f"{label}: history_frames ({history_frames}) must be < raw frames ({raw_frames})",
                )

            out_spectra_per_frame = int(evaluate(cfg, bb_cap["output_spectra_per_frame"]))
            needed_staging = math.ceil(max_dump_samples / out_spectra_per_frame)
            for shard in (0, 1):
                staging_frames = int(
                    evaluate(cfg, cfg[f"baseband_output_buffer_{shard}"]["num_frames"])
                )
                self.assertGreaterEqual(
                    staging_frames,
                    needed_staging,
                    f"{label}: staging_frames ({staging_frames}) < ceil({max_dump_samples}/{out_spectra_per_frame})={needed_staging}",
                )

            pool_objs = int(evaluate(cfg, cfg["main_pool"]["num_metadata_objects"]))
            needed_pool_objs = _sum_pool_frames(cfg, "main_pool")
            self.assertGreaterEqual(
                pool_objs,
                needed_pool_objs,
                f"{label}: main_pool.num_metadata_objects ({pool_objs}) < summed buffer frames ({needed_pool_objs})",
            )

            global_aff = set(cfg["cpu_affinity"])
            self.assertNotIn(10, global_aff, f"{label}: core 10 must not be in global cpu_affinity")
            self.assertNotIn(11, global_aff, f"{label}: core 11 must not be in global cpu_affinity")
            self.assertEqual(
                sorted(bb_cap["cpu_affinity"]),
                [10, 11],
                f"{label}: baseband_capture.cpu_affinity should be [10, 11]",
            )

            if expected_antennas is not None:
                self.assertEqual(
                    int(evaluate(cfg, cfg["num_saved_antennas"])),
                    len(expected_antennas),
                    f"{label}: num_saved_antennas mismatch",
                )
                self.assertEqual(
                    bb_cap["selected_antennas"],
                    expected_antennas,
                    f"{label}: baseband_capture.selected_antennas mismatch",
                )
                self.assertEqual(
                    bb_save["selected_antennas"],
                    expected_antennas,
                    f"{label}: baseband_save.selected_antennas mismatch",
                )

        verify_capacity(base_cfg, "base-combined-config")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = _make_synthetic_weights(root / "weights", num_beams=256)
            for n_ant in (11, 18):
                antennas = list(range(n_ant))
                out_dir = root / f"run_{n_ant}"
                _make_synthetic_probe(out_dir)
                res = subprocess.run(
                    [
                        sys.executable,
                        str(PIRATE_LIVE),
                        "live",
                        "--config",
                        str(COMBINED_CONFIG),
                        "--out",
                        str(out_dir),
                        "--weights-dir",
                        str(weights_dir),
                        "--signal-antennas",
                        ",".join(map(str, antennas)),
                        "--server-ip",
                        "192.0.2.1",
                        "--local-ip",
                        "192.0.2.2",
                        "--port",
                        "5000",
                    ],
                    cwd=REPO,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"live --config failed for {n_ant} antennas:\n{res.stderr}",
                )
                live_cfg = yaml.safe_load((out_dir / "live.yaml").read_text())
                verify_capacity(live_cfg, f"live-{n_ant}-antennas", expected_antennas=antennas)


# -----------------------------------------------------------------------------
# Manual hardware verification procedure (live run, pirate failover, 10 s baseband)
# -----------------------------------------------------------------------------

def _fetch_text(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_prometheus_counters(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def run_manual_live_check(out_dir: Path, base_url: str, wait_minutes: float) -> int:
    """Manual hardware check: 30-min live run metrics, GPU profile, file cadence, pirate drops."""
    print("=== MANUAL HARDWARE CHECK: LIVE RUN ===")
    print(f"Run directory: {out_dir}")
    print(f"REST base URL: {base_url}")
    print("Prerequisites: production kotekan stopped by user, pirate listening,")
    print("and launcher started >= 2 minutes ago so startup losses are over.")
    ok = True

    m0 = _parse_prometheus_counters(_fetch_text(f"{base_url}/metrics"))
    if wait_minutes > 0:
        print(f"Waiting {wait_minutes:.1f} min between /metrics samples...")
        time.sleep(wait_minutes * 60.0)
    m1 = _parse_prometheus_counters(_fetch_text(f"{base_url}/metrics"))

    # Check pirate_send dropped counters unchanged between samples.
    pirate_drop_keys = [k for k in m1 if "pirate_send" in k and "drop" in k]
    if not pirate_drop_keys:
        print("FAIL: no pirate_send dropped counters found in /metrics")
        ok = False
    else:
        for k in sorted(pirate_drop_keys):
            delta = m1.get(k, 0.0) - m0.get(k, 0.0)
            status = "PASS" if delta == 0 else "FAIL"
            print(f"{status}: {k} delta={delta}")
            if delta != 0:
                ok = False

    # Check GPU profile utilisation < 0.4 per shard.
    for shard in (0, 1):
        prof = json.loads(_fetch_text(f"{base_url}/gpu_profile/gpu/gpu_{shard}"))
        # Sum average utilisation / kernel time fraction reported by /gpu_profile.
        util = float(prof.get("total_utilization", prof.get("utilization", -1.0)))
        if util < 0:
            print(f"INFO: /gpu_profile/gpu/gpu_{shard} keys={sorted(prof.keys())} (verify util < 0.4)")
        else:
            status = "PASS" if util < 0.4 else "FAIL"
            print(f"{status}: gpu_{shard} kernel utilisation = {util:.3f} (limit < 0.4)")
            if util >= 0.4:
                ok = False

    # Check correlator files with charts-utils discover_gpu_corr_frame_groups.
    try:
        from charts_utils.io import discover_gpu_corr_frame_groups  # type: ignore
        groups = discover_gpu_corr_frame_groups(str(out_dir))
        print(f"PASS: discover_gpu_corr_frame_groups found {len(groups)} groups")
        files0 = sorted(out_dir.glob("corr_freq_0_*.bin"))
        if len(files0) >= 3:
            mtimes = [f.stat().st_mtime for f in files0]
            periods = [b - a for a, b in zip(mtimes, mtimes[1:])]
            med = statistics.median(periods)
            in_tol = abs(med - 10.24) <= 0.01 * 10.24
            print(f"{'PASS' if in_tol else 'FAIL'}: median corr_freq_0 period = {med:.3f} s (target 10.24 s +/- 1%)")
            if not in_tol:
                ok = False
        else:
            print(f"FAIL: fewer than 3 corr_freq_0_*.bin files in {out_dir}")
            ok = False
    except Exception as exc:
        print(f"FAIL: charts-utils reader check failed: {exc}")
        ok = False

    print("MANUAL CONFIRMATION REQUIRED: confirm pirate receiver reports both shards.")
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def print_manual_procedures() -> int:
    print(
        """Manual hardware procedures (run only when production kotekan is stopped by the user):

1. Live run (30 min):
   - Start pirate receiver on the pirate host.
   - Start combined pipeline with charts/run_node_pirate.sh.
   - Wait 2 min, then run:
     python3 charts/tests/check_corr_pirate_run.py --manual-check live --out-dir <RUN_DIR> --wait-minutes 30
   - Pass criteria: lost+missed packets < 1e-3 per port; GPU kernel utilisation < 0.4 per shard;
     median file period 10.24 s within 1%; pirate_send dropped counters unchanged; pirate reports both shards.

2. Pirate receiver outage survival (5 min during live run):
   - Stop pirate receiver for 5 min, then restart it.
   - Pass criteria: corr_freq_{0,1}_*.bin sequence has no gap; pirate sending resumes without restarting kotekan.

3. 10 s triggered baseband capture (during live run):
   - Run twice:
       charts/trigger_baseband.py --duration 10 --wait
       charts/trigger_baseband.py --duration 10 --mode previous --wait
   - Pass criteria: both events end 'done'; both files of each event hold 3,000,000 spectra of every
     selected input; lost+missed packets stay < 1e-3 per port until on disk; no correlator file missing;
     pirate_send drops nothing.
"""
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Tests for combined correlator + pirate pipeline")
    ap.add_argument(
        "--manual-check",
        choices=("checklist", "live"),
        help="run manual hardware checklist/procedure instead of automated CPU tests",
    )
    ap.add_argument("--out-dir", type=Path, help="run directory for --manual-check live")
    ap.add_argument("--url", default="http://127.0.0.1:12048", help="kotekan REST base URL")
    ap.add_argument("--wait-minutes", type=float, default=30.0, help="wait between /metrics samples")
    args, unknown = ap.parse_known_args()

    if args.manual_check == "checklist":
        return print_manual_procedures()
    if args.manual_check == "live":
        if not args.out_dir:
            ap.error("--out-dir is required for --manual-check live")
        return run_manual_live_check(args.out_dir, args.url, args.wait_minutes)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCorrPirateRun)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
