"""Tests for the CHARTS C++ constants header generator and header invariants."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "charts" / "scripts" / "gen_charts_constants.py"
HEADER_PATH = REPO_ROOT / "lib" / "core" / "chartsConstants.hpp"

REMOVED_CONSTANTS = (
    "c_light_m_per_s",
    "adc_sampling_freq_hz",
    "adc_sampling_freq_mhz",
    "charts_design_frequency_hz",
    "charts_upchannelized_factor",
    "charts_upchannelized_channels",
    "calibrated_antennas_sun_transit",
    "cpt_delta_time_s",
    "cpt_header_bytes",
    "cpt_data_words",
    "cpt_word_bytes",
    "cpt_expected_payload_bytes",
    "cpt_udp_payload_bytes",
    "cpt_net_header_bytes",
    "cpt_total_raw_packet_bytes",
)


def _run_generator(
    args: list[str],
    *,
    cwd: Path | str = REPO_ROOT,
    env: dict[str, str] | None = None,
    python_flags: list[str] | None = None,
    script: str | Path = SCRIPT_PATH,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, *(python_flags or []), str(script), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestGenChartsConstants(unittest.TestCase):
    def test_committed_header_up_to_date_from_repo_root_and_tmp(self) -> None:
        original = HEADER_PATH.read_bytes()

        res_root = _run_generator(
            ["--check"],
            cwd=REPO_ROOT,
            script=Path("charts") / "scripts" / "gen_charts_constants.py",
        )
        self.assertEqual(
            res_root.returncode,
            0,
            f"expected exit 0 from repo root, got {res_root.returncode}\n"
            f"stdout:\n{res_root.stdout}\nstderr:\n{res_root.stderr}",
        )
        self.assertEqual(res_root.stdout, "")
        self.assertEqual(HEADER_PATH.read_bytes(), original)

        res_tmp = _run_generator(
            ["--check"],
            cwd="/tmp",
            script=SCRIPT_PATH.resolve(),
        )
        self.assertEqual(
            res_tmp.returncode,
            0,
            f"expected exit 0 from /tmp, got {res_tmp.returncode}\n"
            f"stdout:\n{res_tmp.stdout}\nstderr:\n{res_tmp.stderr}",
        )
        self.assertEqual(res_tmp.stdout, "")
        self.assertEqual(HEADER_PATH.read_bytes(), original)

    def test_check_detects_hand_edit_and_generate_repairs_file(self) -> None:
        committed = HEADER_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_header = Path(tmpdir) / "chartsConstants.hpp"
            text = HEADER_PATH.read_text(encoding="utf-8")
            edited, count = re.subn(
                r"(charts_full_band_channels\s*=\s*)\d+;",
                r"\g<1>999;",
                text,
                count=1,
            )
            self.assertEqual(count, 1)
            tmp_header.write_text(edited, encoding="utf-8")
            edited_bytes = tmp_header.read_bytes()

            res_check = _run_generator(["--check", "--header", str(tmp_header)])
            self.assertEqual(
                res_check.returncode,
                1,
                f"expected exit 1 on drifted header, got {res_check.returncode}\n"
                f"stdout:\n{res_check.stdout}\nstderr:\n{res_check.stderr}",
            )
            self.assertIn("---", res_check.stdout)
            self.assertIn("+++", res_check.stdout)
            self.assertIn("@@", res_check.stdout)
            self.assertIn("charts_full_band_channels", res_check.stdout)
            self.assertEqual(tmp_header.read_bytes(), edited_bytes)

            res_repair = _run_generator(["--header", str(tmp_header)])
            self.assertEqual(
                res_repair.returncode,
                0,
                f"expected exit 0 on repair, got {res_repair.returncode}\n"
                f"stdout:\n{res_repair.stdout}\nstderr:\n{res_repair.stderr}",
            )
            self.assertEqual(tmp_header.read_bytes(), committed)

    def test_check_detects_changed_charts_constants_value(self) -> None:
        import charts_constants

        real_pkg_dir = Path(charts_constants.__file__).resolve().parent

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            stub_pkg_dir = tmp_path / "charts_constants"
            shutil.copytree(real_pkg_dir, stub_pkg_dir)

            # Override CHARTS_N_FREQ in the copied package while keeping all other names intact.
            with (stub_pkg_dir / "constants.py").open("a", encoding="utf-8") as f:
                f.write("\nCHARTS_N_FREQ = 673\n")

            tmp_header = tmp_path / "chartsConstants.hpp"
            shutil.copy2(HEADER_PATH, tmp_header)

            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
            )

            res = _run_generator(["--check", "--header", str(tmp_header)], env=env)
            self.assertEqual(
                res.returncode,
                1,
                f"expected exit 1 for modified CHARTS_N_FREQ, got {res.returncode}\n"
                f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}",
            )
            self.assertIn("673", res.stdout)

    def test_bad_inputs_exit_2(self) -> None:
        self.assertTrue(SCRIPT_PATH.is_file(), f"generator script not found: {SCRIPT_PATH}")
        original = HEADER_PATH.read_bytes()

        # (a) charts_constants cannot be imported
        env_no_pkg = os.environ.copy()
        env_no_pkg.pop("PYTHONPATH", None)
        res_missing_pkg = _run_generator(
            ["--check"],
            env=env_no_pkg,
            python_flags=["-S"],
        )
        self.assertEqual(
            res_missing_pkg.returncode,
            2,
            f"expected exit 2 when charts_constants import fails, got {res_missing_pkg.returncode}\n"
            f"stdout:\n{res_missing_pkg.stdout}\nstderr:\n{res_missing_pkg.stderr}",
        )
        self.assertIn("charts_constants", res_missing_pkg.stderr)
        self.assertEqual(HEADER_PATH.read_bytes(), original)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # (b) header file without generation markers
            no_markers = tmp_path / "no_markers.hpp"
            no_markers_bytes = b"#pragma once\ninline constexpr int x = 1;\n"
            no_markers.write_bytes(no_markers_bytes)

            res_no_markers = _run_generator(["--check", "--header", str(no_markers)])
            self.assertEqual(
                res_no_markers.returncode,
                2,
                f"expected exit 2 for file without markers, got {res_no_markers.returncode}\n"
                f"stdout:\n{res_no_markers.stdout}\nstderr:\n{res_no_markers.stderr}",
            )
            self.assertTrue(res_no_markers.stderr.strip())
            self.assertEqual(no_markers.read_bytes(), no_markers_bytes)

            # (c) non-existent header path
            missing_header = tmp_path / "does_not_exist.hpp"
            res_missing_file = _run_generator(["--check", "--header", str(missing_header)])
            self.assertEqual(
                res_missing_file.returncode,
                2,
                f"expected exit 2 for missing header path, got {res_missing_file.returncode}\n"
                f"stdout:\n{res_missing_file.stdout}\nstderr:\n{res_missing_file.stderr}",
            )
            self.assertTrue(res_missing_file.stderr.strip())
            self.assertFalse(missing_header.exists())

    def test_unused_names_removed_and_parsed_channel_count_form_preserved(self) -> None:
        text = HEADER_PATH.read_text(encoding="utf-8")

        present = [
            name for name in REMOVED_CONSTANTS if re.search(rf"\b{re.escape(name)}\b", text)
        ]
        self.assertEqual(
            present,
            [],
            f"unused constants still present in chartsConstants.hpp: {present}",
        )

        matches = re.findall(r"charts_full_band_channels\s*=\s*(\d+);", text)
        self.assertEqual(matches, ["672"])


if __name__ == "__main__":
    unittest.main()
