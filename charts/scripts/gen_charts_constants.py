#!/usr/bin/env python3
"""Write the instrument constants of lib/core/chartsConstants.hpp from charts-constants.

Only the lines between the BEGIN GENERATED and END GENERATED markers are rewritten. After a
change in charts-constants, run this script and commit the header. With --check nothing is
written, and the exit status says whether the header is up to date.

charts_constants must be importable: install it, or put its clone on PYTHONPATH.

Exit status: 0 up to date or rewritten, 1 out of date (--check), 2 bad input.
"""

import argparse
import difflib
from pathlib import Path
import sys

HEADER = Path(__file__).resolve().parents[2] / "lib" / "core" / "chartsConstants.hpp"
BEGIN = "// BEGIN GENERATED from charts-constants"
END = "// END GENERATED"


def constant_groups(c):
    """The generated constants: (comment, [(C++ type, name, value), ...]) per group."""
    freq_start_hz = c.CHAIN_BANDS[0][0] * 1e6
    caren_lat, caren_lon, caren_alt = c.PRESET_LOCATIONS["Caren"]
    calan_lat, calan_lon, calan_alt = c.PRESET_LOCATIONS["Calan"]
    return [
        (
            "Speed of light, and dispersion constant in MHz^2 s / (pc cm^-3)",
            [
                ("double", "speed_of_light_m_per_s", c.C_LIGHT),
                ("double", "k_dm", c.K_DM.value),
            ],
        ),
        (
            "Sampling: FFT length, spectra per second and duration of a spectrum",
            [
                ("std::size_t", "fpga_num_samp_fft", c.FPGA_NUM_SAMP_FFT),
                ("std::uint64_t", "fpga_spectra_per_second", c.SPECTRA_PER_SECOND),
                ("double", "fpga_time_resolution_s", c.DELTA_TIME),
            ],
        ),
        (
            "Coarse channels: width, centre of channel 0 and number of channels",
            [
                ("float", "charts_channel_width_hz", c.FPGA_FREQUENCY_HZ),
                ("float", "charts_channel_width_mhz", c.CHARTS_CHANNEL_WIDTH_MHZ),
                ("double", "coarse_channel_bw_hz", c.FPGA_FREQUENCY_HZ),
                ("float", "charts_frequency_start_hz", freq_start_hz),
                ("double", "subband0_freq_start_hz", freq_start_hz),
                ("std::size_t", "charts_full_band_channels", c.CHARTS_N_FREQ),
            ],
        ),
        (
            "Array: nominal antenna spacing and design number of antennas",
            [
                ("float", "charts_default_spacing_m", c.CHARTS_ANTENNA_SPACING_M),
                ("std::size_t", "charts_total_antennas", c.CHARTS_N_ANTENNAS),
            ],
        ),
        (
            "Caren station",
            [
                ("double", "charts_caren_lat_deg", caren_lat),
                ("double", "charts_caren_lon_deg", caren_lon),
                ("double", "charts_caren_alt_m", caren_alt),
            ],
        ),
        (
            "Antenna 0, the origin of the array, about 30 m from the station coordinates above",
            [
                ("double", "charts_antenna_ref_lat_deg", c.CHARTS_ANTENNA_REF_LATITUDE_DEG),
                ("double", "charts_antenna_ref_lon_deg", c.CHARTS_ANTENNA_REF_LONGITUDE_DEG),
                ("double", "charts_antenna_ref_alt_m", c.CHARTS_ANTENNA_REF_ALTITUDE_M),
            ],
        ),
        (
            "Calan observatory",
            [
                ("double", "charts_calan_lat_deg", calan_lat),
                ("double", "charts_calan_lon_deg", calan_lon),
                ("double", "charts_calan_alt_m", calan_alt),
            ],
        ),
        (
            "CPT dual-band packets",
            [
                ("double", "cpt_sample_rate_mhz", c.INTERLEAVED_SAMPLE_RATE),
                ("std::size_t", "cpt_spectra_per_packet", c.SPECTRA_PER_PACKET),
            ],
        ),
    ]


def literal(cpp_type, value):
    """C++ literal of a value. Floats use the shortest text that reads back exactly."""
    if cpp_type == "double":
        return repr(float(value))
    if cpp_type == "float":
        return repr(float(value)) + "F"
    if int(value) != value:
        raise ValueError(f"{value} is not an integer")
    return str(int(value))


def generated_block(c):
    lines = []
    for comment, constants in constant_groups(c):
        lines += ["", f"// {comment}"]
        for cpp_type, name, value in constants:
            lines.append(f"inline constexpr {cpp_type} {name} = {literal(cpp_type, value)};")
    return "\n".join(lines) + "\n\n"


def fail(message):
    print(f"error: {message}", file=sys.stderr)
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--check", action="store_true", help="only report whether it is up to date")
    parser.add_argument("--header", type=Path, default=HEADER, help="header (default: %(default)s)")
    args = parser.parse_args()

    try:
        import charts_constants
    except ImportError as err:
        return fail(f"cannot import charts_constants ({err}); install it or set PYTHONPATH")

    try:
        old = args.header.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as err:
        return fail(f"cannot read the header: {err}")
    if old.count(BEGIN) != 1 or old.count(END) != 1 or old.index(BEGIN) > old.index(END):
        return fail(f"{args.header} needs one '{BEGIN}' line and one '{END}' line after it")

    try:
        block = generated_block(charts_constants)
    except (AttributeError, KeyError, TypeError, ValueError) as err:
        return fail(f"unexpected contents in charts_constants: {err!r}")

    start = old.index("\n", old.index(BEGIN)) + 1
    new = old[:start] + block + old[old.index(END) :]
    if new == old:
        return 0
    if args.check:
        sys.stdout.writelines(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                f"{args.header} (current)",
                f"{args.header} (from charts-constants)",
            )
        )
        return 1
    args.header.write_bytes(new.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
