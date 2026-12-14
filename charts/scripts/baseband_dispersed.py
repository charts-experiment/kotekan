#!/usr/bin/env python3
"""Merge dispersed baseband dumps from one or more X-engine nodes into one npz file.

Each DIR is a baseband_raw_<event_id> directory written by BasebandWriter for a
chartsTriggeredBasebandReadout event in mode dispersed. Row t of channel q holds
spectrum start_spectrum[q] + t, so the burst sits at the same time index in every
channel. Nodes hold disjoint channels; the merge is a union over freq_id, cut to the
shortest capture.
"""

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

METADATA = struct.Struct("<QQQQQdddqqQii")
RAW_FILE_RE = re.compile(r"^baseband_(?P<event>\d+)_(?P<freq>\d+)(?:\.data)?$")


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(1)


def unpack_4bit_complex(packed):
    """Decode 4+4-bit two's complement bytes: real in the high nibble, imaginary in the low."""
    real = (packed >> 4).astype(np.int8)
    imag = (packed & 0x0F).astype(np.int8)
    real[real >= 8] -= 16
    imag[imag >= 8] -= 16
    return real.astype(np.float32) + 1j * imag.astype(np.float32)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        fail(f"{path}: {error}")


def read_node(directory):
    """Return the description and per-channel packed data [freq, time, antenna] of one dump."""
    directory = Path(directory)
    description = read_json(directory / "dispersion.json")
    if description.get("mode") != "dispersed":
        fail(f"{directory}: dispersion.json does not describe a dispersed event")
    event_id = description["event_id"]
    antennas = len(read_json(directory / "antenna_selection.json")["selected_antennas"])
    length = description["capture_spectra"]
    channels = {c["freq_id"]: c for c in description["channels"]}

    files = []
    for path in sorted(directory.iterdir()):
        match = RAW_FILE_RE.match(path.name)
        if match and path.is_file():
            if int(match.group("event")) != event_id:
                fail(f"{path}: event_id differs from dispersion.json")
            files.append((int(match.group("freq")), path))
    files.sort()
    data = {}
    for index, (first, path) in enumerate(files):
        # A file holds the consecutive channels from its freq_id up to the next file's.
        following = files[index + 1][0] if index + 1 < len(files) else None
        num_freq = sum(
            1 for q in channels if q >= first and (following is None or q < following)
        )
        spectra_per_frame = description.get("output_spectra_per_frame")
        if spectra_per_frame is None:
            # Every chunk but the last is full, so the first valid_to is the chunk length.
            with path.open("rb") as raw:
                valid_to = METADATA.unpack(raw.read(METADATA.size))[9]
            if valid_to < length:
                spectra_per_frame = valid_to
            else:
                spectra_per_frame = (path.stat().st_size - METADATA.size) // (
                    num_freq * antennas
                )
        records = -(-length // spectra_per_frame)
        record_bytes = METADATA.size + spectra_per_frame * num_freq * antennas
        if num_freq < 1 or record_bytes * records != path.stat().st_size:
            fail(f"{path}: file size does not match the capture")
        stream = np.empty((length, num_freq, antennas), dtype=np.uint8)
        with path.open("rb") as raw:
            for record in range(records):
                values = METADATA.unpack(raw.read(METADATA.size))
                if values[0] != event_id or values[1] != first:
                    fail(
                        f"{path}, record {record}: metadata IDs disagree with file name"
                    )
                block = np.frombuffer(
                    raw.read(record_bytes - METADATA.size), dtype=np.uint8
                ).reshape(spectra_per_frame, num_freq, antennas)
                rows = min(spectra_per_frame, length - record * spectra_per_frame)
                start = record * spectra_per_frame
                stream[start : start + rows] = block[:rows]
        for k in range(num_freq):
            if first + k not in channels:
                fail(f"{path}: freq_id {first + k} is missing from dispersion.json")
            data[first + k] = stream[:, k, :]
    if set(data) != set(channels):
        fail(f"{directory}: raw files do not cover the channels of dispersion.json")
    return description, channels, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dirs", nargs="+", metavar="DIR", help="baseband_raw_<event_id>"
    )
    parser.add_argument("--out", required=True, help="Output .npz file")
    args = parser.parse_args()

    nodes = [read_node(directory) for directory in args.dirs]
    first = nodes[0][0]
    for description, _, _ in nodes[1:]:
        if description["event_id"] != first["event_id"]:
            fail("directories hold different event_ids")
    merged = {}
    channels = {}
    for _, node_channels, data in nodes:
        for freq_id, values in data.items():
            if freq_id in merged:
                fail(f"freq_id {freq_id} appears in more than one directory")
            merged[freq_id] = values
            channels[freq_id] = node_channels[freq_id]
    length = min(description["capture_spectra"] for description, _, _ in nodes)
    freq_ids = sorted(merged)
    np.savez(
        args.out,
        data=unpack_4bit_complex(
            np.stack([merged[q][:length] for q in freq_ids])
        ).astype(np.complex64),
        freq_id=np.array(freq_ids, dtype=np.uint64),
        freq_mhz=np.array([channels[q]["freq_mhz"] for q in freq_ids]),
        start_spectrum=np.array(
            [channels[q]["start_spectrum"] for q in freq_ids], dtype=np.int64
        ),
        dm=first["dm"],
        ref_freq_mhz=first["ref_freq_mhz"],
        toa_spectrum=first["toa_spectrum"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
