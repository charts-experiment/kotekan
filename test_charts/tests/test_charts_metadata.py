"""Parity and serialization checks for ``chartsMetadata`` and its Python readers.

Verifies without requiring a Linux/DPDK build that:
1. ``chartsMetadata::serialize()`` populates ``first_packet_recv_time`` in
   ``chartsMetadataFormat`` so raw-file / IPC round-trips preserve timestamps.
2. ``chartsMetadata::to_json()`` emits both ``time_downsampling_fpga`` and
   ``first_packet_recv_time``.
"""

from __future__ import annotations

from pathlib import Path

KOTEKAN_ROOT = Path(__file__).resolve().parents[2]
META_CPP = KOTEKAN_ROOT / "lib" / "metadata" / "chartsMetadata.cpp"
META_HPP = KOTEKAN_ROOT / "lib" / "metadata" / "chartsMetadata.hpp"


def _extract_block(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def test_serialize_populates_first_packet_recv_time():
    src = META_CPP.read_text(encoding="utf-8")
    serialize_body = _extract_block(
        src,
        "size_t chartsMetadata::serialize(",
        "size_t chartsMetadata::set_from_bytes(",
    )
    assert "fmt->first_packet_recv_time" in serialize_body
    assert "has_first_packet_recv_time()" in serialize_body
    assert "get_first_packet_recv_time()" in serialize_body


def test_to_json_includes_downsampling_and_recv_time():
    src = META_CPP.read_text(encoding="utf-8")
    to_json_body = src[src.index("nlohmann::json chartsMetadata::to_json()") :]
    assert 'j["time_downsampling_fpga"]' in to_json_body
    assert 'j["first_packet_recv_time"]' in to_json_body

