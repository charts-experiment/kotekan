"""Shared constants and helpers of the FRB injector (simulated .fil -> int4 pirate minichunks -> Kotekan)."""

import csv
import ctypes as ct
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "kotekan_beamform_send"
sys.path.insert(0, str(REPO))
from test_charts.sim import int4_quantizer as iq  # noqa: E402
from test_charts.sim.packet_loss import NativeChartsMetadata  # noqa: E402

HERE = Path(__file__).resolve().parent
NB = 256                      # beams
NCH = 21504                   # fine channels, g ascending in frequency
F = 10752                     # channels per shard
MC = 256                      # samples per minichunk
SEQ_PER_SAMPLE = 320
SEQ_PER_MC = MC * SEQ_PER_SAMPLE
TICK_NS = 1e4 / 3             # 10/3 us per seq
TSAMP_S = SEQ_PER_SAMPLE * TICK_NS * 1e-9
MC_S = MC * TSAMP_S
M0 = 8                        # first minichunk sent (seq 655360, a pirate chunk boundary)
T = 48                        # samples per quantizer frame (one 51.2 ms raw frame)
WARM_FRAMES = 22              # noise frames before each series, to warm the quantizer statistics
BLOCK = F * MC // 2           # bytes of one beam in Part B of one shard
FIL_FCH1 = 501.4453125        # .fil: channel 0 is the highest frequency
F_ASC = 299.8546875 + 0.009375 * np.arange(NCH)
RFI_BEAMS = [16, 48, 80, 112, 144, 176, 208, 240]   # noise + RFI only (rfi variant); never get an FRB
FLOOR, SIGMA0 = 32.0, 4.0     # .fil noise: floor 32 counts, sigma 4


def read_fil(path):
    """uint8 memmap [nsamp][NCH] in .fil order (descending frequency) and the header dict."""
    with open(path, "rb") as f:
        b = f.read(1024)
    i, out = 0, {}

    def rs():
        nonlocal i
        n = struct.unpack("<i", b[i:i + 4])[0]
        s = b[i + 4:i + 4 + n].decode()
        i += 4 + n
        return s

    assert rs() == "HEADER_START"
    while (k := rs()) != "HEADER_END":
        if k in ("source_name", "rawdatafile"):
            out[k] = rs()
        elif k in ("nchans", "nbits", "nifs", "data_type", "telescope_id", "machine_id", "nbeams",
                   "ibeam", "barycentric"):
            out[k] = struct.unpack("<i", b[i:i + 4])[0]
            i += 4
        else:
            out[k] = struct.unpack("<d", b[i:i + 8])[0]
            i += 8
    assert out["nchans"] == NCH and out["nbits"] == 8 and abs(out["fch1"] - FIL_FCH1) < 1e-6
    assert abs(out["tsamp"] - TSAMP_S) < 1e-9
    data = np.memmap(path, np.uint8, "r", offset=i)
    return data.reshape(-1, NCH), out


def global_mask(variant):
    """bool [NCH] ascending, True = flagged; m1 in the rfi variant, nothing otherwise."""
    if variant != "rfi":
        return np.zeros(NCH, bool)
    fm = np.load(HERE / "rfi" / "frequencies_mhz.npy")
    mk = np.load(HERE / "rfi" / "mask_m1.npy").astype(bool)
    idx = np.clip(np.searchsorted(fm, F_ASC), 1, len(fm) - 1)
    idx = np.where(np.abs(fm[idx - 1] - F_ASC) < np.abs(fm[idx] - F_ASC), idx - 1, idx)
    return mk[idx]


def make_rfi(seed=1):
    import os
    os.environ.setdefault("CHARTS_RFI_MODEL", str(HERE / "rfi" / "modelo_rfi_sitio.npz"))
    sys.path.insert(0, str(HERE / "rfi"))
    from site_rfi import SiteRfi
    return SiteRfi(FIL_FCH1 - 0.009375 * np.arange(NCH), seed=seed)


def quantizer(variant, shard, center="clipped_mean"):
    """Reference quantizer of one shard for one beam (the 32-beam tiling check is a GPU constraint)."""
    flags = iq.shard_flags(global_mask(variant), shard)
    q = iq.Int4QuantizerReference(32, iq.Int4Params(center=center), channel_flags=flags)
    q.n_beams = 1
    q.reset()
    return q


def part_a(variant, shard):
    m = global_mask(variant)
    return iq.pirate_part_a(NB, iq.shard_flags(m, shard), iq.scale_correction(m)).astype("<f2").tobytes()


def record_header(minichunk, counter):
    meta = NativeChartsMetadata()
    meta.fpga_seq_num = minichunk * SEQ_PER_MC
    meta.timestamp_step = 1
    meta.frame_counter = counter
    meta.dims = -1
    return struct.pack("=I", ct.sizeof(meta)) + bytes(meta)


def noise_u8(rng, n):
    return np.clip(np.rint(FLOOR + SIGMA0 * rng.standard_normal((n, NCH), np.float32)), 0, 255).astype(np.uint8)


def xengine_metadata():
    beam_l = [round(-0.64 + 0.005 * i, 6) for i in range(NB)]
    return {
        "zone_nfreq": [NCH], "zone_freq_edges": [299.85, 501.45], "beamset": 1,
        "beam_ids": list(range(NB)), "beam_positions_x": beam_l, "beam_positions_y": [0.0] * NB,
        "dt_ns_per_seq": 3333, "seq_per_frb_time_sample": SEQ_PER_SAMPLE, "noise_variance": 1.0,
        "tel_origin_itrs_lat_deg": -33.42125, "tel_origin_itrs_lon_deg": -70.86370,
        "tel_grid_x_axis": [1.0, 0.0, 0.0], "tel_grid_y_axis": [0.0, 1.0, 0.0],
        "tel_dish_elev_axis": [1.0, 0.0, 0.0], "tel_dish_vert_axis": [0.0, 0.0, 1.0],
        "tel_dish_coelev_deg": 0.0, "tel_dish_separation_x_m": 0.6, "tel_dish_separation_y_m": 0.6,
    }


def read_csv(path):
    return list(csv.DictReader(open(path)))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
