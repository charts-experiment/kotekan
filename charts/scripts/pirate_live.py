#!/usr/bin/env python3
"""Probe and live configs for the beamformer -> pirate run (charts/config/64antennas_beamform_pirate.yaml).

Run with the charts-utils venv (charts_constants, numpy, yaml):

  1. probe: a ~5 s run that writes shard-0 exposure records (raw chartsMetadata: seq and
     time0_fpga) and sends nothing:
         ~/charts-utils/.venv/bin/python charts/scripts/pirate_live.py probe --out DIR \\
             --weights-dir W --signal-antennas 0,1,2,3
         sudo build/kotekan/kotekan -c DIR/probe.yaml      (exits by itself)
  2. live: frame0_nano = time0_fpga - seq * 10/3 us and pirate's unix_ns_at_seq_0 from the
     probe; runs until Ctrl-C:
         ~/charts-utils/.venv/bin/python charts/scripts/pirate_live.py live --out DIR \\
             --weights-dir W --signal-antennas 0,1,2,3 --server-ip IP --local-ip IP --port P
         sudo build/kotekan/kotekan -c DIR/live.yaml

live --config takes another base config with the same beamformer and pirate stages:
charts/config/64antennas_corr_beamform_pirate.yaml adds the correlator and triggered baseband
(charts/run_node_pirate.sh runs both steps with it).

W holds weights_fine_shard{0,1}.{npy,json} from charts/scripts/build_beamformer_weights.py. The
beam positions sent to pirate are the directions file recorded in those descriptors
(inputs.directions, checked against inputs.directions_sha256), so they always match the weights;
num_beams is the weights' beam count (128 or 256), and every beam must be defined.

Time anchors: kotekan's gps_time keeps the exact 10/3 us spectrum period. pirate computes
unix_ns = unix_ns_at_seq_0 + seq * dt_ns_per_seq with the integer dt_ns_per_seq = 3333, so its
anchor is taken with that period at the probe; pirate's time then drifts by -seq_since_probe/3 ns
(about -0.36 s per hour). Repeat the probe after an RFSoC restart.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import charts_constants as cc
import yaml

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "charts/config/64antennas_beamform_pirate.yaml"
sys.path.insert(0, str(REPO / "charts/scripts"))
from sengine_live import read_probe, SPECTRUM_NS  # noqa: E402

PIRATE_DT_NS = int(float(cc.DELTA_TIME) * 1e9)        # pirate's integer ns per spectrum: 3333
SEQ_PER_FRB_SAMPLE = 320                       # spectra per FRB time sample (1.0667 ms)
PLACEHOLDER = "FILL"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_beams(weights_dir: Path) -> tuple[int, list, dict]:
    """(num_beams, directions, provenance) from the two shard weight descriptors."""
    found = []
    for shard in (0, 1):
        npy = weights_dir / f"weights_fine_shard{shard}.npy"
        desc_path = npy.with_suffix(".json")
        for p in (npy, desc_path):
            if not p.is_file():
                raise SystemExit(f"missing {p}")
        d = json.loads(desc_path.read_text())
        if d.get("mode") != "fine" or d.get("shard") != shard:
            raise SystemExit(f"{desc_path}: not the fine weights of shard {shard}")
        inputs = d.get("inputs") or {}
        found.append((int(d["shape"][0]), inputs.get("directions"),
                      inputs.get("directions_sha256"), (d.get("beams") or {}).get("defined")))
    if found[0][:3] != found[1][:3]:
        raise SystemExit(f"shard descriptors disagree on beams/directions: {found}")
    num_beams, directions_file, directions_sha, defined = found[0]
    if num_beams not in (128, 256):
        raise SystemExit(f"weights have {num_beams} beams; the beamformer takes 128 or 256")
    if defined is not None and defined != num_beams:
        raise SystemExit(f"only {defined} of {num_beams} beams are defined (zero-padded beams "
                         "would reach pirate as empty beams)")
    if not directions_file:
        raise SystemExit("weight descriptors do not record inputs.directions")
    path = Path(directions_file)
    if not path.is_file():
        raise SystemExit(f"directions file of the weights not found: {path}")
    if directions_sha and sha256_file(path) != directions_sha:
        raise SystemExit(f"{path} changed since the weights were built (SHA-256 differs)")
    dirs = json.loads(path.read_text())["directions"]
    if len(dirs) != num_beams:
        raise SystemExit(f"{path} has {len(dirs)} directions, weights have {num_beams} beams")
    return num_beams, dirs, {"directions": str(path), "directions_sha256": directions_sha}


def xengine_metadata(directions: list, unix_ns_at_seq_0: int) -> dict:
    """pirate's configs/xengine_metadata.yml fields; beam positions are the ENU direction cosines
    of the weights (grid axes = ENU). pirateNetworkSend adds version and freq_channels."""
    width = float(cc.CHARTS_CHANNEL_WIDTH_MHZ)    # numpy scalars do not serialize to YAML
    f0 = float(cc.CHAIN_BANDS[0][0])
    return {
        "zone_nfreq": [int(cc.UPCHANNELIZED_N_FREQ)],
        "zone_freq_edges": [round(f0 - width / 2, 6),
                            round(f0 + (cc.CHARTS_N_FREQ - 0.5) * width, 6)],
        "beamset": 1,
        "beam_ids": list(range(len(directions))),
        "beam_positions_x": [round(float(d[0]), 6) for d in directions],
        "beam_positions_y": [round(float(d[1]), 6) for d in directions],
        "unix_ns_at_seq_0": int(unix_ns_at_seq_0),
        "dt_ns_per_seq": PIRATE_DT_NS,
        "seq_per_frb_time_sample": SEQ_PER_FRB_SAMPLE,
        "noise_variance": 1.0,
        "tel_origin_itrs_lat_deg": float(cc.CHARTS_ANTENNA_REF_LATITUDE_DEG),
        "tel_origin_itrs_lon_deg": float(cc.CHARTS_ANTENNA_REF_LONGITUDE_DEG),
        "tel_grid_x_axis": [1.0, 0.0, 0.0],
        "tel_grid_y_axis": [0.0, 1.0, 0.0],
        "tel_dish_elev_axis": [1.0, 0.0, 0.0],
        "tel_dish_vert_axis": [0.0, 0.0, 1.0],
        "tel_dish_coelev_deg": 0.0,
        "tel_dish_separation_x_m": float(cc.CHARTS_ANTENNA_SPACING_M),
        "tel_dish_separation_y_m": float(cc.CHARTS_ANTENNA_SPACING_M),
    }


def build(args, run_dir: Path, num_beams: int, base: Path = BASE) -> dict:
    """The base config with everything but the pirate senders and gps_time filled in."""
    cfg = yaml.safe_load(base.read_text())
    cfg["num_beams"] = num_beams
    cfg["output_dir"] = str(run_dir)
    cfg["run_metadata"].update(base_dir=str(run_dir), signal_antennas=args.signal_antennas)
    for stage in cfg.values():
        if not isinstance(stage, dict):
            continue
        for key in ("base_dir", "root_path"):
            if key in stage:
                stage[key] = str(run_dir)
        if "selected_antennas" in stage:
            stage["selected_antennas"] = list(args.signal_antennas)
    if "num_saved_antennas" in cfg:
        cfg["num_saved_antennas"] = len(args.signal_antennas)
    weights = args.weights_dir.resolve()
    for shard in (0, 1):
        for c in cfg["gpu"][f"gpu_{shard}"]["commands"]:
            if c["name"] == "cudaChartsBeamformerCommand":
                c.update(weights_file=str(weights / f"weights_fine_shard{shard}.npy"),
                         weights_descriptor=str(weights / f"weights_fine_shard{shard}.json"),
                         product_descriptor_file=str(run_dir / f"product.shard{shard}.json"))
    return cfg


def unfilled(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from unfilled(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from unfilled(v, f"{path}/{i}")
    elif node == PLACEHOLDER:
        yield path


def write(cfg: dict, path: Path, base: Path = BASE):
    left = list(unfilled(cfg))
    if left:
        raise SystemExit(f"unfilled fields in {path.name}: {left}")
    path.write_text("# Generated by charts/scripts/pirate_live.py from "
                    f"charts/config/{base.name}; do not edit by hand.\n"
                    + yaml.safe_dump(cfg, sort_keys=False))


def probe(args):
    out = args.out.resolve()
    num_beams, _, _ = load_beams(args.weights_dir.resolve())
    (out / "probe").mkdir(parents=True, exist_ok=True)
    cfg = build(args, out / "probe", num_beams)
    cfg["gps_time"] = {"frame0_nano": 0}
    cfg["write_exposure_0"]["exit_after_n_files"] = args.frames
    for shard in (0, 1):
        cfg[f"pirate_send_{shard}"] = {"kotekan_stage": "dropAllFrames",
                                       "in_buf": f"pirate_buf_{shard}"}
    write(cfg, out / "probe.yaml")
    print(f"wrote {out / 'probe.yaml'} ({num_beams} beams); run (exits by itself after "
          f"{args.frames} frames):\n  sudo {REPO / 'build/kotekan/kotekan'} -c {out / 'probe.yaml'}"
          f"\nthen: pirate_live.py live --out {out} ...")


def live(args):
    out = args.out.resolve()
    num_beams, directions, provenance = load_beams(args.weights_dir.resolve())
    rows = read_probe(out)
    frame0 = [t0 * 1000 - round(seq * SPECTRUM_NS) for seq, t0 in rows]
    spread_us = (max(frame0) - min(frame0)) / 1000
    if spread_us > 1000:
        print(f"WARNING: frame0 differs by {spread_us:.0f} us between probe frames "
              "(RFSoC restarted during the probe?)")
    frame0_nano = min(frame0)
    pirate_anchor = min(t0 * 1000 - seq * PIRATE_DT_NS for seq, t0 in rows)
    meta = xengine_metadata(directions, pirate_anchor)
    cfg = build(args, out, num_beams, args.config)
    cfg["gps_time"] = {"frame0_nano": int(frame0_nano)}
    for shard in (0, 1):
        cfg[f"pirate_send_{shard}"].update(server_ip=args.server_ip, server_port=args.port,
                                           local_ip=args.local_ip, xengine_metadata=meta)
    write(cfg, out / "live.yaml", args.config)
    utc = dt.datetime.fromtimestamp(frame0_nano / 1e9, dt.timezone.utc)
    info = {"frame0_nano": int(frame0_nano), "frame0_utc": utc.isoformat(),
            "pirate_unix_ns_at_seq_0": int(pirate_anchor),
            "pirate_time_offset_at_probe_s": (int(pirate_anchor) - int(frame0_nano)) / 1e9,
            "probe_frames": len(rows), "probe_spread_us": spread_us, "num_beams": num_beams,
            "receiver": f"{args.server_ip}:{args.port}", "local_ip": args.local_ip,
            "weights_dir": str(args.weights_dir.resolve()), **provenance,
            "signal_antennas": args.signal_antennas}
    (out / "live.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"\nStart the pirate receiver first, then on this node (Ctrl-C to stop):\n"
          f"  sudo {REPO / 'build/kotekan/kotekan'} -c {out / 'live.yaml'}")


def antennas(text: str) -> list[int]:
    values = sorted({int(a) for a in text.split(",") if a.strip()})
    if not values or values[0] < 0 or values[-1] > 63:
        raise argparse.ArgumentTypeError("antennas are charts_logical indices 0..63")
    return values


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "live"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True, help="run directory")
        p.add_argument("--weights-dir", type=Path, required=True,
                       help="weights_fine_shard{0,1}.{npy,json}")
        p.add_argument("--signal-antennas", type=antennas, required=True,
                       help="working antennas, charts_logical, comma separated (run metadata)")
    sub.choices["probe"].add_argument("--frames", type=int, default=100,
                                      help="shard-0 exposure records (5.1 s)")
    lv = sub.choices["live"]
    lv.add_argument("--config", type=Path, default=BASE,
                    help="base config (default: charts/config/64antennas_beamform_pirate.yaml)")
    lv.add_argument("--server-ip", required=True, help="pirate receiver")
    lv.add_argument("--local-ip", required=True, help="local address of the 100 GbE link")
    lv.add_argument("--port", type=int, required=True, help="pirate receiver TCP port")
    args = ap.parse_args(argv)
    probe(args) if args.cmd == "probe" else live(args)


if __name__ == "__main__":
    main()
