#!/usr/bin/env python3
"""Trigger CHARTS baseband capture or inspect capture and disk-write progress."""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def request_json(url, payload=None):
    body = None if payload is None else payload.encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode(errors="replace")) from error


def lost_samples(url):
    """Return the summed kotekan_dpdk_rx_lost_samples_total over all ports."""
    parts = urlsplit(url)
    metrics_url = f"{parts.scheme}://{parts.netloc}/metrics"
    with urllib.request.urlopen(metrics_url, timeout=10) as response:
        lines = response.read().decode().splitlines()
    return sum(
        float(line.split()[1])
        for line in lines
        if line.startswith("kotekan_dpdk_rx_lost_samples_total{")
    )


def meminfo_gib():
    """Return (MemAvailable, SwapFree) in GiB."""
    values = {}
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            key, value = line.split(":")
            values[key] = int(value.split()[0]) / 2**20
    return values["MemAvailable"], values["SwapFree"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:12048/charts/baseband")
    parser.add_argument(
        "--nodes",
        nargs="+",
        metavar="URL",
        help="Send the same trigger to every node (default: --url)",
    )
    parser.add_argument(
        "--status", action="store_true", help="Show status without triggering"
    )
    parser.add_argument("--event-id", type=int)
    parser.add_argument("--duration", type=float, help="Capture duration in seconds")
    parser.add_argument(
        "--mode", choices=["next", "previous", "spectrum", "dispersed"], default="next"
    )
    parser.add_argument("--start-spectrum", type=int)
    dispersed = parser.add_argument_group(
        "mode dispersed", "per-channel windows that follow the dispersion sweep"
    )
    dispersed.add_argument("--dm", type=float, help="Dispersion measure, pc cm^-3")
    dispersed.add_argument("--dm-error", type=float, help="DM uncertainty, pc cm^-3")
    dispersed.add_argument(
        "--ref-freq-mhz", type=float, help="Frequency at which the TOA is given"
    )
    toa = dispersed.add_mutually_exclusive_group()
    toa.add_argument("--toa-spectrum", type=int, help="TOA as a spectrum counter")
    toa.add_argument("--toa-unix-ns", type=int, help="TOA as Unix time in ns")
    dispersed.add_argument("--toa-error", type=float, help="TOA uncertainty, s")
    dispersed.add_argument("--width", type=float, help="Burst width, s")
    dispersed.add_argument("--pad", type=float, help="Extra margin on each side, s")
    parser.add_argument(
        "--wait", action="store_true", help="Wait for successful disk writes"
    )
    parser.add_argument("--wait-timeout", type=float, default=180)
    parser.add_argument(
        "--log",
        help="With --wait, write a CSV row per poll: staging, lost samples, RAM",
    )
    args = parser.parse_args()
    if not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
        parser.error("--wait-timeout must be positive and finite")
    nodes = args.nodes or [args.url]
    if args.status:
        for url in nodes:
            if len(nodes) > 1:
                print(f"{url}:")
            print(json.dumps(request_json(url), indent=2))
        return 0
    if args.event_id is None or not 0 <= args.event_id < 2**64:
        parser.error("--event-id must be a nonnegative 64-bit integer")
    dispersed_values = {
        "dm": args.dm,
        "dm_error": args.dm_error,
        "ref_freq_mhz": args.ref_freq_mhz,
        "toa_spectrum": args.toa_spectrum,
        "toa_unix_ns": args.toa_unix_ns,
        "toa_error_s": args.toa_error,
        "width_s": args.width,
        "pad_s": args.pad,
    }
    if args.mode == "dispersed":
        if args.duration is not None:
            parser.error("--duration is not used with --mode dispersed")
        if args.dm is None or args.ref_freq_mhz is None or args.width is None:
            parser.error("--mode dispersed requires --dm, --ref-freq-mhz and --width")
        if args.toa_spectrum is None and args.toa_unix_ns is None:
            parser.error("--mode dispersed requires --toa-spectrum or --toa-unix-ns")
    else:
        given = [key for key, value in dispersed_values.items() if value is not None]
        if given:
            parser.error("dispersion options require --mode dispersed")
        if (
            args.duration is None
            or not math.isfinite(args.duration)
            or args.duration <= 0
        ):
            parser.error("--duration must be positive and finite")
    if args.mode == "spectrum" and (
        args.start_spectrum is None or args.start_spectrum < 0
    ):
        parser.error("--mode spectrum requires a nonnegative --start-spectrum")
    if args.mode != "spectrum" and args.start_spectrum is not None:
        parser.error("--start-spectrum requires --mode spectrum")
    if args.log and not args.wait:
        parser.error("--log requires --wait")
    if args.log and len(nodes) > 1:
        parser.error("--log supports a single node")
    payload = {"event_id": args.event_id, "mode": args.mode}
    if args.mode == "dispersed":
        payload.update(
            {key: value for key, value in dispersed_values.items() if value is not None}
        )
    else:
        payload["duration_seconds"] = args.duration
    if args.start_spectrum is not None:
        payload["start_spectrum"] = args.start_spectrum
    # Serialise once so every node receives the same bytes.
    body = json.dumps(payload)
    accepted = []
    for url in nodes:
        try:
            reply = request_json(url, body)
        except (RuntimeError, urllib.error.URLError, OSError) as error:
            print(f"{url}: rejected: {error}", file=sys.stderr)
            continue
        accepted.append(url)
        if len(nodes) > 1:
            print(f"{url}:")
        print(json.dumps(reply, indent=2), flush=True)
    if len(accepted) < len(nodes):
        print(
            "Accepted by: " + (", ".join(accepted) if accepted else "no node"),
            file=sys.stderr,
        )
        return 1
    if not args.wait:
        return 0
    results = [wait_for_event(url, args) for url in nodes]
    if len(nodes) > 1:
        for url, status in zip(nodes, results):
            print(f"{url}: {status}")
    return 0 if all(status == "done" for status in results) else 1


def wait_for_event(url, args):
    """Poll one node until the event is done or failed; return its final status."""
    start = time.monotonic()
    deadline = start + args.wait_timeout
    log = open(args.log, "w") if args.log else None
    if log:
        log.write(
            "elapsed_s,status,bytes_staged,bytes_remaining,lost_samples,"
            "mem_available_gib,swap_free_gib\n"
        )
    first_staged = None
    all_staged = None
    while time.monotonic() < deadline:
        try:
            state = request_json(url)
        except (TimeoutError, urllib.error.URLError):
            # The status endpoint can stall while the readout copies; keep waiting.
            continue
        for event in state["events"]:
            if event["event_id"] != args.event_id:
                continue
            now = time.monotonic()
            if first_staged is None and event["bytes_staged"] > 0:
                first_staged = now
            if all_staged is None and event["bytes_staged"] == event["bytes_total"]:
                all_staged = now
            if log:
                mem_available, swap_free = meminfo_gib()
                log.write(
                    f"{time.monotonic() - start:.2f},{event['status']},{event['bytes_staged']},"
                    f"{event['bytes_remaining']},{lost_samples(url):.0f},"
                    f"{mem_available:.1f},{swap_free:.1f}\n"
                )
                log.flush()
            if event["status"] in ("done", "error"):
                if args.nodes and len(args.nodes) > 1:
                    event = dict(event, node=url)
                print(json.dumps(event, indent=2))
                if (
                    first_staged is not None
                    and all_staged is not None
                    and "duration_seconds" in event
                ):
                    # Staging follows live data, so it takes the capture duration when the
                    # readout keeps up with real time.
                    print(
                        f"Staged {event['duration_seconds']:.2f} s of data in "
                        f"{all_staged - first_staged:.2f} s (0.5 s polling)"
                    )
                return event["status"]
        time.sleep(0.5)
    raise RuntimeError(
        f"Timed out waiting for capture completion on {url}; query --status for its state"
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, urllib.error.URLError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
