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
    body = None if payload is None else json.dumps(payload).encode()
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
        "--status", action="store_true", help="Show status without triggering"
    )
    parser.add_argument("--event-id", type=int)
    parser.add_argument("--duration", type=float, help="Capture duration in seconds")
    parser.add_argument(
        "--mode", choices=["next", "previous", "spectrum"], default="next"
    )
    parser.add_argument("--start-spectrum", type=int)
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
    if args.status:
        print(json.dumps(request_json(args.url), indent=2))
        return 0
    if args.event_id is None or not 0 <= args.event_id < 2**64:
        parser.error("--event-id must be a nonnegative 64-bit integer")
    if args.duration is None or not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    if args.mode == "spectrum" and (
        args.start_spectrum is None or args.start_spectrum < 0
    ):
        parser.error("--mode spectrum requires a nonnegative --start-spectrum")
    if args.mode != "spectrum" and args.start_spectrum is not None:
        parser.error("--start-spectrum requires --mode spectrum")
    if args.log and not args.wait:
        parser.error("--log requires --wait")
    payload = {
        "event_id": args.event_id,
        "duration_seconds": args.duration,
        "mode": args.mode,
    }
    if args.start_spectrum is not None:
        payload["start_spectrum"] = args.start_spectrum
    print(json.dumps(request_json(args.url, payload), indent=2), flush=True)
    if not args.wait:
        return 0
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
            state = request_json(args.url)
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
                    f"{event['bytes_remaining']},{lost_samples(args.url):.0f},"
                    f"{mem_available:.1f},{swap_free:.1f}\n"
                )
                log.flush()
            if event["status"] in ("done", "error"):
                print(json.dumps(event, indent=2))
                if first_staged is not None and all_staged is not None:
                    # Staging follows live data, so it takes the capture duration when the
                    # readout keeps up with real time.
                    print(
                        f"Staged {event['duration_seconds']:.2f} s of data in "
                        f"{all_staged - first_staged:.2f} s (0.5 s polling)"
                    )
                return 0 if event["status"] == "done" else 1
        time.sleep(0.5)
    raise RuntimeError(
        "Timed out waiting for capture completion; query --status for its state"
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, urllib.error.URLError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
