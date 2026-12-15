#!/usr/bin/env python3
"""AC10 black-box test for charts/trigger_baseband.py multi-node dispersed triggers.

Runs against local http.server stubs and verifies:
- Both nodes receive a byte-identical JSON POST body.
- Exit status is 0 only if every node accepts; partial rejection exits 1, does not
  cancel accepted nodes, and reports which node(s) accepted.
- With --wait, waits until every node reaches 'done' and prints one status line per node.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading


REPO_ROOT = Path(__file__).resolve().parents[2]
TRIGGER_SCRIPT = REPO_ROOT / "charts" / "trigger_baseband.py"


class StubNode:
    """Minimal HTTP stub mimicking one kotekan chartsTriggeredBasebandReadout endpoint."""

    def __init__(self, accept_post=True, status_sequence=None, freq_id=0, freq_mhz=300.0):
        self.accept_post = accept_post
        self.status_sequence = list(status_sequence or ["done"])
        self.freq_id = freq_id
        self.freq_mhz = freq_mhz
        self.lock = threading.Lock()
        self.post_bodies = []
        self.post_paths = []
        self.get_count = 0
        self.other_methods = []
        self.last_event_id = None

        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, code, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                with node.lock:
                    node.post_bodies.append(body)
                    node.post_paths.append(self.path)
                    try:
                        parsed = json.loads(body.decode("utf-8"))
                    except json.JSONDecodeError:
                        parsed = {}
                    event_id = parsed.get("event_id", 1)
                    node.last_event_id = event_id
                    accepted = node.accept_post
                if not accepted:
                    self._send_json(400, {"error": "outside available history"})
                    return
                self._send_json(
                    200,
                    {
                        "event_id": event_id,
                        "mode": parsed.get("mode", "dispersed"),
                        "status": "accepted",
                        "start_spectrum": parsed.get("toa_spectrum", 1000),
                        "capture_spectra": 100,
                        "channels": [
                            {
                                "freq_id": node.freq_id,
                                "freq_mhz": node.freq_mhz,
                                "start_spectrum": parsed.get("toa_spectrum", 1000),
                            }
                        ],
                    },
                )

            def do_GET(self):
                if self.path == "/metrics":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    return
                with node.lock:
                    idx = min(node.get_count, len(node.status_sequence) - 1)
                    state = node.status_sequence[idx]
                    node.get_count += 1
                    event_id = node.last_event_id if node.last_event_id is not None else 1
                bytes_total = 4096
                bytes_staged = bytes_total if state in ("staged", "done") else 1024
                bytes_remaining = 0 if state == "done" else bytes_total
                self._send_json(
                    200,
                    {
                        "accepting": True,
                        "extracting": state in ("waiting", "inprogress"),
                        "max_capture_spectra": 100000,
                        "streams": [
                            {
                                "freq_id": node.freq_id,
                                "start_spectrum": 0,
                                "end_spectrum": 100000,
                            }
                        ],
                        "events": [
                            {
                                "event_id": event_id,
                                "mode": "dispersed",
                                "status": state,
                                "bytes_total": bytes_total,
                                "bytes_staged": bytes_staged,
                                "bytes_remaining": bytes_remaining,
                                "reason": "injected node error" if state == "error" else "",
                                "channels": [
                                    {
                                        "freq_id": node.freq_id,
                                        "freq_mhz": node.freq_mhz,
                                        "start_spectrum": 1000,
                                    }
                                ],
                            }
                        ],
                    },
                )

            def do_DELETE(self):
                with node.lock:
                    node.other_methods.append(("DELETE", self.path))
                self._send_json(200, {"cancelled": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/charts/baseband"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def run_trigger(args, timeout=20):
    cmd = [sys.executable, str(TRIGGER_SCRIPT)] + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def test_both_nodes_accept_toa_spectrum():
    with StubNode(freq_id=0, freq_mhz=300.0) as n1, StubNode(freq_id=336, freq_mhz=400.8) as n2:
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "501",
                "--dm", "125.5",
                "--dm-error", "1.25",
                "--ref-freq-mhz", "480.0",
                "--toa-spectrum", "92118550560",
                "--toa-error", "0.016",
                "--width", "0.1",
                "--pad", "0.05",
                "--nodes", n1.url, n2.url,
            ]
        )
        assert proc.returncode == 0, (
            f"expected exit 0, got {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert len(n1.post_bodies) == 1, f"node 1 received {len(n1.post_bodies)} POSTs"
        assert len(n2.post_bodies) == 1, f"node 2 received {len(n2.post_bodies)} POSTs"
        assert n1.post_bodies[0] == n2.post_bodies[0], (
            f"POST bodies differ:\nnode1={n1.post_bodies[0]!r}\nnode2={n2.post_bodies[0]!r}"
        )
        body = json.loads(n1.post_bodies[0].decode("utf-8"))
        assert body["event_id"] == 501, body
        assert body["mode"] == "dispersed", body
        assert body["dm"] == 125.5, body
        assert body["dm_error"] == 1.25, body
        assert body["ref_freq_mhz"] == 480.0, body
        assert body["toa_spectrum"] == 92118550560, body
        assert body["toa_error_s"] == 0.016, body
        assert body["width_s"] == 0.1, body
        assert body["pad_s"] == 0.05, body
        assert "toa_unix_ns" not in body, body


def test_both_nodes_accept_toa_unix_ns():
    with StubNode(freq_id=0) as n1, StubNode(freq_id=336) as n2:
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "502",
                "--dm", "42.0",
                "--ref-freq-mhz", "450.0",
                "--toa-unix-ns", "1700000000123456789",
                "--width", "0.05",
                "--nodes", n1.url, n2.url,
            ]
        )
        assert proc.returncode == 0, (
            f"expected exit 0, got {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert len(n1.post_bodies) == 1 and len(n2.post_bodies) == 1
        assert n1.post_bodies[0] == n2.post_bodies[0], "POST bodies are not byte-identical"
        body = json.loads(n1.post_bodies[0].decode("utf-8"))
        assert body["event_id"] == 502, body
        assert body["mode"] == "dispersed", body
        assert body["toa_unix_ns"] == 1700000000123456789, body
        assert "toa_spectrum" not in body, body


def test_partial_rejection_exits_one_without_cancelling():
    with StubNode(accept_post=True, freq_id=0) as n1, StubNode(accept_post=False, freq_id=336) as n2:
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "503",
                "--dm", "50.0",
                "--ref-freq-mhz", "450.0",
                "--toa-spectrum", "10000",
                "--width", "0.05",
                "--nodes", n1.url, n2.url,
            ]
        )
        assert proc.returncode == 1, (
            f"expected exit 1 on partial rejection, got {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert len(n1.post_bodies) == 1 and len(n2.post_bodies) == 1
        assert n1.post_bodies[0] == n2.post_bodies[0], "POST bodies differ on partial rejection"
        assert not n1.other_methods, f"accepted node should not be cancelled: {n1.other_methods}"
        combined_output = proc.stdout + "\n" + proc.stderr
        assert f"127.0.0.1:{n1.port}" in combined_output, (
            f"output did not report which node accepted ({n1.url}):\n{combined_output}"
        )


def test_all_reject_exits_one():
    with StubNode(accept_post=False) as n1, StubNode(accept_post=False) as n2:
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "504",
                "--dm", "50.0",
                "--ref-freq-mhz", "450.0",
                "--toa-spectrum", "10000",
                "--width", "0.05",
                "--nodes", n1.url, n2.url,
            ]
        )
        assert proc.returncode == 1, (
            f"expected exit 1 when all nodes reject, got {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert len(n1.post_bodies) == 1 and len(n2.post_bodies) == 1, (
            "both nodes must receive the POST before failing"
        )


def test_wait_waits_for_every_node_done_and_prints_line_per_node():
    with (
        StubNode(status_sequence=["inprogress", "done"], freq_id=0) as n1,
        StubNode(status_sequence=["inprogress", "inprogress", "staged", "done"], freq_id=336) as n2,
    ):
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "505",
                "--dm", "50.0",
                "--ref-freq-mhz", "450.0",
                "--toa-spectrum", "10000",
                "--width", "0.05",
                "--nodes", n1.url, n2.url,
                "--wait",
                "--wait-timeout", "15",
            ]
        )
        assert proc.returncode == 0, (
            f"expected exit 0 with --wait, got {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert len(n1.post_bodies) == 1 and len(n2.post_bodies) == 1
        assert n1.post_bodies[0] == n2.post_bodies[0]
        assert n1.get_count >= 2, f"node 1 polled only {n1.get_count} time(s)"
        assert n2.get_count >= 4, f"node 2 polled only {n2.get_count} time(s) before reaching done"

        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        n1_lines = [line for line in lines if f"127.0.0.1:{n1.port}" in line and "done" in line.lower()]
        n2_lines = [line for line in lines if f"127.0.0.1:{n2.port}" in line and "done" in line.lower()]
        assert n1_lines and n2_lines, (
            f"expected one 'done' status line per node URL in stdout:\n{proc.stdout}"
        )
        assert set(n1_lines) != set(n2_lines), (
            f"both nodes appeared on the same line rather than one status line per node:\n{proc.stdout}"
        )


def test_wait_fails_when_any_node_errors():
    with (
        StubNode(status_sequence=["done"], freq_id=0) as n1,
        StubNode(status_sequence=["inprogress", "error"], freq_id=336) as n2,
    ):
        proc = run_trigger(
            [
                "--mode", "dispersed",
                "--event-id", "506",
                "--dm", "50.0",
                "--ref-freq-mhz", "450.0",
                "--toa-spectrum", "10000",
                "--width", "0.05",
                "--nodes", n1.url, n2.url,
                "--wait",
                "--wait-timeout", "15",
            ]
        )
        assert len(n1.post_bodies) == 1 and len(n2.post_bodies) == 1, (
            f"POSTs not sent (rc={proc.returncode}):\nstderr:\n{proc.stderr}"
        )
        assert n2.get_count >= 2, f"node 2 was polled only {n2.get_count} time(s)"
        assert proc.returncode != 0, (
            f"expected non-zero exit when one node enters error during --wait:\n{proc.stdout}"
        )


def main():
    tests = [
        test_both_nodes_accept_toa_spectrum,
        test_both_nodes_accept_toa_unix_ns,
        test_partial_rejection_exits_one_without_cancelling,
        test_all_reject_exits_one,
        test_wait_waits_for_every_node_done_and_prints_line_per_node,
        test_wait_fails_when_any_node_errors,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    if failed:
        print(f"\nAC10 FAILED ({failed}/{len(tests)} checks failed)")
        return 1
    print(f"\nAC10 PASSED ({len(tests)}/{len(tests)} checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
