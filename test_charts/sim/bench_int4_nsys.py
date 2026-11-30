"""WP10/WP14: GPU cost of the int4 quantizer in Kotekan (nsys replay, T_raw = 15360, both
shards, handler masks, no loss).

    PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python -m test_charts.sim.bench_int4_nsys \
        --work /path/to/work [--frames 12] [--results PATH]

Cases: float32 intensity without int4 (reference), and output_format none with the pirate
ring (2 slots) and the s-engine rows, median and clipped mean, B = 128 and 256. Reports the
median duration of every kernel, the memsets (ring slot opening) and the D2H copies per size.
Unpaced replay: the numbers are GPU time, not a real-time latency measurement.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

from test_charts.sim.bench_beam_selection_nsys import NSYS, free_port, nsys_csv
from test_charts.tests import test_int4_quantizer_gpu as g

T_RAW = 15360
PARAMS = dict(g.PARAMS, warmup_frames=2, min_update_samples=16)
SHORT = {"int4_quantizer_kernelILNS_10Int4CenterE0": "int4_median",
         "int4_quantizer_kernelILNS_10Int4CenterE1": "int4_clipped_mean",
         "tensor_core": "beamformer_tc", "upchannelizer": "upchannelizer",
         "history_update": "history_update", "exposure": "exposure", "validity": "validity",
         "quantize_integrated": "quantize_int8"}


def short_name(name: str) -> str:
    return next((v for k, v in SHORT.items() if k in name), name[:60])


def case_config(work: Path, inputs: Path, n_frames: int, case: dict) -> Path:
    cdir = work / case["tag"]
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True)
    cfg_path, inp, _ = g.build_config(cdir, n_frames, t_raw=T_RAW, params=PARAMS,
                                      num_beams=case["beams"], output_format=case["format"],
                                      with_int4=case["int4"])
    cfg = yaml.safe_load(cfg_path.read_text())
    for shard in (0, 1):
        command = next(c for c in cfg[f"gpu_{shard}"]["commands"]
                       if c["name"] == "cudaChartsBeamformerCommand")
        if case["int4"]:
            command["int4_center"] = case["center"]
        for key in (f"read_voltage_{shard}", f"read_missing_{shard}"):
            cfg[key]["base_dir"] = inputs.as_posix()
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


def run_case(work: Path, inputs: Path, n_frames: int, case: dict, env: dict) -> dict:
    cfg_path = case_config(work, inputs, n_frames, case)
    cdir = cfg_path.parent
    rep = cdir / "nsys"
    t0 = time.time()
    r = subprocess.run([NSYS, "profile", "-t", "cuda", "--sample=none", "--cpuctxsw=none",
                        "--force-overwrite=true", "-o", str(rep), str(g.BINARY.resolve()), "-b",
                        f"127.0.0.1:{free_port()}", "-c", str(cfg_path)],
                       env=env, capture_output=True, text=True, timeout=1800)
    res = {"case": case, "rc": r.returncode, "wall_s": time.time() - t0, "kernels": {},
           "memset": {}, "d2h": {}}
    (cdir / "kotekan.log").write_text(r.stdout + r.stderr)
    nrep = rep.with_suffix(".nsys-rep")
    for row in nsys_csv(nrep, "cuda_gpu_kern_sum"):
        res["kernels"][short_name(row["Name"])] = {
            "n": int(row["Instances"]), "med_ms": float(row["Med (ns)"]) / 1e6,
            "max_ms": float(row["Max (ns)"]) / 1e6}
    sizes: dict[tuple, list[float]] = {}
    for row in nsys_csv(nrep, "cuda_gpu_trace"):
        name = row.get("Name", "")
        kind = "d2h" if "Device-to-Host" in name else "memset" if "memset" in name.lower() else None
        if kind:
            nbytes = int(round(float(row["Bytes (MB)"]) * 1e6))
            sizes.setdefault((kind, nbytes), []).append(float(row["Duration (ns)"]) / 1e6)
    for (kind, nbytes), d in sorted(sizes.items()):
        res[kind][str(nbytes)] = {"n": len(d), "med_ms": float(np.median(d)),
                                  "max_ms": float(np.max(d))}
    shutil.rmtree(cdir / "out", ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--results", type=Path)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    inputs = a.work / "inputs"
    plan = [(g.SEQ0 + T_RAW * i, np.zeros(T_RAW, np.uint8)) for i in range(a.frames)]
    if not (inputs / f"missing.shard1_{a.frames - 1:07d}.bin").exists():
        g.write_inputs(inputs, plan, 2026_11_29, T_RAW)
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:/usr/bin:{os.environ['PATH']}")
    env["LD_LIBRARY_PATH"] = (str(g.BINARY.resolve().parents[1] / "external/n2k") + ":"
                              + env.get("LD_LIBRARY_PATH", ""))
    cases = [dict(tag="b128_float32_no_int4", beams=128, format="float32", int4=False)]
    for beams in (128, 256):
        for center in ("median", "clipped_mean"):
            cases.append(dict(tag=f"b{beams}_none_int4_{center}", beams=beams, format="none",
                              int4=True, center=center))
    results = {"frames": a.frames, "T_raw": T_RAW, "binary": str(g.BINARY), "cases": {}}
    for case in cases:
        res = run_case(a.work, inputs, a.frames, case, env)
        results["cases"][case["tag"]] = res
        print(f"== {case['tag']}: rc {res['rc']} wall {res['wall_s']:.1f} s")
        for name, v in sorted(res["kernels"].items(), key=lambda kv: -kv[1]["med_ms"]):
            print(f"  {v['n']:>4} x med {v['med_ms']:7.3f}  max {v['max_ms']:7.3f} ms  {name}")
        for kind in ("memset", "d2h"):
            for nbytes, v in res[kind].items():
                print(f"  {v['n']:>4} x med {v['med_ms']:7.3f}  max {v['max_ms']:7.3f} ms  "
                      f"{kind} {int(nbytes):>11d} B")
    path = a.results or a.work / "bench_int4.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"results -> {path}")
    sys.exit(1 if any(r["rc"] != 0 for r in results["cases"].values()) else 0)


if __name__ == "__main__":
    main()
