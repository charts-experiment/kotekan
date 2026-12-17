"""Stratified selection of simulated FRBs: per set, N_IN with DM <= DM_IN_MAX (quartiles of DM,
spread over a secondary variable) and N_OUT with DM in [DM_OUT_MIN, DM_OUT_MAX] (pirate searches DM <= 1179).

    ~/venv-frb/bin/python select_frbs.py manifests/ selection.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np

SETS = {  # manifest, secondary variable to spread within each DM bin
    "A": ("A_snr_fijo.csv", "width_s"),
    "B": ("B_amplitud_fija.csv", "snr_esperado"),
    "NEG": ("negativos.csv", "width_s"),
    "P": ("parcial.csv", "snr_visible_esperado"),
}
N_IN, N_OUT = 48, 16
DM_IN_MAX, DM_OUT_MIN, DM_OUT_MAX = 1100.0, 1200.0, 3000.0
MAX_LEN_S = 90.0
SEED = 20261201


def sweep_dm(row):
    # NEG sweeps like its positive pair; its own `dm` is for a different frequency index
    return float(row.get("dm_equivalente_pos") or row["dm"])


def pick(rows, n, key2, rng, used_ids):
    rows = [r for r in rows if r["id"] not in used_ids]
    dms = np.array([sweep_dm(r) for r in rows])
    edges = np.quantile(dms, np.linspace(0, 1, 5))
    out = []
    for i in range(4):
        hi = dms <= edges[i + 1] if i == 3 else dms < edges[i + 1]
        b = [r for r, ok in zip(rows, (dms >= edges[i]) & hi) if ok]
        b.sort(key=lambda r: float(r[key2]))
        k = n // 4
        # evenly spaced over the secondary variable, with a random phase
        pos = ((np.arange(k) + rng.random()) * len(b) / k).astype(int)
        out += [b[p] for p in pos]
    return out


def main():
    mdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    used_ids = set()
    selected = []
    for name, (fname, key2) in SETS.items():
        rows = [r for r in csv.DictReader(open(mdir / fname)) if float(r["largo_s"]) <= MAX_LEN_S]
        inside = [r for r in rows if sweep_dm(r) <= DM_IN_MAX]
        outside = [r for r in rows if DM_OUT_MIN <= sweep_dm(r) <= DM_OUT_MAX]
        for r in pick(inside, N_IN, key2, rng, used_ids) + pick(outside, N_OUT, key2, rng, used_ids):
            used_ids.add(r["id"])
            selected.append({
                "name": r["name"], "set": name, "fil_path": r["fil_path"],
                "dm": float(r["dm"]), "sweep_dm": sweep_dm(r),
                "in_dm_range": sweep_dm(r) <= 1179.0,
                "width_ms": 1e3 * float(r["width_s"]),
                "snr_expected": float(r.get("snr_esperado") or r.get("snr_visible_esperado") or "nan"),
                "t_top_s": float(r["t_top_s"]), "len_s": float(r["largo_s"]),
                "nsamp": int(r["nsamp"]), "sweep_s": float(r["barrido_s"]),
                "edge": r.get("borde", ""),
            })
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    print(f"{len(selected)} FRBs -> {out}")


if __name__ == "__main__":
    main()
