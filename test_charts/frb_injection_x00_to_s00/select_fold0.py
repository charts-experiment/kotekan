"""Selection for the ms-x00 night test: the T24b fold-0 test FRBs of sets C, D and E (file id % 5 == 0, never
used to train T24b) plus the FRBs of the current selection.csv, all with sweep DM <= 1100.

    ~/venv-frb/bin/python select_fold0.py manifests/ selection.csv selection_noche.csv
"""

import csv
import sys
from pathlib import Path

NEW_SETS = {"C": "C_snr_barrido.csv", "D": "D_snr_bajo.csv", "E": "E_catalogo.csv"}
DM_MAX = 1100.0
MAX_LEN_S = 90.0


def main():
    mdir, old, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = [r for r in csv.DictReader(open(old)) if float(r["sweep_dm"]) <= DM_MAX]
    n_old = len(rows)
    for name, fname in NEW_SETS.items():
        for r in csv.DictReader(open(mdir / fname)):
            if int(r["id"]) % 5 or float(r["dm"]) > DM_MAX or float(r["largo_s"]) > MAX_LEN_S:
                continue
            rows.append({
                "name": r["name"], "set": name, "fil_path": r["fil_path"],
                "dm": float(r["dm"]), "sweep_dm": float(r["dm"]), "in_dm_range": True,
                "width_ms": 1e3 * float(r["width_s"]), "snr_expected": float(r["snr_esperado"]),
                "t_top_s": float(r["t_top_s"]), "len_s": float(r["largo_s"]),
                "nsamp": int(r["nsamp"]), "sweep_s": float(r["barrido_s"]), "edge": "",
            })
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} FRBs ({n_old} from {old.name}, {len(rows) - n_old} new fold-0 C/D/E) -> {out}")


if __name__ == "__main__":
    main()
