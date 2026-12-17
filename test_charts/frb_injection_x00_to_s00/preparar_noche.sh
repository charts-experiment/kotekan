#!/bin/bash
# Prepares the FRB set of the ms-x00 night test (instructions in
# ~/frb_tests/campanas/2026-12-14_noche_x00/INSTRUCCIONES.md):
#   1. copies the C/D/E manifests from ms-s00 and builds selection_noche.csv + schedule_noche.csv;
#   2. copies the new .fil from ms-s00 in batches of 64, quantizes both variants, deletes the .fil;
#   3. swaps schedule.csv for the new one (the old one stays as schedule_256.csv).
# Safe to run while a noise-only run is sending: low priority, few workers. Step 3 must end before run 3 starts.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/venv-frb/bin/python
W=${WORKERS:-6}
export OMP_NUM_THREADS=1
SRC=charts-ops@192.168.100.2:/mnt/Search/software_and_tools/projects/simulador_FRB/outputs_comparacion_21504

echo "$(date +%T) manifiestos y calendario"
for s in C_snr_barrido D_snr_bajo E_catalogo; do
    rsync -a $SRC/$s/manifest.csv manifests/$s.csv
done
$PY select_fold0.py manifests/ selection.csv selection_noche.csv
$PY schedule.py selection_noche.csv schedule_noche.csv --gap-mean-s 4 --gap-min-s 2

$PY - <<'PYEOF'
import csv
from pathlib import Path
rows = list(csv.DictReader(open("schedule_noche.csv")))
paths = {r["name"]: r["fil_path"] for r in csv.DictReader(open("selection_noche.csv"))}
todo = [r for r in rows if not all(Path(f"prep_{v}/frb/{r['name']}.s{s}.npy").exists()
                                   for v in ("norfi", "rfi") for s in (0, 1))]
nfr = open("schedule_noche.csv.nframes").read()
for b in range(0, len(todo), 64):
    k = f"noche_batch{b // 64}"
    with open(f"{k}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(todo[b:b + 64])
    open(f"{k}.csv.nframes", "w").write(nfr)
    open(f"{k}.files", "w").write("".join(paths[r["name"]] + "\n" for r in todo[b:b + 64]))
print(f"{len(todo)} FRB por preparar")
PYEOF

for b in noche_batch*.csv; do
    k=${b%.csv}
    echo "$(date +%T) $k: copiando"
    rsync -a --bwlimit=300000 --files-from=<(sed 's|.*/outputs_comparacion_21504/||' $k.files) $SRC/ fil_tmp/
    find fil_tmp -name '*.fil' -exec mv {} fil/ \;
    for v in norfi rfi; do
        echo "$(date +%T) $k: preparando $v"
        nice -n 10 $PY prepare.py --variant $v --only frb --schedule $b --workers $W > prep_${v}_$k.log 2>&1
    done
    rm -f fil/*.fil
done

[ -e schedule_256.csv ] || { cp schedule.csv schedule_256.csv; cp schedule.csv.nframes schedule_256.csv.nframes; }
cp schedule_noche.csv.nframes schedule.csv.nframes.new && mv schedule.csv.nframes.new schedule.csv.nframes
cp schedule_noche.csv schedule.csv.new && mv schedule.csv.new schedule.csv
echo "$(date +%T) listo: schedule.csv = schedule_noche.csv ($(($(wc -l < schedule.csv) - 1)) FRB)"
