#!/bin/bash
# Prepares the 256-FRB set in batches of 64 .fil (disk): copy from ms-s00, quantize both variants, delete the .fil.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/venv-frb/bin/python
W=${WORKERS:-12}
export OMP_NUM_THREADS=1
$PY - <<'PYEOF'
import csv
rows = list(csv.DictReader(open("schedule.csv")))
paths = {r["name"]: r["fil_path"] for r in csv.DictReader(open("selection.csv"))}
nfr = open("schedule.csv.nframes").read()
for b in range(0, len(rows), 64):
    with open(f"batch{b // 64}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows[b:b + 64])
    open(f"batch{b // 64}.csv.nframes", "w").write(nfr)
    open(f"batch{b // 64}.files", "w").write("".join(paths[r["name"]] + "\n" for r in rows[b:b + 64]))
PYEOF
for b in batch*.csv; do
    k=${b%.csv}
    echo "$(date +%T) $k: copiando"
    rsync -a --bwlimit=300000 --files-from=<(sed 's|.*/outputs_comparacion_21504/||' $k.files) \
        charts-ops@192.168.100.2:/mnt/Search/software_and_tools/projects/simulador_FRB/outputs_comparacion_21504/ fil_tmp/
    find fil_tmp -name '*.fil' -exec mv {} fil/ \;
    for v in norfi rfi; do
        echo "$(date +%T) $k: preparando $v"
        $PY prepare.py --variant $v --only frb --schedule $b --workers $W > prep_${v}_$k.log 2>&1
    done
    rm -f fil/*.fil
done
echo "$(date +%T) banco de ruido y beams de RFI"
$PY prepare.py --variant norfi --only pool --workers $W > prep_norfi.log 2>&1
$PY prepare.py --variant rfi --only pool --workers $W > prep_rfi_pool.log 2>&1
$PY prepare.py --variant rfi --only rfibeam --workers $W > prep_rfi.log 2>&1
echo "$(date +%T) listo"
