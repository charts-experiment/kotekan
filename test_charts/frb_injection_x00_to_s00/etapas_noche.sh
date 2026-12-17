#!/bin/bash
# Noche ms-x00 por etapas, sin superponer nada (2026-12-14, tras la falla de la corrida 2):
#   1. espera que termine preparar_noche.sh (copia y cuantización de los FRB, usa el disco /mnt/A01);
#   2. revisión de noche_ms_x00.py --check;
#   3. por cada corrida N (desde DESDE, por defecto 2): carga en memoria lo que el productor lee del disco
#      (series de RFI, banco y FRB de la variante rfi) y envía solo esa corrida (--desde N --hasta N).
# Se detiene en la primera corrida que no termine bien.
set -uo pipefail
cd "$(dirname "$0")"
C=~/frb_tests/campanas/2026-12-14_noche_x00
PY=~/venv-frb/bin/python
log() { echo "$(date '+%F %T') etapas: $*"; }

log "1: esperando que termine la preparación"
while pgrep -f "preparar_noche.s[h]" > /dev/null; do sleep 20; done
grep -q "listo: schedule.csv" $C/preparar.log || { log "la preparación no terminó bien; detenido"; exit 1; }

log "2: revisión"
$PY noche_ms_x00.py --check || { log "revisión con problemas; detenido"; exit 1; }

for n in $(seq ${DESDE:-2} 6); do
    log "3.$n: cargando en memoria RFI y FRB"
    cat prep_rfi/rfibeam*.npy prep_rfi/pool.s*.npy > /dev/null
    $PY -c "import csv; print(*(f'prep_rfi/frb/{r[\"name\"]}.s{s}.npy' for r in csv.DictReader(open('schedule.csv')) for s in (0, 1)), sep='\n')" \
        | xargs cat > /dev/null
    log "3.$n: corrida $n"
    $PY noche_ms_x00.py --desde $n --hasta $n || { log "la corrida $n no terminó bien; detenido"; exit 1; }
done
log "todas las corridas terminaron"
