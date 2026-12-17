#!/bin/bash
# Prueba rfiall por etapas: revisión, luego cada corrida N (DESDE..HASTA, por defecto 1..3) por separado.
# Antes de la corrida con FRB carga en memoria los bloques FRB de prep_rfi (lo único que el productor GPU lee
# del disco). Se detiene en la primera corrida que no termine bien.
set -uo pipefail
cd "$(dirname "$0")"
PY=~/venv-frb/bin/python
log() { echo "$(date '+%F %T') etapas: $*"; }

log "revisión"
$PY rfiall_x00.py --check || { log "revisión con problemas; detenido"; exit 1; }
for n in $(seq ${DESDE:-1} ${HASTA:-3}); do
    if [ "$n" = 2 ]; then
        log "$n: cargando en memoria los FRB"
        $PY -c "import csv; print(*(f'prep_rfi/frb/{r[\"name\"]}.s{s}.npy' for r in csv.DictReader(open('schedule.csv')) for s in (0, 1)), sep='\n')" \
            | xargs cat > /dev/null
    fi
    log "corrida $n"
    $PY rfiall_x00.py --desde $n --hasta $n || { log "la corrida $n no terminó bien; detenido"; exit 1; }
done
log "todas las corridas terminaron"
