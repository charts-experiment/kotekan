#!/bin/bash
# After campaign_20261202.py ends: for each finished run, wait until pirate closes it and writes its evaluation,
# fetch the results and run match.py into <label>_cruce.json in the campaign folder.
C=~/frb_tests/campanas/2026-12-02_256frb_y_ruido_65min
S="ssh -o BatchMode=yes -o ConnectTimeout=10 charts-ops@192.168.100.2"
cd ~/frb_tests/injector256
echo "$(date +%T) espero a campaign_20261202.py"
while pgrep -f "campaign_20261202.py" >/dev/null; do sleep 30; done
for label in 1_256frb_sin_rfi 2_256frb_sin_rfi_10min_ritmo_corregido 3_solo_ruido_65min_sin_rfi; do
    [ -e $C/${label}_kotekan ] || { echo "$(date +%T) $label: no hubo corrida"; continue; }
    p=$(cut -d: -f2 $C/${label}_pirate.txt); d=$(basename $p)
    echo "$(date +%T) $label: espero la evaluación de pirate en $d"
    for _ in $(seq 120); do $S "test -s $p/eval_x00.txt" && break; sleep 30; done
    mkdir -p pirate_results/$d
    scp -q -o BatchMode=yes charts-ops@192.168.100.2:$p/{all_events.log,sifter_events.csv,baseband_flags.csv,server.log,eval_x00.txt,umbral.txt,stage_times.txt} pirate_results/$d/
    ~/venv-frb/bin/python match.py $(readlink -f $C/${label}_kotekan) pirate_results/$d > $C/${label}_cruce.json 2>&1
    echo "$(date +%T) $label: cruce en $C/${label}_cruce.json"
done
echo "$(date +%T) listo"
