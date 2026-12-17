#!/bin/bash
# Waits for campaign.py to end, then for each finished run: wait until pirate closes that run, fetch its results,
# run match.py and write <label>_cruce.json in the campaign folder.
C=~/frb_tests/campanas/2026-12-01_256frb_con_dither
cd ~/frb_tests/injector256
while pgrep -f "python campaign.py" >/dev/null; do sleep 30; done
for label in 2_256frb_sin_rfi 3_256frb_con_rfi_m1; do
    [ -e $C/${label}_kotekan ] || { echo "$(date +%T) $label: no hubo corrida"; continue; }
    p=$(cut -d: -f2 $C/${label}_pirate.txt); d=$(basename $p)
    echo "$(date +%T) $label: espero que pirate cierre $d"
    while ssh -o BatchMode=yes charts-ops@192.168.100.2 "pgrep -f 'pirate_frb run server $p/'" >/dev/null; do sleep 30; done
    sleep 60    # sifter/FETCH flush
    mkdir -p pirate_results/$d
    scp -q -o BatchMode=yes charts-ops@192.168.100.2:$p/{all_events.log,sifter_events.csv,baseband_flags.csv,server.log} pirate_results/$d/
    ~/venv-frb/bin/python match.py $(readlink -f $C/${label}_kotekan) pirate_results/$d > $C/${label}_cruce.json 2>&1
    echo "$(date +%T) $label: cruce en $C/${label}_cruce.json"
done
echo "$(date +%T) listo"
