#!/bin/bash
# Clock offset ms-s00 - ms-x00 over the direct link (ms-s00's request, 2026-12-03). Usage: clock_offset.sh > clock_before.txt
echo "# $(hostname) $(date -u +%FT%T.%NZ)"
echo "## timedatectl (ms-x00)"; timedatectl
echo "## chronyc tracking (ms-x00)"; chronyc tracking 2>&1 || echo "chronyc no está instalado"
echo "## timedatectl timesync-status (ms-x00)"; timedatectl timesync-status 2>&1
echo "## timedatectl (ms-s00)"; ssh -o BatchMode=yes charts-ops@192.168.100.2 timedatectl
echo "## offset s00-x00 (ssh date, 5 veces)"
for i in 1 2 3 4 5; do
    a=$(date +%s.%N); b=$(ssh -o BatchMode=yes charts-ops@192.168.100.2 date +%s.%N); c=$(date +%s.%N)
    python3 -c "print(f'offset s00-x00 = {$b-($a+$c)/2:+.4f} s, rtt {$c-$a:.4f} s')"
done
echo "## offset s00-x00 (una sesión ssh abierta, clock_ping.py)"; ~/venv-frb/bin/python "$(dirname "$0")/clock_ping.py"
