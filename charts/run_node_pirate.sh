#!/bin/bash
# Start the correlator and the beamformer -> pirate in one kotekan, with triggered baseband of
# up to 10 s: probe the RFSoC time (about 5 s), write the run's config, check it, and start
# kotekan in the background.
#
# Usage: charts/run_node_pirate.sh [-w WEIGHTS_DIR] [-s SERVER_IP] [-l LOCAL_IP] [-P PORT]
#                                  [-o OUTDIR] [-a ANTENNAS] [-p PYTHON] [-n]
#   -w  directory with weights_fine_shard{0,1}.{npy,json} (default $CHARTS_BEAM_WEIGHTS, else
#       ~/charts-utils/gains/beamformer/current)
#   -s  pirate receiver (default $CHARTS_PIRATE_SERVER_IP)
#   -l  local address of the link to pirate (default $CHARTS_PIRATE_LOCAL_IP)
#   -P  TCP port of the pirate receiver (default $CHARTS_PIRATE_PORT)
#   -o  output directory, which must be empty or not exist (default /data/corr/corr_<MMDD>)
#   -a  antennas, comma-separated: run metadata and baseband (default: CHARTS_CONNECTED_INPUTS of
#       charts-constants origin/main, read through the clone in $CHARTS_CONSTANTS_REPO or
#       ~/charts-constants). The beams use the antennas of the weights
#   -p  python with charts_constants, numpy, astropy and pyyaml (default: the charts-utils venv)
#   -n  write and check the probe config, but do not start kotekan
#
# Run it as your user: only kotekan is started with sudo. Start the pirate receiver first; while
# it is down its frames are dropped and the correlator goes on. The run stops by itself after
# 24 h, or with `curl localhost:12048/kill` (/stop ends the run but leaves the process open).

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
config="$repo/charts/config/64antennas_corr_beamform_pirate.yaml"
pirate_live="$repo/charts/scripts/pirate_live.py"
kotekan="$repo/build/kotekan/kotekan"
constants_repo=${CHARTS_CONSTANTS_REPO:-$HOME/charts-constants}
python="$HOME/charts-utils/.venv/bin/python"
weights=${CHARTS_BEAM_WEIGHTS:-$HOME/charts-utils/gains/beamformer/current}
server_ip=${CHARTS_PIRATE_SERVER_IP:-}
local_ip=${CHARTS_PIRATE_LOCAL_IP:-}
port=${CHARTS_PIRATE_PORT:-}
outdir="/data/corr/corr_$(date +%m%d)"
antennas=""
antennas_from="-a"
dry_run=0

usage() {
    sed -n '/^# Usage:/,/^$/s/^# \{0,1\}//p' "$0" >&2
    exit 2
}

refuse() {
    echo "error: $*" >&2
    exit 2
}

kotekan_running() {
    pgrep -x kotekan > /dev/null || curl -s -m 2 -o /dev/null localhost:12048/status
}

check_config() { # config, log
    # kotekan converts the yaml with python3, which needs pyyaml.
    PATH="$(dirname "$python"):$PATH" "$kotekan" --check-config -c "$1" > "$2" 2>&1 || {
        echo "error: --check-config failed, see $2" >&2
        exit 1
    }
}

while getopts "w:s:l:P:o:a:p:nh" opt; do
    case $opt in
        w) weights=$OPTARG ;;
        s) server_ip=$OPTARG ;;
        l) local_ip=$OPTARG ;;
        P) port=$OPTARG ;;
        o) outdir=$OPTARG ;;
        a) antennas=$OPTARG ;;
        p) python=$OPTARG ;;
        n) dry_run=1 ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
[[ $# -eq 0 ]] || usage

[[ $EUID -ne 0 ]] || refuse "run as your user; only kotekan is started with sudo"
for shard in 0 1; do
    for ext in npy json; do
        [[ -f "$weights/weights_fine_shard$shard.$ext" ]] \
            || refuse "no weights_fine_shard$shard.$ext in $weights. Use -w"
    done
done
weights=$(realpath "$weights")
[[ -n "$server_ip" && -n "$local_ip" && -n "$port" ]] \
    || refuse "the pirate address is incomplete. Use -s, -l and -P"
[[ -z "$(ls -A "$outdir" 2> /dev/null)" ]] \
    || refuse "$outdir is not empty; rawFileWrite would overwrite its files. Use -o"
if [[ $dry_run -eq 0 ]] && kotekan_running; then
    refuse "another kotekan is running"
fi
[[ -x "$kotekan" ]] || refuse "$kotekan not found: build kotekan first"

if [[ -z "$antennas" ]]; then
    # The list on GitHub, not the clone's working tree, which may hold local edits.
    git -C "$constants_repo" fetch -q origin main
    antennas=$(git -C "$constants_repo" show origin/main:charts_constants/constants.py \
        | "$python" -c 'import sys
ns = {}
exec(sys.stdin.read(), ns)
print(",".join(map(str, ns["CHARTS_CONNECTED_INPUTS"])))')
    antennas_from="charts-constants $(git -C "$constants_repo" rev-parse --short origin/main)"
fi

mkdir -p "$outdir"
outdir=$(realpath "$outdir")
common=(--out "$outdir" --weights-dir "$weights" --signal-antennas "$antennas")
"$python" "$pirate_live" probe "${common[@]}" > "$outdir/prepare.log"
check_config "$outdir/probe.yaml" "$outdir/check_config_probe.log"

cat > "$outdir/run_node.txt" << EOF
kotekan: $(git -C "$repo" describe --tags --always --dirty)
config: $config
antennas: $antennas (from $antennas_from)
weights: $weights
$(cd "$weights" && sha256sum weights_fine_shard0.npy weights_fine_shard1.npy)
EOF
cat "$outdir/run_node.txt"
df -h --output=avail,target "$outdir"

if [[ $dry_run -eq 1 ]]; then
    check_config "$config" "$outdir/check_config.log"
    echo "probe config: $outdir/probe.yaml (not started: -n)"
    exit 0
fi

# kotekan runs from the repo root: the configs' kernel_path is relative to it.
cd "$repo"
echo "probe: reading the RFSoC time"
# The records, not the exit status, tell whether the probe worked: live fails without them.
sudo "$kotekan" -c "$outdir/probe.yaml" > "$outdir/probe.log" 2>&1 \
    || echo "warning: the probe ended with an error, see $outdir/probe.log" >&2
for _ in $(seq 30); do
    kotekan_running || break
    sleep 1
done
"$python" "$pirate_live" live "${common[@]}" --config "$config" --server-ip "$server_ip" \
    --local-ip "$local_ip" --port "$port" >> "$outdir/prepare.log" || {
    echo "error: no live config, see $outdir/probe.log and $outdir/prepare.log" >&2
    exit 1
}
check_config "$outdir/live.yaml" "$outdir/check_config.log"

sudo -b sh -c 'exec nohup "$0" -c "$1" > "$2" 2>&1' "$kotekan" "$outdir/live.yaml" "$outdir/kotekan.log"
sleep 5
if ! pgrep -x kotekan > /dev/null; then
    echo "error: kotekan exited, see $outdir/kotekan.log" >&2
    exit 1
fi
echo "kotekan started, log: $outdir/kotekan.log"
echo "baseband dump: $python $repo/charts/trigger_baseband.py --event-id 1 --duration 10 --wait"
echo "stop: curl localhost:12048/kill"
