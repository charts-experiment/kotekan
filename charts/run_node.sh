#!/bin/bash
# Start a CHARTS run on the node: write a copy of the config with the run's output directory
# and antennas, check it, and start kotekan in the background.
#
# Usage: charts/run_node.sh [-o OUTDIR] [-a ANTENNAS] [-p PYTHON] [-n] [config.yaml]
#   -o  output directory, which must be empty or not exist (default /data/corr/corr_<MMDD>)
#   -a  antennas, comma-separated (default: CHARTS_CONNECTED_INPUTS of charts-constants
#       origin/main, read through the clone in $CHARTS_CONSTANTS_REPO or ~/charts-constants)
#   -p  python with pyyaml, numpy and astropy (default: the charts-utils venv)
#   -n  write and check the config copy, but do not start kotekan
#   config defaults to charts/config/64antennas_corr_triggered_baseband.yaml
#
# Run it as your user: only kotekan is started with sudo. It stops by itself when the config's
# rawFileWrite stages reach exit_after_n_files, or with `curl localhost:12048/stop`.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
helper="$repo/charts/ci/node_smoke_check.py"
kotekan="$repo/build/kotekan/kotekan"
constants_repo=${CHARTS_CONSTANTS_REPO:-$HOME/charts-constants}
python="$HOME/charts-utils/.venv/bin/python"
outdir="/data/corr/corr_$(date +%m%d)"
antennas=""
antennas_from="-a"
dry_run=0

usage() {
    sed -n '/^# Usage:/,/^$/s/^# \{0,1\}//p' "$0" >&2
    exit 2
}

while getopts "o:a:p:nh" opt; do
    case $opt in
        o) outdir=$OPTARG ;;
        a) antennas=$OPTARG ;;
        p) python=$OPTARG ;;
        n) dry_run=1 ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
config=$(realpath "${1:-$repo/charts/config/64antennas_corr_triggered_baseband.yaml}")

if [[ $EUID -eq 0 ]]; then
    echo "error: run as your user; only kotekan is started with sudo" >&2
    exit 2
fi
if [[ -n "$(ls -A "$outdir" 2> /dev/null)" ]]; then
    echo "error: $outdir is not empty; rawFileWrite would overwrite its files. Use -o" >&2
    exit 2
fi
if [[ $dry_run -eq 0 ]] && { pgrep -x kotekan > /dev/null || curl -s -m 2 -o /dev/null localhost:12048/status; }; then
    echo "error: another kotekan is running" >&2
    exit 2
fi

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
run_config="$outdir/$(basename "$config")"
"$python" "$helper" prepare "$config" "$run_config" --output-dir "$outdir" \
    --antennas "$antennas" > "$outdir/prepare.log"
# kotekan converts the yaml with python3, which needs pyyaml.
PATH="$(dirname "$python"):$PATH" "$kotekan" --check-config -c "$run_config" \
    > "$outdir/check_config.log" 2>&1 || {
    echo "error: --check-config failed, see $outdir/check_config.log" >&2
    exit 1
}

cat > "$outdir/run_node.txt" << EOF
kotekan: $(git -C "$repo" describe --tags --always --dirty)
config: $config
antennas: $antennas (from $antennas_from)
EOF
cat "$outdir/run_node.txt"

if [[ $dry_run -eq 1 ]]; then
    echo "config copy: $run_config (not started: -n)"
    exit 0
fi

# kotekan runs from the repo root: the configs' kernel_path is relative to it.
cd "$repo"
sudo -b sh -c 'exec nohup "$0" -c "$1" > "$2" 2>&1' "$kotekan" "$run_config" "$outdir/kotekan.log"
sleep 5
if ! pgrep -x kotekan > /dev/null; then
    echo "error: kotekan exited, see $outdir/kotekan.log" >&2
    exit 1
fi
echo "kotekan started, log: $outdir/kotekan.log"
if grep -q chartsTriggeredBasebandReadout "$run_config"; then
    echo "baseband dump: $python $repo/charts/trigger_baseband.py --duration 1 --wait"
fi
echo "stop: curl localhost:12048/stop"
