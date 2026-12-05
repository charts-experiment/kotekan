#!/bin/bash

# This script generates the Julia-based CUDA kernels.
# Run it from the kotekan base directory like ./julia/bin/make_kernels.sh

set -euxo pipefail

./julia/bin/bb.sh
./julia/bin/frb.sh
./julia/bin/upchan.sh
