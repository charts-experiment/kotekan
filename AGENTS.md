# CHARTS Kotekan — Agent Guide

Fork of `kotekan` (`charts-experiment/kotekan`) for the CHARTS radio telescope.

## Branches & Upstream Sync
- `kotekan_charts_next`: integration branch (all PRs target this).
- `kotekan_charts`: production node branch (releases via PR from `next` only).
- `kotekan_charts_trillium`: HPC/Slurm branch (exclusively holds `test_charts/slurm/`).
- `root/develop` (`kotekan/kotekan`): upstream CHIME/CHORD repo, merged periodically into `next`.
- **Protect mergeability:** Prefer new `charts*`/`cuda*` files over editing upstream files. Never bulk-reformat or strip comments in untouched upstream files.

## Directory Map

**Active CHARTS paths (focus here):**
- `charts/` — production YAML configs (`charts/config/`), CI validators (`charts/ci/`), docs (`SIGN_CONVENTION.md`, `CONTRIBUTING.md`), live scripts (`charts/scripts/`).
- `test_charts/` — CHARTS CUDA test/benchmark binaries (`CMakeLists.txt`, `EXCLUDE_FROM_ALL`), simulation framework (`sim/`), pytest suite (`tests/`).
- `lib/cuda/` — CHARTS GPU commands/kernels (`cudaDirectBeamTracker*`, `cudaBeamTrackerV5*`, `cudaChartsBeamformer*`, `cudaShuffleAstron*`, `cudaCorrelatorAstron*`, `cudaVisibilityCalibrator*`, `cudaAntennaMask*`, `cudaBiSLC*`, `cudaTransientTrigger*`, `cudaRfiMitigation*`, `cudaPirateBeamQuantize*`, `cudaBeamUpchannelize*`, `charts*.hpp`). See `lib/cuda/AGENTS.md`.
- `lib/stages/` — CHARTS CPU stages (`charts*`, `pirateNetworkSend.*`, `sengineNetworkSend.*`, `runMetadataWriter.*`, `correlationAVX.*`).
- `lib/dpdk/` — RFSoC packet handlers (`rfsocHandler*.hpp`, `dpdkCore.cpp`, `zeroSamples.cpp`).
- `lib/core/chartsConstants.hpp`, `lib/core/chartsDispersion.hpp`, `lib/metadata/chartsMetadata.*`, `lib/utils/charts*`.

**Upstream-only / do-not-scan paths:**
- `external/` (vendored deps), `julia/` (CHIME/CHORD PTX generator), `docs/` (upstream Sphinx/Doxygen), `tests/` (legacy upstream Boost/pytest), `config/` (upstream CHIME/CHORD configs), `lib/hip/`, `lib/opencl/`.

## CHARTS Invariants
- **Sign convention (decided 2026-12-14):** Raw data (F-engine bytes `x` with real = high nibble, correlator output `S_ab = Σ x_a·conj(x_b)`, baseband dumps) go as `exp(+i k p·ŝ)`. Analysis code works with `v = conj(x) ∝ exp(-i k p·ŝ)` and format-2 gains (`g` in domain of `v`). Conjugate **once** where raw data are read, nowhere else. Read `charts/SIGN_CONVENTION.md` before changing sample decoding, correlation unpacking, gains, or steering phases.
- **Indexing & framing:** Raw kotekan element `r = N - 1 - a` for CHARTS antenna `a` (receiver `r // 2`, pol `r % 2`). Lower-triangle baseline index `a*(a+1)/2 + b` (`a >= b`). 672 coarse channels split into 2 × 336 shards (`freq_offset` / `coarse_freq_start` = `0` and `336`).
- **Constants:** Mirror telescope parameters from sibling `../charts-constants` via `lib/core/chartsConstants.hpp`; never hardcode instrument values.
- **Realtime & error handling:** Soft-realtime multi-GPU pipeline; avoid hot-path allocations and lock contention. Prefer `FATAL_ERROR` over passing suspect data, but never call `FATAL_ERROR` in a destructor or `noexcept` function (it raises `SIGTERM` then throws).
- **Config structure:** Declare `cudaProcess` stages at `/gpu/gpu_<N>` (enforced by CI). See `charts/AGENTS.md`.

## Build & Test Commands

Target the local GPU with `-DCMAKE_CUDA_ARCHITECTURES=native` (or `89` for RTX 4090, `120` for RTX 5090; CUDA 13+ drops `compute_61`). Binary builds at `build/kotekan/kotekan`.

```bash
# 1. Configure & build kotekan (Release required for DPDK/node throughput)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
  -DUSE_CUDA=ON -DUSE_DPDK=ON -DUSE_NUMA=ON -DUSE_HDF5=OFF -DWERROR=OFF
cmake --build build -j$(nproc) --target kotekan

# 2. Build & run test_charts C++/CUDA binaries (excluded from default build)
#    List all targets: grep -E 'add_executable\(' test_charts/CMakeLists.txt
cmake --build build -j$(nproc) --target test_tracker_sign_convention test_bislc_suite test_phase1_gains_loader
./build/test_charts/test_tracker_sign_convention

# 3. CHARTS CI config validation (mirrors .github/workflows/charts_ci.yaml)
python3 charts/ci/validate_charts_configs.py --self-test
python3 charts/ci/validate_charts_configs.py
bash charts/ci/check_configs.sh build/kotekan/kotekan

# 4. CHARTS Python tests
pytest test_charts/tests/<test_file>.py -q

# 5. Formatting (for touched files; CI uses clang-format-18 + black)
clang-format-18 -i <touched C++/CUDA files>
tools/lint.sh
```

## Detailed Guides & Skills
- `.agents/skills/kotekan-setup-and-run/SKILL.md` — workstation/node setup, `uv` venv, replay/live/sim pipelines, REST steering CLI, troubleshooting.
- `.agents/skills/kotekan-upstream-ci/SKILL.md` — upstream CHIME/CHORD Boost/pytest/container tests, `ci_select_jobs.py`, and REST buffer introspection.
- `lib/cuda/AGENTS.md` — shared CUDA stream locking and named GPU memory ownership rules.
- `charts/AGENTS.md` — CHARTS config, production sensitivity, and data-format rules.
- `charts/SIGN_CONVENTION.md` — full sign-convention proofs, conversions, and stage status.
- `charts/CONTRIBUTING.md` — branching, releases, Trillium sync, and upstream merge workflow.
