---
name: kotekan-upstream-ci
description: >-
  Upstream CHIME/CHORD kotekan testing, Boost/pytest suites, CI container reproduction,
  job selection (`ci_select_jobs.py`), and REST runtime introspection workflows.
---

# Upstream Kotekan CI, Testing, and Runtime Introspection

Use this guide when syncing from `root/develop` (`kotekan/kotekan`), touching upstream core/stage files, or reproducing upstream CI checks (`.github/workflows/main.yaml`). For standard CHARTS builds and tests, see root `AGENTS.md` and `.agents/skills/kotekan-setup-and-run/SKILL.md`.

## Upstream Test Suites

`<build>` is `build` locally or `build-2404` in CI containers (repo mounted at `/code/kotekan`). If `/opt/kotekan_env` exists, put `/opt/kotekan_env/bin` first on `PATH` (needed by `test_timeUtil` for `astropy`).

```bash
# Upstream CI gcc Test configuration (add -DUSE_CUDA=ON for GPU)
cmake -S . -B <build> -DCMAKE_BUILD_TYPE=Test -DWITH_BOOST_TESTS=ON -DWERROR=ON -DCCACHE=ON
cmake --build <build> -j$(expr $(nproc) / 2) [--target kotekan_core]

# Static config check and upstream batch YAML suites
<build>/kotekan/kotekan --check-config config/<file>.yaml      # or --dry-run
config/ci-tests/run_tests.sh <build>/kotekan/kotekan 2m config/ci-tests/cpu_batch   # or gpu_batch

# Boost unit tests (tests/boost)
PATH=/opt/kotekan_env/bin:$PATH tests/boost/run_boost_tests.sh -v -t 30 <build>/tests/boost
<build>/tests/boost/test_<name>

# Multi-instance shell tests
for t in tests/ci-scripts/push_pull/*.sh; do bash "$t" <build>/kotekan/kotekan; done

# Legacy upstream pytest suite (in containers on large hosts use -n 4, never -n auto)
KOTEKAN_BUILD_DIRNAME=<build> PYTHONPATH=$PWD/python pytest -v -x -rs -m serial tests/[test_<name>.py]
KOTEKAN_BUILD_DIRNAME=<build> PYTHONPATH=$PWD/python pytest -v -x -rs -n 4 --dist=loadfile -m 'not serial' tests/
```

## CI Job Selection & Containers

- `tools/ci_select_jobs.py` picks CPU, GPU, and PTX jobs in `.github/workflows/main.yaml` from changed files; update its patterns if a CPU build/test starts referencing `lib/cuda`, `lib/hip`, `lib/opencl`, `lib/gpu`, `julia/`, or `docs/`.
- Reproducing upstream CI containers (podman; docker daemon may not be available):
  ```bash
  podman run --rm -it -v $PWD:/code/kotekan -w /code/kotekan localhost/u2404-cpu bash   # localhost/u2404 for GPU
  ```

## Runtime REST Introspection (Default Port 12048)

```bash
curl -s localhost:12048/buffers | python3 -m json.tool
curl -s 'localhost:12048/buffer_frame?name=<buffer>'
```

## Upstream Sync Checklist

See `charts/CONTRIBUTING.md` §6 for the full `sync/upstream-YYYY-MM` merge procedure from `root/develop` into `kotekan_charts_next`. Check upstream changes in `lib/dpdk`, `lib/cuda/cudaCommand*`, `lib/cuda/cudaProcess*`, `lib/cuda/cudaSync*`, `lib/core`, `lib/metadata`, `CMakeLists.txt`, and `cmake/` first.
