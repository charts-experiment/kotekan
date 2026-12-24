# `charts/` — Config & Data-Path Rules

- **Canonical GPU stage paths:** Declare every `cudaProcess` stage at `/gpu/gpu_<N>` (e.g., `/gpu/gpu_0`) so `/gpu_profile/gpu/gpu_<N>` and `/trackers` stay uniform across nodes. Enforced by `charts/ci/validate_charts_configs.py`.
- **Frequency shards:** 672 coarse channels split into 2 × 336 (`coarse_freq_start` / `freq_offset` = `0` and `336`). Shards must not overlap and must fit within `charts_full_band_channels` (`lib/core/chartsConstants.hpp`).
- **Sign convention (2026-12-14):** Correlator stores `S_ab = Σ x_a·conj(x_b)` (`x ∝ exp(+i k p·ŝ)`, real = high nibble). Analysis scripts and format-2 gains use `v = conj(x)`. Conjugate once on raw read, nowhere else (`charts/SIGN_CONVENTION.md`).
- **Config validation:** After any config edit, run:
  - `python3 charts/ci/validate_charts_configs.py`
  - `bash charts/ci/check_configs.sh build/kotekan/kotekan`
- **Production sensitivity:** `charts/config/64antennas_corr*.yaml`, `64antennas_direct_tracker*.yaml`, and `64antennas_record.yaml` run on the node. Never commit raw data, `.npz`/ad-hoc gain files, or personal campaign directories.
