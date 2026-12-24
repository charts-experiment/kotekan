# `lib/cuda/` — GPU Stage Rules

Several `cudaProcess` stages share one GPU and coordinate on two device-wide resources:

- **CUDA streams:** Each command runs on one stream derived from its stage's `cuda_stream_base`: copy-in `3*base+0`, copy-out `3*base+1`, kernel `3*base+2` (overridable via command `cuda_stream`). Queuing locks per stream, so stages sharing a base serialize; independent pipelines should use distinct bases.
- **Non-blocking `execute()`:** Enqueue only onto the command's own `cuda_stream_id`. Never block in `execute()` (stream locks are held); put blocking waits in `wait_on_precondition()`. Stages using streams above their own three must raise `num_cuda_streams`.
- **Named GPU memory:** `get_gpu_memory` and `get_gpu_memory_array` are device-wide and owned by the first stage that claims them; a second stage is refused. Share GPU memory across stages only via GPU ring buffers. Any command allocating a region lazily in `execute()` must call `register_gpu_memory_name` in its constructor so `--dry-run` catches conflicts.
- **Sign & format invariants:** Do not flip `cudaShuffleAstron` or `cudaCorrelatorAstron` to change sign. Read `charts/SIGN_CONVENTION.md` before modifying sample decoding, gain conjugation, or beam steering kernels.
- **Upstream sync:** Prefer adding new `cuda*`/`charts*` files over editing upstream `cudaCommand.*`/`cudaProcess.*`/`cudaDeviceInterface.*`.
