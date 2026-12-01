# CHARTS X-engine → FRB searches (pirate and s-engine)

Integration branch `feat/beamform64-network-send`: the CHARTS fp16/tensor-core beamformer
(`beamform-64-fp16-tc`) with the int4 FRB outputs, merged with `feat/pirate-network-send`
(`pirateNetworkSend`, `sengineNetworkSend`). Temporary: clean PRs will follow.

## Data path

```
RFSoC (DPDK) -> rfsocHandlerShuffle + zeroSamples (masks)          one chain per shard (2 shards,
  -> cudaChartsBeamformerCommand: upchannelize U=32, beamform B=128|256,   10752 fine channels each)
     integrate K=10 -> float32 intensity [48][10752][B] per 51.2 ms frame
     -> int4 quantizer (lib/cuda/cudaChartsInt4Quantizer.*)
          |-> pirate minichunk ring on the GPU -> cudaChartsMinichunkOutput -> pirateNetworkSend
          |-> s-engine rows (every frame)      -> cudaOutputData          -> sengineNetworkSend
```

Both outputs come from the same codes and are enabled independently.

## Codes (both outputs)

- FRB sample = 320 spectra = 1.0667 ms; 48 samples per frame.
- Per (beam, channel) causal statistics: centre m and spread s from the samples of each frame
  (`int4_center`: `median` = p50 and (p84 − p16)/2, Hyndman–Fan type 8, the pirate reference rule;
  or `clipped_mean`), samples beyond m ± 4s not used, running then exponential update over
  `int4_window_frames` (20 ≈ 1 s), warm-up `int4_warmup_frames`.
- q = clamp(rint((x − m)·2/s), −7, 7). **−8 = masked**: missing data, statically flagged channel,
  series not warm, degenerate statistics.
- Known effect: on K = 10 power sums `median` leaves ≈ +0.10σ per channel after reconstruction;
  `clipped_mean` ≈ +0.004σ.

## pirate output

- Host frame = one minichunk of 256 samples (273 ms) of one shard: Part A float16
  `[B][F][2]` (scale, offset: 0.5·c with c = √(21504/N_good) from the static mask, 0.5 for flagged
  channels, offset 0), then Part B int4 `[B][F][128 B]`, sample 2k in the low nibble, −8 masked.
- `fpga_seq_num` = minichunk start, a multiple of 81920; the first one sent is a multiple of
  655360 (2048 samples) and only after warm-up; seq gaps are gaps; a minichunk is sent one frame
  after its last sample.
- Config: beamformer `pirate_ring_minichunks`, `gpu_mem_pirate_ring`; `cudaChartsMinichunkOutput`
  placed **before** the beamformer command (`out_buf`, `copy_beam_range`); `pirateNetworkSend`
  (`num_beams`, `freq_channel_range` [10752·shard, 10752·(shard+1)), `server_ip`, `local_ip`).
- Status: bit-exact against the Python reference (`test_charts/tests/test_minichunk_output_gpu.py`,
  `test_charts/sim/int4_quantizer.py` packs like pirate's `protocol.pack_int4`); stage Boost test
  passes. **Not yet run against a real `pirate_frb` server.**

## s-engine output

- Host frame = 48 samples × B beams × 10752 channels at 4 bits, level q + 7 (15 for −8),
  channels reversed; shard 0 sends subbands [2, 4), shard 1 [0, 2).
- Validated: loopback byte-exact (`test_sengine_loopback_gpu.py`), 10 min real time at 128 and
  256 beams over the direct link to the S-node with 0 losses.
- Live run with RFSoC data: `charts/scripts/sengine_live.py` (probe for the RFSoC epoch, then
  live config).

## Network

FRB data network 192.168.100.0/24, one /30 per direct link (no switch, no gateway): ms-x00
192.168.100.1 ↔ ms-s00 192.168.100.2 (100 GbE now; 4 × 25 GbE breakout later). s-engine port 4000,
pirate one receiver per shard (e.g. 5000, 5001). Stages take literal IPs.

## Open questions for the pirate team

1. Centre estimator: does the live server detrend each channel? (median vs clipped_mean)
2. Statistics window and clip (20 frames, 4σ); resuming after a long gap without re-aligning to 655360.
3. Timing: `dt_ns_per_seq` must be an integer; 10/3 µs is not (3333 drifts ≈ 8.6 s/day).
4. Server version/branch to use, and GPU capacity at 128 / 256 beams.

## Build

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
```
