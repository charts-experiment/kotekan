# CHARTS C++/Python interface contracts

This document records the exact binary and index conventions shared by kotekan
(CHARTS fork) and the sibling `charts-utils` Python package. Change both sides
together; see `charts/CONTRIBUTING.md` for the review rules on sensitive files.

## 1. Raw-file metadata: full `chartsMetadata` vs compact header

`lib/stages/rawFileWrite.cpp` writes each frame as a little-endian record:

1. `uint32 metadata_size` (4 bytes, not counted in `metadata_size` itself).
2. `metadata_size` bytes of serialized metadata.
3. The raw frame payload, immediately at byte offset `4 + metadata_size`.

With `compact_metadata: false`, the metadata is the full
`chartsMetadataFormat` from `lib/metadata/chartsMetadata.cpp`
(`sizeof(chartsMetadataFormat)` = **3032 bytes** on the production Linux ABI:
`CHARTS_META_MAX_DIM = 8`, `CHARTS_META_MAX_DIMNAME = 20`,
`CHARTS_META_MAX_FREQ = charts_full_band_channels = 672`, and a 16-byte
`timeval`). The fields the Python readers rely on are:

| Offset | Type | Field |
|---|---|---|
| 0 | `int32` | `frame_counter` (bytes 4–7 are padding) |
| 8 | `int64` | `fpga_seq_num` |
| `metadata_size - 8` (3024) | `uint64` | `time0_fpga` (UNIX UTC microseconds of the first spectrum in the frame) |

With `compact_metadata: true`, `rawFileWrite` writes a **24-byte** compact
header instead: the `uint32` size prefix is `24`, bytes 4–20 are the first 16
bytes of the full serialization (`frame_counter` at 0, `fpga_seq_num` at 8),
and bytes 20–28 are the last 8 bytes (`time0_fpga`). This is exactly what
`charts_utils.core.beam_tracker` parses: `TrackerFrameHeader`
(`charts_utils/core/beam_tracker.py`) reads `frame_counter` at metadata offset
0, `fpga_seq_num` at offset 8, and `time0_fpga` at `metadata_size - 8`, for
either 3032 or 24. Any change to the first 16 or last 8 bytes of
`chartsMetadataFormat`, or to the compact layout, breaks those readers.

## 2. Antenna ordering: `kotekan_raw` vs `charts_logical`

GPU correlation frames, raw voltage buffers, and baseband HDF5 datasets store
the **raw Kotekan element axis**, which is globally reversed relative to
CHARTS logical antenna indices:

```
raw element r  ==  CHARTS antenna N - 1 - a        (a = N - 1 - r)
```

For 64 elements, logical antennas 0, 31, 32, 63 map to raw rows 63, 32, 31, 0.
With two polarizations, raw element `r` is receiver `r // 2`, polarization
`r % 2`. The canonical Python helpers are
`charts_utils.core.antenna_indices.charts_to_kotekan_raw()` and
`charts_to_kotekan_raw_indices()`; `charts_utils.cal.kotekan_calibration`
reorders gain columns with them before building calibration tables, and the
baseband reader remaps `kotekan_raw` datasets to logical indices (new HDF5
files must declare `antenna_order = "kotekan_raw"` or `"charts_logical"`).
The CUDA direct-beam tracker applies the same reversal through
`DirectBeamTrackerConfig::raw_elem_to_physical_ant()`
(`lib/cuda/cudaDirectBeamTracker.hpp`) when `antenna_order` is `"descending"`.

## 3. 4-bit sample packing and correlator conjugation

`DirectInputFormat` (`lib/cuda/cudaDirectBeamTracker.hpp`) selects the nibble
interpretation for 4+4-bit complex voltages:

| Value | Name | Convention |
|---|---|---|
| 0 | `INT4X2` | two's complement; **low** nibble = real, **high** nibble = imag |
| 1 | `INT4X2_SWAPPED_WITHOFFSET` | biased unsigned; **high** nibble = real + 8, **low** nibble = imag + 8 (subtract 8 to recover the signed value) |
| 2 | `INT4X2_SWAPPED` | two's complement; **high** nibble = real, **low** nibble = imag (CHARTS RFSoC) |

The F-engine packs the real part in the **high** nibble, while kotekan's 4-bit
correlator reads the low nibble as real. The net effect is an imaginary-sign
flip: the GPU correlator stores `S[Y, X] = sum conj(v_Y) * v_X` instead of
`x_a * conj(x_b)`. `charts_utils` (`load_gpu_corr_frame` /
`corr_from_astron_storage`) conjugates the loaded frame back to the
`V_ab = x_a * conj(x_b)` convention; the HDF5 voltage path needs no fix-up.
Visibility sign conventions are defined once in
`charts_utils/beamforming/README.md` and referenced from the charts-utils
README ("Sign convention").

## 4. `cudaVisibilityCalibrator` calibration table

`lib/cuda/cudaVisibilityCalibrator.cpp` loads a **little-endian, C-ordered
(`fortran_order: False`), complex64 (`<c8`) `.npy`** file with shape

```
(n_freq, n_blocks, 2, 2)
```

where `n_blocks` and `block_size` (fixed at 2) come from the stage config and
`n_freq` must cover `freq_offset + num_local_freq`. The table is laid out
exactly like a raw GPU correlation frame: the baseline axis is the lower
triangle in `baseline_index` order — `(0,0), (1,0), (1,1), (2,0), ...` — with
`n_baselines = n_recv * (n_recv + 1) / 2` receivers (`n_recv = n_ant / 2`).
Because the correlator output is `conj(v_Y) * v_X`, the table holds
`1 / (conj(g_Y) * g_X)` per stored product, computed by
`charts_utils.cal.kotekan_calibration.gains_to_visibility_calibration()` from
gains in CHARTS logical order (reordered to raw elements internally). NaN,
infinite, or zero gains produce a factor of 0, zeroing flagged data.

### Path drift to fix

The canonical generator is `scripts/pipelines/kotekan_vis_calibrator.py` in
charts-utils. Some kotekan configs and docs still reference the old location
`scripts/kotekan_vis_calibrator.py`; update those references (and any copied
commands) to the `scripts/pipelines/` path when touching them.

## 5. `chartsConstants.hpp` parity with `charts-constants`

`lib/core/chartsConstants.hpp` mirrors the sibling `charts-constants` package
(`charts_constants/constants.py`). Shared values include the speed of light,
`k_dm`, the 2457.6 MHz ADC sampling clock, 8192-sample FPGA FFT, 10/3 us
spectrum period (300,000 spectra/s), 0.3 MHz channel width, 672 full-band
channels (2 shards x 336 local), the 32x upchannelization factor, 256
antennas at 0.6 m spacing, the Carén/Calán site coordinates, the antenna
reference coordinates, and the CPT packet framing constants (5482-byte total
raw packet). Do not hardcode instrument values elsewhere; change both files
together. `test_charts/tests/test_constants_parity.py` guards this parity —
run it whenever either side changes.
