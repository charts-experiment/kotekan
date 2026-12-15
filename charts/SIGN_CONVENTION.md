# CHARTS sign convention

Decided 2026-12-14. It applies to every stage and script that reads CHARTS voltages or correlations, in kotekan and in charts-utils. Read it before changing code that decodes samples, unpacks correlations, applies gains or computes steering phases.

## Summary

- The F-engine, `cudaShuffleAstron`, the correlator and the baseband files stay as they are. Their data go as **exp(+i k p·ŝ)**.
- Analysis code works with the conjugate, **v ∝ exp(−i k p·ŝ)**.
- Code that reads raw data conjugates **once**, where it reads. Nothing after that conjugates again.

## Definitions

| Symbol | Meaning |
|---|---|
| p | antenna position (m) |
| ŝ | unit vector towards the source |
| k | 2πν/c |
| x | F-engine sample: one byte, real part in the high nibble, imaginary part in the low nibble, each 4-bit two's complement (metadata type `int4x2`) |
| v | conj(x), the voltage of the analysis convention |
| a, r | logical CHARTS antenna a, raw kotekan element r = N − 1 − a |

## Raw data (not changed)

| Product | Content | Plane wave from ŝ |
|---|---|---|
| F-engine bytes, network frames, triggered baseband (`.data`, HDF5) | x | exp(+i k p·ŝ) |
| Correlator output | S_ab = Σ x_a·conj(x_b) | exp(+i k (p_a − p_b)·ŝ) |

- Where S is stored: for logical a < b, raw elements ra = N−1−a and rb = N−1−b, the block of receivers Y = ra//2 ≥ X = rb//2, slot `[ra%2][rb%2]`. Use `charts_utils.core.io.load_gpu_corr_frame` instead of indexing by hand.
- Why the correlator gives S: `cudaShuffleAstron` swaps the nibbles, so TCC receives the real part in the low nibble, as its 4-bit path expects. TCC conjugates operand B, giving Σ A·conj(B).
- x has the frequency axis within a channel in its natural order. v has it reversed.

## Analysis convention (charts-utils)

| Quantity | Definition |
|---|---|
| Voltage | v = conj(x) ∝ exp(−i k p·ŝ) |
| Visibilities, covariance | R_ab = Σ v_a·conj(v_b) = conj(S_ab) |
| Geometric model | R_ab ∝ exp(−i k (p_a − p_b)·ŝ) (`charts_utils.cal.coordinates.geometric_visibility_phase`) |
| Gains | v_obs,a = g_a·v_a, so R_obs,ab = g_a·conj(g_b)·R_ab. Gain files have `format_version` 2. |
| Beam towards ŝ0 | B = Σ_a exp(+i k p_a·ŝ0)·v_a / g_a |
| Coherent dedispersion of v | sign −1: the filter for v is conj(H_x(−f)), both the in-channel axis and the phase reversed (`charts_utils.pulsar.fold.coherent_dedisperse` and `charts_utils.core.beam_tracker.dedisperse_coherent`, default −1; `--dd-sign -1`; +1 doubles the smearing on Vela) |

## Conversions

These are the only places where a conjugate belongs.

| From | To | Operation |
|---|---|---|
| byte | v | decode x (real = high nibble), then conjugate |
| byte, decoded with real = low nibble | v | that decode gives i·conj(x) = i·v. The common factor i cancels in visibilities and powers, but not in absolute phases. |
| stored S | R | R = conj(S) (`charts_utils.core.io.corr_from_astron_storage`) |
| HDF5 baseband, raw dumps | v | conjugate on read (`charts_utils.core.io.fengine_voltage`, used by `BasebandReader` and `RawBasebandReader`) |
| gain g (format 2) | gain of x | conj(g). On the GPU, S_ab is calibrated by dividing by conj(g_a)·g_b. That is the `cudaVisibilityCalibrator` table 1/(conj(g_Y)·g_X) built from format-2 gains. |

## Rules

1. Don't change the F-engine packing, `cudaShuffleAstron` or the correlator to change the sign.
2. A new reader of raw data conjugates once, where it reads, and says so in a comment or docstring.
3. Don't add conjugations anywhere else. If a result looks mirrored, find the reader that skipped the conjugate or applied it twice.
4. Gains passed between tools are format 2 (domain of v). Convert to the domain of x with conj(g), only where they are applied.
5. Any new stage that forms beams or fits phases needs a test: a simulated plane wave with x ∝ exp(+i k p·ŝ) must peak at ŝ, not at −ŝ.

## Status of existing code (2026-12-14)

- charts-utils follows this convention. Its notation is the one of this document. The baseband
  readers return v through `fengine_voltage`, the only function that conjugates decoded bytes, so
  scripts use `block.voltages` as they are; `lut_tables` conjugates inside each table entry; the
  GPU loaders return R = conj(S).
- `cudaVisibilityCalibrator` is consistent with format-2 gains.
- Direct beam tracker (`cudaDirectBeamTracker`):
  - Samples: with `int4x2_real_high_nibble: false` (the default and every config) it reads the low
    nibble as real and gets i·v, already in the analysis convention. Its steering phase
    exp(+i k p·ŝ0) is the beam of the table above, so it points at ŝ0. Setting
    `int4x2_real_high_nibble: true` would give x and mirrored beams with the same weights.
  - Gains: with `conjugate_gains: false` (the default and every config) the correctors are those of
    format-2 gains: 1/g (`inverse`), conj(g)/|g| (`phase_only`) or conj(g) (`matched`), all with the
    phase of 1/g. This is right. The tracker and KLT configs load
    `charts/config/gains/gains_sun_20261202_672x64.npy` as a format-2 placeholder (from the
    2026-12-02 15-input array `[0..7, 32..38]`, matching
    `gains_sun_20261202T172651_20261202T173249.npz`); the older `gains_sun_transit_1027_*.npy`
    files remain only for the legacy loader unit tests.
  - Open item (#78 task 1): `gains_sun_20261202_672x64.npy` predates the 12-08 C0/C1 swap
    (inputs 32/33), the 12-11 22-antenna expansion (missing inputs 8, 9, 12, 13, 42, 43, 45, 46),
    and the 12-11/12-13 RFSoC restarts, so it will not phase the current array. Re-solve on the
    first Sun transit after Kotekan comes back.
  - The recorded beams (`complex64`, `fp16`, `int8x2`, or `int4x2` with low nibble = real, high
    nibble = imag) are i·B; coherent dedispersion of them uses sign −1, as for v.
- MVDR (`chartsMvdr`, `chartsMVDRBeams`) follows this convention: R = conj(S), gains loaded
  without conjugation (`conjugate_gains: false`) and removed as G⁻¹ R G⁻ᴴ, steering vector
  d = exp(−i k p·ŝ0). It has not run on sky data.
- The KLT spatial filter (`chartsKltSpatialFilter`) loads gains through the same loader with the
  same default; the rest of it has not been reviewed against this document.
- Open item: the `cudaShuffleAstron` kernel rewritten in PR #65 has not been checked bit for bit against baseband. Earlier kernels were.

## CHORD kernels (baseband beamformer, upchannelizer, FRB beamformer)

These kernels come from CHIME, which samples in the second Nyquist zone, where sampling conjugates the signal. Their phases assume data ∝ exp(−i k p·ŝ). CHARTS samples in the first zone. To use them:

- Feed the bytes x with XOR 0x88. The kernels take offset-8 input (`int4x2_swapped_withoffset`).
- Use the gains of x: W = 1/conj(g), with g in format 2.
- Invert the dish table in the `telescope:` block: `grid_x_idx` → 7 − `grid_x_idx`, `grid_y_idx` → 7 − `grid_y_idx`, and negate `feed_pos_disp_m`. This turns exp(+i k p·ŝ) into a common phase times exp(−i k p·ŝ), so both beamformers point at ŝ and not at the mirror. Fine channels come out in increasing frequency. Document the inversion where the table is generated.
- Check with the Sun that the source appears in the right beam of both beamformers.

## Evidence

- Sky sign: the fringe rate of the Sun in the stored products, with no gains applied, on 2026-12-02 (60 baselines) and 2026-12-09 (51 baselines). Every baseline had the same sign, on lower- and upper-sideband chains alike (kotekan#66).
- Correlator: correlating the triggered baseband over the same spectra reproduced the stored products bit for bit in 336 of 336 channels, on three captures from two builds (corr_1202_2 events 304 and 305, corr_1209 event 1). conj(S) matched in none.
- Spectrum: coherent dedispersion of Vela on v needs sign −1.

## Why this convention

charts-utils already worked with v, and the results were correct, so the convention was kept. The alternative was to make x the convention everywhere, with no conjugates and the sign of every geometric phase flipped. It was considered and rejected on 2026-12-14.
