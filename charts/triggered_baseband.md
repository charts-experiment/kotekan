# Triggered baseband readout

`chartsTriggeredBasebandReadout` keeps the last `num_frames_buffer` input frames of every
stream and, on a REST trigger, copies an interval of them for the antennas in
`selected_antennas` into its output buffers. `bufferMerge` and `BasebandWriter` then write the
copy to `<root_path>/baseband_raw_<event_id>/`. Example: `charts/config/64antennas_corr_triggered_baseband.yaml`.

## Configuration

| Key | Meaning |
|---|---|
| `in_bufs`, `out_bufs`, `freq_ids` | One entry per stream. Stream i holds channels `freq_ids[i] + k`, k = 0 … n_i − 1. |
| `samples_per_data_set` | Spectra per input frame. |
| `num_elements` | Raw elements per input row. |
| `selected_antennas` | Logical antennas copied, in output order. |
| `num_frames_buffer` | Input frames retained as history; the input buffer must hold more. |
| `output_spectra_per_frame` | Spectra per output chunk. |
| `spectra_per_second` | Spectrum rate R. |
| `max_dump_samples` | Longest capture, in spectra. |
| `capture_timeout` | Extra seconds to wait for data still to arrive (default 30). |
| `endpoint` | REST path (default `<stage>/trigger`). |
| `readout_status` | Name shared with `BasebandWriter`, which reports disk progress. |
| `freq_start_mhz`, `freq_step_mhz` | Centre of channel 0 and channel spacing, for mode dispersed (default `charts_frequency_start_hz` and `charts_channel_width_hz` from `chartsConstants.hpp`). A negative step is allowed. |

The output buffers must have room for a whole capture: `ceil(L / output_spectra_per_frame)`
frames, where L is the capture length in spectra.

## Triggers

`POST <endpoint>` with a JSON body. One event at a time: a trigger is refused while the
previous one is being copied or written.

| `mode` | Interval | Extra keys |
|---|---|---|
| `next` (default) | the next `duration_seconds` after the newest retained spectrum | `duration_seconds` |
| `previous` | the last `duration_seconds` of the history | `duration_seconds` |
| `spectrum` | `duration_seconds` from `start_spectrum` | `duration_seconds`, `start_spectrum` |
| `dispersed` | a window per channel that follows the dispersion sweep | see below |

Modes next, previous and spectrum copy one interval common to all channels.

### Mode `dispersed`

```json
{"event_id": 123, "mode": "dispersed", "dm": 1000.0, "dm_error": 1.6,
 "ref_freq_mhz": 501.3, "toa_spectrum": 92118550560, "toa_error_s": 0.016,
 "width_s": 0.1, "pad_s": 0.05}
```

`toa_spectrum` is the spectrum at which the burst reaches `ref_freq_mhz`. `toa_unix_ns` (Unix
ns) may replace it; the stage converts it with the newest retained frame of the first stream.
`dm_error`, `toa_error_s` and `pad_s` default to 0.

For channel q with centre f(q) = `freq_start_mhz + q · freq_step_mhz` and half-width
b = |`freq_step_mhz`| / 2, with `D(f, dm) = k_dm · dm · (f⁻² − f_ref⁻²)` taken over
f ∈ {f(q) − b, f(q) + b} and dm ∈ {max(0, DM − dm_error), DM + dm_error}:

- `start_q = toa + floor(R · (min D − toa_error_s − pad_s))`
- `end_q = toa + ceil(R · (max D + width_s + toa_error_s + pad_s))`

Every channel of the node is copied over `[start_q, start_q + L)`, with
`L = max over channels of (end_q − start_q)`. With DM 0 and no errors or padding this is mode
spectrum with `start_spectrum = toa`. `kotekan::charts::dispersed_window` in
`lib/core/chartsDispersion.hpp` computes the window.

The trigger only carries node-independent values, so a coordinator can send the same body to
every X-engine node; each node computes the windows of its own channels. A request whose
earliest window has already left the history is rejected. The copy starts from the oldest
spectrum any channel needs, and waits for data still to arrive.

## Replies and status

The reply holds `event_id`, `status`, `mode`, `start_spectrum`, `capture_spectra`
(L) and `duration_seconds`. In mode dispersed `start_spectrum` is the earliest `start_q`, and
`channels` lists `{"freq_id", "freq_mhz", "start_spectrum"}` per local channel, ordered by
freq_id.

`GET <endpoint>` returns the stage state, the retained interval of every stream and every
event with its status (`waiting`, `capturing`, `staged`, `done` or `error`), byte counts,
`mode` and, for dispersed events, `channels`.

## Files

`baseband_raw_<event_id>/baseband_<event_id>_<freq_id>` holds, for each stream, records of a
96-byte `BasebandMetadata` followed by `[spectrum, frequency, selected antenna]` bytes (4-bit
real in the high nibble, 4-bit imaginary in the low nibble, two's complement). These samples are
x ∝ exp(+i k p·ŝ): a reader conjugates them once to get the voltage v of the analysis code
(`charts/SIGN_CONVENTION.md`).
`antenna_selection.json` maps the antenna axis to logical antennas.

In mode dispersed, row r of chunk k holds spectrum `start_q + k · output_spectra_per_frame + r`
of channel q, `frame_fpga_seq` is that spectrum for the stream's first channel and
`event_start_fpga` is the earliest `start_q`. `dispersion.json` records the trigger, R,
`output_spectra_per_frame`, `k_dm`, L and `start_q` per channel.

## Tools

- `charts/trigger_baseband.py`: sends a trigger (`--mode dispersed --dm … --toa-spectrum …`),
  to several nodes with `--nodes URL …`, and with `--wait` follows the events to the disk.
- `charts/scripts/baseband_dispersed.py DIR [DIR …] --out FILE.npz`: merges the dispersed dumps of
  several nodes into complex `data[freq, time, antenna]`, aligned by `start_q`.
- `charts/convert_baseband_raw2h5.py`: converts dumps of the other modes to HDF5.
