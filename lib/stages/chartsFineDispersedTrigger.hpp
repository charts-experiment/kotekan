#ifndef CHARTS_FINE_DISPERSED_TRIGGER_HPP
#define CHARTS_FINE_DISPERSED_TRIGGER_HPP

#include "chartsConstants.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace kotekan {

/// IEEE-754 binary16 (uint16_t) to float32 conversion via 256 KiB static LUT.
inline const std::array<float, 65536>& fp16_to_float_lut() {
    static const std::array<float, 65536> lut = []() {
        std::array<float, 65536> tbl{};
        for (uint32_t h = 0; h < 65536U; ++h) {
            const uint32_t sign = (h >> 15) & 1U;
            const uint32_t exp = (h >> 10) & 0x1FU;
            const uint32_t mant = h & 0x3FFU;
            float val = 0.0f;
            if (exp == 0U) {
                if (mant != 0U) {
                    val = std::ldexp(static_cast<float>(mant), -24);
                }
            } else if (exp == 31U) {
                val = (mant == 0U) ? std::numeric_limits<float>::infinity()
                                   : std::numeric_limits<float>::quiet_NaN();
            } else {
                val = std::ldexp(static_cast<float>(1024U + mant), static_cast<int>(exp) - 25);
            }
            tbl[h] = sign ? -val : val;
        }
        return tbl;
    }();
    return lut;
}

inline float fp16_bits_to_float(uint16_t h) {
    return fp16_to_float_lut()[h];
}

/// Parse comma-separated frequency notch ranges (e.g. "357.5-380.0,414-418").
inline std::vector<std::pair<double, double>> parse_fine_notch_ranges_mhz(const std::string& spec) {
    std::vector<std::pair<double, double>> out;
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const std::size_t dash = token.find('-');
        if (dash == std::string::npos) {
            continue;
        }
        try {
            const double lo = std::stod(token.substr(0, dash));
            const double hi = std::stod(token.substr(dash + 1));
            if (std::isfinite(lo) && std::isfinite(hi) && hi >= lo) {
                out.emplace_back(lo, hi);
            }
        } catch (...) {
        }
    }
    return out;
}

/// Exact fine-channel center frequencies matching cudaBeamUpchannelize.cu and
/// charts_utils.core.beam_tracker.fine_filterbank_frequencies_mhz.
inline std::vector<double> compute_fine_channel_freqs_mhz(const std::vector<int>& subbands,
                                                          std::size_t n_local_freq,
                                                          std::size_t upchan_factor,
                                                          double freq_start_mhz,
                                                          double coarse_step_mhz,
                                                          bool invert_fine_freq_order) {
    const std::size_t uf = std::max<std::size_t>(1, upchan_factor);
    std::vector<double> offsets(uf, 0.0);
    if (uf > 1) {
        // Matches np.fft.fftshift(np.fft.fftfreq(uf, d=1.0)) -> [-uf/2 .. +uf/2-1] / uf
        const int half = static_cast<int>(uf / 2);
        for (std::size_t k = 0; k < uf; ++k) {
            const double cyc_k = static_cast<double>(static_cast<int>(k) - half) / static_cast<double>(uf);
            if (invert_fine_freq_order) {
                const std::size_t rev = uf - 1 - k;
                const double cyc_rev =
                    static_cast<double>(static_cast<int>(rev) - half) / static_cast<double>(uf);
                offsets[k] = -cyc_rev * std::abs(coarse_step_mhz);
            } else {
                offsets[k] = cyc_k * std::abs(coarse_step_mhz);
            }
        }
    }

    std::vector<double> freqs;
    freqs.reserve(subbands.size() * n_local_freq * uf);
    for (int sb : subbands) {
        const double sb_base =
            freq_start_mhz + static_cast<double>(sb) * static_cast<double>(n_local_freq) * coarse_step_mhz;
        for (std::size_t f = 0; f < n_local_freq; ++f) {
            const double fc = sb_base + static_cast<double>(f) * coarse_step_mhz;
            for (std::size_t k = 0; k < uf; ++k) {
                freqs.push_back(fc + offsets[k]);
            }
        }
    }
    return freqs;
}

/// Per-beam target metadata and DM search window configuration.
struct FineBeamTargetSpec {
    uint32_t beam_id = 0;
    std::string target_name = "unassigned";
    std::string role = "science"; // "science" | "canary" | "veto"
    double ra_deg = 0.0;
    double dec_deg = 0.0;
    bool enabled = true;
    double target_dm = 0.0;      ///< Center DM (<= 0 uses default blind DM grid)
    double dm_half_width = 4.0;  ///< Half-width around target_dm
    double dm_step = 0.5;        ///< Step size around target_dm
    std::vector<double> dm_trials; ///< Explicit DM trial list (overrides target_dm/half_width/step)
};

/// Configuration for the full-band 18.75 kHz real-time dispersed trigger engine.
struct FineDispersedConfig {
    std::vector<int> subbands = {0, 1};
    std::size_t n_local_freq = 336;
    std::size_t upchan_factor = 16;
    std::size_t fine_collapse_factor = 1; ///< 1 = full 18.75 kHz; 2/4 collapses adjacent fine ch
    bool invert_fine_freq_order = true;
    double freq_start_mhz = 300.0;
    double coarse_step_mhz = 0.3;
    double dt_bin_s = 16.0 * 20.0 * charts::constants::fpga_time_resolution_s; // 1.06667 ms
    double sample_period_s = charts::constants::fpga_time_resolution_s;
    std::size_t samples_per_frame = 15360;
    std::size_t bins_per_frame = 48;
    std::size_t max_beams = 8;
    double history_s = 28.0;
    std::vector<uint32_t> veto_beam_ids = {7};
    float snr_threshold = 7.5f;
    float dm0_ratio_min = 1.5f;
    float max_veto_beam_ratio = 0.45f;
    float veto_snr_max = 5.0f;
    float rfi_ch_sigma = 5.0f; ///< Dynamic per-frame narrowband RFI channel outlier threshold
    double cooldown_s = 30.0;
    std::string rfi_notch_ranges_mhz = "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0";
    /// Default blind DM grid spanning DM = 20..1000 when a beam has no specific target DM.
    std::vector<double> default_dm_trials = {
        20.0,  35.0,  55.0,  68.0,  90.0,  120.0, 160.0, 210.0, 270.0, 333.0,
        400.0, 461.0, 528.0, 610.0, 710.0, 820.0, 830.0, 910.0, 1000.0};
};

/// Trigger candidate emitted by FineChannelDispersedEngine.
struct FineDispersedEvent {
    uint32_t beam_id = 0;
    uint32_t veto_beam_id = 0;
    std::string target_name;
    double ra_deg = 0.0;
    double dec_deg = 0.0;
    double dm = 0.0;
    float snr = 0.0f;
    float snr_dm0 = 0.0f;
    float dm0_ratio = 0.0f;
    float veto_snr = 0.0f;
    float veto_ratio = 0.0f;
    uint32_t width_bins = 1;
    double width_ms = 0.0;
    uint64_t toa_unix_ns = 0;      ///< Arrival UTC ns at highest active frequency f_high
    int64_t fpga_seq_fhigh = 0;    ///< FPGA sample seq at peak arrival at f_high
    int64_t fpga_seq_flow = 0;     ///< FPGA sample seq at peak arrival at f_low
    double sweep_s = 0.0;          ///< In-band dispersion sweep duration f_high -> f_low
    double f_low_mhz = 300.0;
    double f_high_mhz = 489.15;
    int64_t bin_index = 0;
    std::array<float, 4> subband_snrs = {0.0f, 0.0f, 0.0f, 0.0f};
    float min_loo_snr = 0.0f;
    float max_subband_frac = 0.0f;
};

struct FineDispersedStats {
    uint64_t frames_processed = 0;
    uint64_t total_bins = 0;
    uint64_t alerts_emitted = 0;
    uint64_t rejected_dm0 = 0;
    uint64_t rejected_veto = 0;
    uint64_t rejected_subband = 0;
    uint64_t rejected_cross_beam = 0;
    uint64_t rejected_cooldown = 0;
    uint64_t ema_reseeds = 0;
    uint64_t dynamic_rfi_channels_last = 0;
    double last_frame_ms = 0.0;
    double ema_frame_ms = 0.0;
    std::size_t active_channels = 0;
    std::size_t total_channels = 0;
    std::size_t ring_capacity_bins = 0;
    std::size_t ring_bytes = 0;
};

/**
 * @class FineChannelDispersedEngine
 * @brief Full-band real-time fine-channel (18.75 kHz / 1.067 ms) incoherent dedispersion and
 *        multi-beam RFI veto engine with wrap-padded int8 z-score ring buffer for SIMD-vectorized
 *        sub-second latency across DM = 20..1000 pc cm^-3.
 */
class FineChannelDispersedEngine {
public:
    static constexpr std::size_t kRingPad = 96U;
    static constexpr float kZQuantScale = 10.0f; // 0.1 sigma resolution, range [-12.7, +12.7] sigma
    static constexpr std::array<std::size_t, 6> kBoxcarWidths = {1, 2, 4, 8, 16, 24};
    static constexpr std::size_t kMaxBoxcarW = 24U;

    FineChannelDispersedEngine() = default;

    void configure(const FineDispersedConfig& cfg) {
        _cfg = cfg;
        _cfg.fine_collapse_factor = std::max<std::size_t>(1, _cfg.fine_collapse_factor);
        _cfg.dt_bin_s = std::max(1.0e-5, _cfg.dt_bin_s);
        _cfg.max_beams = std::max<std::size_t>(1, _cfg.max_beams);

        const auto full_freqs = compute_fine_channel_freqs_mhz(
            _cfg.subbands, _cfg.n_local_freq, _cfg.upchan_factor, _cfg.freq_start_mhz,
            _cfg.coarse_step_mhz, _cfg.invert_fine_freq_order);
        const std::size_t raw_nf = full_freqs.size();
        const std::size_t col = _cfg.fine_collapse_factor;
        _n_total_ch = raw_nf / col;
        const auto notches = parse_fine_notch_ranges_mhz(_cfg.rfi_notch_ranges_mhz);

        _active_ch_indices.clear();
        _active_freqs_mhz.clear();
        _active_ch_indices.reserve(_n_total_ch);
        _active_freqs_mhz.reserve(_n_total_ch);

        for (std::size_t c = 0; c < _n_total_ch; ++c) {
            double f_sum = 0.0;
            bool notched = false;
            for (std::size_t k = 0; k < col; ++k) {
                const double fm = full_freqs[c * col + k];
                f_sum += fm;
                for (const auto& nr : notches) {
                    if (fm >= nr.first && fm <= nr.second) {
                        notched = true;
                        break;
                    }
                }
                if (notched) {
                    break;
                }
            }
            if (!notched) {
                _active_ch_indices.push_back(c);
                _active_freqs_mhz.push_back(f_sum / static_cast<double>(col));
            }
        }
        _n_active_ch = _active_freqs_mhz.size();

        if (_n_active_ch > 0) {
            _f_low_mhz = *std::min_element(_active_freqs_mhz.begin(), _active_freqs_mhz.end());
            _f_high_mhz = *std::max_element(_active_freqs_mhz.begin(), _active_freqs_mhz.end());
        } else {
            _f_low_mhz = _cfg.freq_start_mhz;
            _f_high_mhz = _cfg.freq_start_mhz + 1.0;
        }

        // Precompute dispersion delay factor per active channel:
        // shift_bins(DM, ch) = llround(DM * _dm_to_bins[ch])
        _dm_to_bins.resize(_n_active_ch, 0.0);
        const double inv_fhigh2 = 1.0 / (_f_high_mhz * _f_high_mhz);
        for (std::size_t a = 0; a < _n_active_ch; ++a) {
            const double f = _active_freqs_mhz[a];
            const double delay_per_dm_s =
                charts::constants::k_dm * (1.0 / (f * f) - inv_fhigh2);
            _dm_to_bins[a] = std::max(0.0, delay_per_dm_s / _cfg.dt_bin_s);
        }

        // Size ring capacity for history_s and at least DM=1000 sweep + margin
        const double max_dm_span = 1050.0;
        const double max_sweep_s =
            charts::constants::k_dm * max_dm_span
            * (1.0 / (_f_low_mhz * _f_low_mhz) - inv_fhigh2);
        const double eff_hist_s = std::max(_cfg.history_s, max_sweep_s + 2.0);
        _cap_bins = static_cast<std::size_t>(std::ceil(eff_hist_s / _cfg.dt_bin_s)) + 128U;
        _row_stride = _cap_bins + kRingPad;

        // Allocate wrap-padded int8 ring: [beam][active_ch][cap_bins + kRingPad]
        _ring.assign(_cfg.max_beams * _n_active_ch * _row_stride, 0);
        _ema_mean.assign(_cfg.max_beams * _n_active_ch, 0.0f);
        _ema_var.assign(_cfg.max_beams * _n_active_ch, 1.0f);
        _ema_init.assign(_cfg.max_beams * _n_active_ch, 0U);
        _ema_stale.assign(_cfg.max_beams * _n_active_ch, 0U);

        _dm0_med.assign(_cfg.max_beams, 0.0f);
        _dm0_mad.assign(_cfg.max_beams, 1.0f);
        _dm0_init.assign(_cfg.max_beams, 0U);
        _beam_cooldown_until_bin.assign(_cfg.max_beams, 0U);
        _beam_slew_warmup_until_bin.assign(_cfg.max_beams, 0U);

        _is_veto.assign(_cfg.max_beams, 0U);
        _veto_beams.clear();
        for (uint32_t vb : _cfg.veto_beam_ids) {
            if (vb < _cfg.max_beams && _is_veto[vb] == 0U) {
                _is_veto[vb] = 1U;
                _veto_beams.push_back(vb);
            }
        }

        // Initialize per-beam target specs with default blind DM grid
        _beam_states.clear();
        _beam_states.resize(_cfg.max_beams);
        for (std::size_t b = 0; b < _cfg.max_beams; ++b) {
            FineBeamTargetSpec spec;
            spec.beam_id = static_cast<uint32_t>(b);
            spec.role = (_is_veto[b] != 0U) ? "veto" : "science";
            spec.target_name = (_is_veto[b] != 0U) ? "off_source_veto" : ("beam_" + std::to_string(b));
            spec.enabled = (_is_veto[b] == 0U);
            spec.dm_trials = _cfg.default_dm_trials;
            apply_beam_spec_internal(spec, false);
        }

        _cooldown_bins =
            static_cast<std::size_t>(std::max(0.0, std::round(_cfg.cooldown_s / _cfg.dt_bin_s)));
        _total_bins = 0;
        _stats = FineDispersedStats{};
        _stats.active_channels = _n_active_ch;
        _stats.total_channels = _n_total_ch;
        _stats.ring_capacity_bins = _cap_bins;
        _stats.ring_bytes = _ring.size() * sizeof(int8_t);
        _bin_seq_map.assign(_cap_bins, 0);
        _bin_unix_ns_map.assign(_cap_bins, 0);
    }

    /// Update target metadata and DM window for one beam (resets EMA if target changed / slewed).
    void update_beam_target(const FineBeamTargetSpec& spec, bool reset_ema = true) {
        if (spec.beam_id >= _cfg.max_beams) {
            return;
        }
        apply_beam_spec_internal(spec, reset_ema);
    }

    /// Update thresholds at runtime without reallocating ring memory.
    void update_thresholds(float snr_threshold, float dm0_ratio_min, float max_veto_beam_ratio,
                           float veto_snr_max, double cooldown_s) {
        _cfg.snr_threshold = snr_threshold;
        _cfg.dm0_ratio_min = dm0_ratio_min;
        _cfg.max_veto_beam_ratio = max_veto_beam_ratio;
        _cfg.veto_snr_max = veto_snr_max;
        _cfg.cooldown_s = std::max(0.0, cooldown_s);
        _cooldown_bins =
            static_cast<std::size_t>(std::max(0.0, std::round(_cfg.cooldown_s / _cfg.dt_bin_s)));
    }

    /// Push one synchronized multi-subband float16 fine-filterbank frame.
    /// @param subband_ptrs  Vector of pointers (length == subbands.size()), each pointing to
    ///                      [n_bins_in][n_local_freq * upchan_factor][max_beams] uint16_t (fp16).
    std::vector<FineDispersedEvent> push_frame_fp16(const std::vector<const uint16_t*>& subband_ptrs,
                                                    std::size_t n_bins_in, int64_t frame_start_seq,
                                                    uint64_t frame_start_unix_ns) {
        std::vector<float> tmp_f32;
        if (subband_ptrs.size() != _cfg.subbands.size() || n_bins_in == 0 || _n_active_ch == 0) {
            return {};
        }
        const std::size_t sb_raw_nf = _cfg.n_local_freq * _cfg.upchan_factor;
        const std::size_t col = _cfg.fine_collapse_factor;
        const std::size_t mb = _cfg.max_beams;
        const auto& lut = fp16_to_float_lut();

        // Extract active channels directly into contiguous [beam][active_ch][n_bins_in] float buffer
        // so normalization & dynamic RFI flagging operate on cache-hot contiguous memory!
        _scratch_frame.resize(mb * _n_active_ch * n_bins_in);
        const float inv_col = 1.0f / static_cast<float>(col);
        for (std::size_t a = 0; a < _n_active_ch; ++a) {
            const std::size_t ch_collapsed = _active_ch_indices[a];
            const std::size_t raw_ch0 = ch_collapsed * col;
            const std::size_t sb_idx = raw_ch0 / sb_raw_nf;
            const std::size_t sb_local0 = raw_ch0 % sb_raw_nf;
            const uint16_t* sb_ptr = subband_ptrs[sb_idx];
            if (!sb_ptr) {
                for (std::size_t b = 0; b < mb; ++b) {
                    float* dst = _scratch_frame.data() + (b * _n_active_ch + a) * n_bins_in;
                    std::fill(dst, dst + n_bins_in, 0.0f);
                }
                continue;
            }
            if (col == 1U) {
                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const uint16_t* row = sb_ptr + (t * sb_raw_nf + sb_local0) * mb;
                    for (std::size_t b = 0; b < mb; ++b) {
                        _scratch_frame[(b * _n_active_ch + a) * n_bins_in + t] = lut[row[b]];
                    }
                }
            } else {
                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const uint16_t* base = sb_ptr + (t * sb_raw_nf + sb_local0) * mb;
                    for (std::size_t b = 0; b < mb; ++b) {
                        float acc = 0.0f;
                        for (std::size_t k = 0; k < col; ++k) {
                            acc += lut[base[k * mb + b]];
                        }
                        _scratch_frame[(b * _n_active_ch + a) * n_bins_in + t] = acc * inv_col;
                    }
                }
            }
        }
        return ingest_and_evaluate(n_bins_in, frame_start_seq, frame_start_unix_ns);
    }

    /// Push one synchronized multi-subband float32 fine-filterbank frame (convenience & tests).
    std::vector<FineDispersedEvent> push_frame_f32(const std::vector<const float*>& subband_ptrs,
                                                   std::size_t n_bins_in, int64_t frame_start_seq,
                                                   uint64_t frame_start_unix_ns) {
        if (subband_ptrs.size() != _cfg.subbands.size() || n_bins_in == 0 || _n_active_ch == 0) {
            return {};
        }
        const std::size_t sb_raw_nf = _cfg.n_local_freq * _cfg.upchan_factor;
        const std::size_t col = _cfg.fine_collapse_factor;
        const std::size_t mb = _cfg.max_beams;
        _scratch_frame.resize(mb * _n_active_ch * n_bins_in);
        const float inv_col = 1.0f / static_cast<float>(col);
        for (std::size_t a = 0; a < _n_active_ch; ++a) {
            const std::size_t ch_collapsed = _active_ch_indices[a];
            const std::size_t raw_ch0 = ch_collapsed * col;
            const std::size_t sb_idx = raw_ch0 / sb_raw_nf;
            const std::size_t sb_local0 = raw_ch0 % sb_raw_nf;
            const float* sb_ptr = subband_ptrs[sb_idx];
            if (!sb_ptr) {
                for (std::size_t b = 0; b < mb; ++b) {
                    float* dst = _scratch_frame.data() + (b * _n_active_ch + a) * n_bins_in;
                    std::fill(dst, dst + n_bins_in, 0.0f);
                }
                continue;
            }
            for (std::size_t t = 0; t < n_bins_in; ++t) {
                const float* base = sb_ptr + (t * sb_raw_nf + sb_local0) * mb;
                for (std::size_t b = 0; b < mb; ++b) {
                    float acc = 0.0f;
                    for (std::size_t k = 0; k < col; ++k) {
                        acc += base[k * mb + b];
                    }
                    _scratch_frame[(b * _n_active_ch + a) * n_bins_in + t] = acc * inv_col;
                }
            }
        }
        return ingest_and_evaluate(n_bins_in, frame_start_seq, frame_start_unix_ns);
    }

    const FineDispersedStats& stats() const {
        return _stats;
    }

    const FineDispersedConfig& config() const {
        return _cfg;
    }

    std::vector<FineBeamTargetSpec> beam_targets() const {
        std::vector<FineBeamTargetSpec> out;
        out.reserve(_beam_states.size());
        for (const auto& bs : _beam_states) {
            out.push_back(bs.spec);
        }
        return out;
    }

    double f_low_mhz() const {
        return _f_low_mhz;
    }

    double f_high_mhz() const {
        return _f_high_mhz;
    }

    double sweep_seconds_for_dm(double dm) const {
        if (dm <= 0.0 || _f_low_mhz <= 0.0 || _f_high_mhz <= _f_low_mhz) {
            return 0.0;
        }
        return charts::constants::k_dm * dm
               * (1.0 / (_f_low_mhz * _f_low_mhz) - 1.0 / (_f_high_mhz * _f_high_mhz));
    }

private:
    struct BeamState {
        FineBeamTargetSpec spec;
        std::vector<double> dm_trials;
        std::vector<std::vector<uint32_t>> shifts; // [dm_idx][active_ch]
        std::size_t max_shift = 0;
        std::size_t next_eval_bin = 0;
        std::vector<float> dm_med;
        std::vector<float> dm_mad;
        std::vector<uint8_t> dm_init;
        std::vector<float> dm_w_mad; // [dm_idx * 6 + wi]
        std::vector<uint8_t> dm_w_init;
    };

    static std::pair<float, float> robust_med_mad(std::vector<float>& vals) {
        if (vals.empty()) {
            return {0.0f, 1.0f};
        }
        const std::size_t mid = vals.size() / 2;
        std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
        const float med = vals[mid];
        for (float& v : vals) {
            v = std::abs(v - med);
        }
        std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
        return {med, 1.4826f * vals[mid]};
    }

    void apply_beam_spec_internal(const FineBeamTargetSpec& spec, bool reset_ema) {
        const std::size_t b = spec.beam_id;
        auto& bs = _beam_states[b];
        bs.spec = spec;

        // Build DM trial list
        bs.dm_trials.clear();
        if (!spec.dm_trials.empty()) {
            for (double d : spec.dm_trials) {
                if (std::isfinite(d) && d > 0.0 && d <= 1050.0) {
                    bs.dm_trials.push_back(d);
                }
            }
        } else if (spec.target_dm > 0.0) {
            const double hw = std::max(0.0, spec.dm_half_width);
            const double step = std::max(0.1, spec.dm_step);
            const double lo = std::max(1.0, spec.target_dm - hw);
            const double hi = std::min(1050.0, spec.target_dm + hw);
            const int n_steps = std::max(1, static_cast<int>(std::round((hi - lo) / step)) + 1);
            // Cap per-beam trials to 41 for real-time budget
            const int capped = std::min(n_steps, 41);
            const double eff_step = (capped > 1) ? ((hi - lo) / static_cast<double>(capped - 1)) : 0.0;
            for (int k = 0; k < capped; ++k) {
                bs.dm_trials.push_back(lo + static_cast<double>(k) * eff_step);
            }
        } else {
            bs.dm_trials = _cfg.default_dm_trials;
        }
        if (bs.dm_trials.empty()) {
            bs.dm_trials.push_back(68.0);
        }

        // Compute shift table [dm_idx][active_ch]
        bs.shifts.resize(bs.dm_trials.size());
        bs.max_shift = 0;
        for (std::size_t di = 0; di < bs.dm_trials.size(); ++di) {
            bs.shifts[di].resize(_n_active_ch, 0U);
            const double dm = bs.dm_trials[di];
            for (std::size_t a = 0; a < _n_active_ch; ++a) {
                const std::size_t sh =
                    static_cast<std::size_t>(std::max<int64_t>(0, std::llround(dm * _dm_to_bins[a])));
                const std::size_t clamped = std::min(sh, (_cap_bins > kMaxBoxcarW + 64U)
                                                             ? (_cap_bins - kMaxBoxcarW - 64U)
                                                             : 0U);
                bs.shifts[di][a] = static_cast<uint32_t>(clamped);
                bs.max_shift = std::max(bs.max_shift, clamped);
            }
        }

        const std::size_t ndm = bs.dm_trials.size();
        bs.dm_med.assign(ndm, 0.0f);
        bs.dm_mad.assign(ndm, 1.0f);
        bs.dm_init.assign(ndm, 0U);
        bs.dm_w_mad.assign(ndm * kBoxcarWidths.size(), 1.0f);
        bs.dm_w_init.assign(ndm * kBoxcarWidths.size(), 0U);

        // Update veto flag if role changed
        const bool is_v = (spec.role == "veto");
        _is_veto[b] = is_v ? 1U : 0U;
        _veto_beams.clear();
        for (std::size_t i = 0; i < _cfg.max_beams; ++i) {
            if (_is_veto[i] != 0U) {
                _veto_beams.push_back(static_cast<uint32_t>(i));
            }
        }

        if (reset_ema) {
            for (std::size_t a = 0; a < _n_active_ch; ++a) {
                const std::size_t idx = b * _n_active_ch + a;
                _ema_init[idx] = 0U;
                _ema_stale[idx] = 0U;
            }
            _dm0_init[b] = 0U;
            // Warmup guard of 2 frames (~100 ms) after a slew so step transient cannot false-trigger
            _beam_slew_warmup_until_bin[b] = _total_bins + 2U * std::max<std::size_t>(1, _cfg.bins_per_frame);
            if (_total_bins > bs.max_shift + kMaxBoxcarW) {
                bs.next_eval_bin = _total_bins - bs.max_shift - kMaxBoxcarW;
            } else {
                bs.next_eval_bin = 0;
            }
        }
    }

    std::vector<FineDispersedEvent> ingest_and_evaluate(std::size_t n_bins_in,
                                                        int64_t frame_start_seq,
                                                        uint64_t frame_start_unix_ns) {
        std::vector<FineDispersedEvent> out;
        if (n_bins_in == 0 || _n_active_ch == 0 || _cap_bins == 0) {
            return out;
        }

        // Record exact timestamp / FPGA seq for each incoming bin
        const double samples_per_bin =
            static_cast<double>(_cfg.samples_per_frame) / static_cast<double>(std::max<std::size_t>(1, n_bins_in));
        const double ns_per_bin = _cfg.dt_bin_s * 1.0e9;
        for (std::size_t t = 0; t < n_bins_in; ++t) {
            const std::size_t slot = (_total_bins + t) % _cap_bins;
            _bin_seq_map[slot] = frame_start_seq + static_cast<int64_t>(std::llround(t * samples_per_bin));
            _bin_unix_ns_map[slot] =
                frame_start_unix_ns + static_cast<uint64_t>(std::llround(t * ns_per_bin));
        }

        const auto t_eval0 = std::chrono::steady_clock::now();
        // Step 1: Per-(beam, active_ch) causal EMA normalization + dynamic narrowband RFI flagging
        // Parallelized across beams on dedicated non-DPDK cores (zero cross-beam sharing!)
        constexpr float kEmaAlpha = 0.015f;
        constexpr uint32_t kMaxStaleFrames = 12U;
        uint64_t dyn_flagged_b0 = 0;
        uint64_t reseeds_this_frame = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(4) reduction(+ : reseeds_this_frame)
#endif
        for (std::size_t b = 0; b < _cfg.max_beams; ++b) {
            std::vector<float> tmp_vals;
            tmp_vals.reserve(std::max(n_bins_in, _n_active_ch));
            std::vector<float> ch_log_var(_n_active_ch, 0.0f);
            std::vector<float> ch_hi_frac(_n_active_ch, 0.0f);

            for (std::size_t a = 0; a < _n_active_ch; ++a) {
                const float* src = _scratch_frame.data() + (b * _n_active_ch + a) * n_bins_in;
                const std::size_t ba = b * _n_active_ch + a;
                double f_sum = 0.0;
                double f_sq = 0.0;
                tmp_vals.clear();
                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const float p = src[t];
                    if (std::isfinite(p) && p > 0.0f) {
                        f_sum += static_cast<double>(p);
                        f_sq += static_cast<double>(p) * static_cast<double>(p);
                        tmp_vals.push_back(p);
                    }
                }
                const std::size_t valid_cnt = tmp_vals.size();
                float mu = _ema_mean[ba];
                float sig = std::sqrt(std::max(_ema_var[ba], 1.0e-12f));

                if (_ema_init[ba] == 0U && valid_cnt >= 4U) {
                    auto [med0, mad0] = robust_med_mad(tmp_vals);
                    const double m0 = f_sum / static_cast<double>(valid_cnt);
                    const double v0 = std::max(1.0e-12, f_sq / static_cast<double>(valid_cnt) - m0 * m0);
                    const float s_std = static_cast<float>(std::sqrt(v0));
                    const float s_floor = 0.12f * std::max(med0, 1.0e-6f);
                    mu = med0;
                    sig = std::max({mad0, s_std, s_floor, 1.0e-6f});
                    _ema_mean[ba] = mu;
                    _ema_var[ba] = std::max(1.0e-12f, sig * sig);
                    _ema_init[ba] = 1U;
                    _ema_stale[ba] = 0U;
                }

                int8_t* ring_ba = _ring.data() + ba * _row_stride;
                double clean_sum = 0.0;
                double clean_sq = 0.0;
                std::size_t clean_cnt = 0;
                double z_sum = 0.0;
                double z_sq = 0.0;
                std::size_t hi_cnt = 0;

                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const std::size_t slot = (_total_bins + t) % _cap_bins;
                    const float p = src[t];
                    int8_t qv = 0;
                    if (_ema_init[ba] != 0U && std::isfinite(p) && p > 0.0f && sig > 1.0e-6f) {
                        const float z = (p - mu) / sig;
                        const float zc = std::max(-8.0f, std::min(10.0f, z));
                        qv = static_cast<int8_t>(std::lround(zc * kZQuantScale));
                        z_sum += static_cast<double>(zc);
                        z_sq += static_cast<double>(zc) * static_cast<double>(zc);
                        if (zc > 4.5f) {
                            ++hi_cnt;
                        }
                        if (std::abs(z) < 5.0f) {
                            clean_sum += static_cast<double>(p);
                            clean_sq += static_cast<double>(p) * static_cast<double>(p);
                            ++clean_cnt;
                        }
                    }
                    ring_ba[slot] = qv;
                    if (slot < kRingPad) {
                        ring_ba[_cap_bins + slot] = qv;
                    }
                }

                const double zm = z_sum / static_cast<double>(n_bins_in);
                const double zv = std::max(0.0, z_sq / static_cast<double>(n_bins_in) - zm * zm);
                ch_log_var[a] = static_cast<float>(std::log1p(zv));
                ch_hi_frac[a] = static_cast<float>(static_cast<double>(hi_cnt) / static_cast<double>(n_bins_in));

                if (_ema_init[ba] != 0U) {
                    if (clean_cnt >= std::max<std::size_t>(4U, n_bins_in / 2U)) {
                        const float cm = static_cast<float>(clean_sum / static_cast<double>(clean_cnt));
                        const float cv = std::max(
                            1.0e-12f,
                            static_cast<float>(clean_sq / static_cast<double>(clean_cnt)) - cm * cm);
                        _ema_mean[ba] = (1.0f - kEmaAlpha) * _ema_mean[ba] + kEmaAlpha * cm;
                        _ema_var[ba] = (1.0f - kEmaAlpha) * _ema_var[ba] + kEmaAlpha * cv;
                        _ema_stale[ba] = 0U;
                    } else if (valid_cnt >= 4U) {
                        ++_ema_stale[ba];
                        if (_ema_stale[ba] >= kMaxStaleFrames) {
                            tmp_vals.clear();
                            for (std::size_t t = 0; t < n_bins_in; ++t) {
                                const float p = src[t];
                                if (std::isfinite(p) && p > 0.0f) {
                                    tmp_vals.push_back(p);
                                }
                            }
                            auto [med_r, mad_r] = robust_med_mad(tmp_vals);
                            const double mr = f_sum / static_cast<double>(valid_cnt);
                            const double vr =
                                std::max(1.0e-12, f_sq / static_cast<double>(valid_cnt) - mr * mr);
                            const float sr = std::max({mad_r, static_cast<float>(std::sqrt(vr)),
                                                       0.12f * std::max(med_r, 1.0e-6f), 1.0e-6f});
                            _ema_mean[ba] = med_r;
                            _ema_var[ba] = std::max(1.0e-12f, sr * sr);
                            _ema_stale[ba] = 0U;
                            ++reseeds_this_frame;
                            for (std::size_t t = 0; t < n_bins_in; ++t) {
                                const std::size_t slot = (_total_bins + t) % _cap_bins;
                                const float p = src[t];
                                int8_t qv = 0;
                                if (std::isfinite(p) && p > 0.0f && sr > 1.0e-6f) {
                                    const float zc = std::max(-8.0f, std::min(10.0f, (p - med_r) / sr));
                                    qv = static_cast<int8_t>(std::lround(zc * kZQuantScale));
                                }
                                ring_ba[slot] = qv;
                                if (slot < kRingPad) {
                                    ring_ba[_cap_bins + slot] = qv;
                                }
                            }
                        }
                    }
                }
            }

            if (_cfg.rfi_ch_sigma > 0.0f && _n_active_ch >= 16U) {
                tmp_vals.assign(ch_log_var.begin(), ch_log_var.end());
                auto [v_med, v_mad] = robust_med_mad(tmp_vals);
                const float v_thresh = v_med + _cfg.rfi_ch_sigma * std::max(v_mad, 0.15f);
                uint64_t b_flag = 0;
                for (std::size_t a = 0; a < _n_active_ch; ++a) {
                    if (ch_log_var[a] > v_thresh && ch_hi_frac[a] > 0.15f) {
                        int8_t* ring_ba = _ring.data() + (b * _n_active_ch + a) * _row_stride;
                        for (std::size_t t = 0; t < n_bins_in; ++t) {
                            const std::size_t slot = (_total_bins + t) % _cap_bins;
                            ring_ba[slot] = 0;
                            if (slot < kRingPad) {
                                ring_ba[_cap_bins + slot] = 0;
                            }
                        }
                        ++b_flag;
                    }
                }
                if (b == 0U) {
                    dyn_flagged_b0 = b_flag;
                }
            }
        }

        _total_bins += n_bins_in;
        _stats.frames_processed++;
        _stats.total_bins = _total_bins;
        _stats.ema_reseeds += reseeds_this_frame;
        _stats.dynamic_rfi_channels_last = dyn_flagged_b0;

        const float inv_scale_nf =
            1.0f / (kZQuantScale * std::sqrt(static_cast<float>(_n_active_ch)));

        auto boxcar_peak = [](const std::vector<float>& ts, std::size_t i0, std::size_t w) -> float {
            double s = 0.0;
            for (std::size_t k = 0; k < w && (i0 + k) < ts.size(); ++k) {
                s += static_cast<double>(ts[i0 + k]);
            }
            return static_cast<float>(s / std::sqrt(static_cast<double>(w)));
        };

        // Step 2: Parallelize dedispersion & veto gates across science beams (read-only on _ring!)
        std::vector<std::vector<FineDispersedEvent>> per_beam_events(_cfg.max_beams);
        uint64_t r_dm0 = 0, r_veto = 0, r_sub = 0, r_xbeam = 0, r_cd = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(4) reduction(+ : r_dm0, r_veto, r_sub, r_xbeam, r_cd)
#endif
        for (std::size_t b = 0; b < _cfg.max_beams; ++b) {
            auto& bs = _beam_states[b];
            if (_is_veto[b] != 0U || !bs.spec.enabled || bs.dm_trials.empty()) {
                continue;
            }
            if (_total_bins <= bs.max_shift + kMaxBoxcarW + 4U) {
                continue;
            }
            const std::size_t eval_end = _total_bins - bs.max_shift - kMaxBoxcarW;
            if (eval_end <= bs.next_eval_bin) {
                continue;
            }
            const std::size_t min_valid_bin =
                (_total_bins + kRingPad > _cap_bins)
                    ? (_total_bins - _cap_bins + kRingPad)
                    : 0U;
            if (bs.next_eval_bin < min_valid_bin) {
                bs.next_eval_bin = min_valid_bin;
            }
            if (eval_end <= bs.next_eval_bin) {
                continue;
            }

            std::vector<int32_t> acc_i32;
            std::vector<float> tmp_vals, ts_dm, ts_dm0, ts_peer, ts_peer0, box_vals;

            auto eval_beam_series = [&](std::size_t beam, const std::vector<uint32_t>* shifts_ptr,
                                        std::size_t ev_s, std::size_t n_x,
                                        std::vector<float>& ts_out) {
                acc_i32.assign(n_x, 0);
                int32_t* acc = acc_i32.data();
                const int8_t* beam_base = _ring.data() + beam * _n_active_ch * _row_stride;
                if (shifts_ptr != nullptr) {
                    const uint32_t* sh_ptr = shifts_ptr->data();
                    for (std::size_t a = 0; a < _n_active_ch; ++a) {
                        const std::size_t slot = (ev_s + sh_ptr[a]) % _cap_bins;
                        const int8_t* src = beam_base + a * _row_stride + slot;
                        for (std::size_t i = 0; i < n_x; ++i) {
                            acc[i] += static_cast<int32_t>(src[i]);
                        }
                    }
                } else {
                    const std::size_t slot = ev_s % _cap_bins;
                    for (std::size_t a = 0; a < _n_active_ch; ++a) {
                        const int8_t* src = beam_base + a * _row_stride + slot;
                        for (std::size_t i = 0; i < n_x; ++i) {
                            acc[i] += static_cast<int32_t>(src[i]);
                        }
                    }
                }
                ts_out.resize(n_x);
                for (std::size_t i = 0; i < n_x; ++i) {
                    ts_out[i] = static_cast<float>(acc[i]) * inv_scale_nf;
                }
            };

            auto normalize_ts_running = [&](std::vector<float>& ts, std::size_t n_ev, float& med_state,
                                            float& mad_state, uint8_t& init_state,
                                            const float* cap_mad_ptr) -> std::pair<float, float> {
                constexpr float kTsAlpha = 0.10f;
                float f_med = 0.0f;
                float f_mad = 1.0f;
                if (n_ev >= 8U) {
                    tmp_vals.assign(ts.begin(), ts.begin() + static_cast<std::ptrdiff_t>(n_ev));
                    auto [m, s] = robust_med_mad(tmp_vals);
                    f_med = m;
                    f_mad = std::max(1.0f, s);
                    if (init_state == 0U) {
                        med_state = f_med;
                        mad_state = f_mad;
                        init_state = 1U;
                    } else {
                        med_state = (1.0f - kTsAlpha) * med_state + kTsAlpha * f_med;
                        mad_state = (1.0f - kTsAlpha) * mad_state + kTsAlpha * f_mad;
                    }
                }
                const float center = (n_ev >= 16U) ? f_med : med_state;
                float scale = (n_ev >= 16U) ? std::max(1.0f, std::max(mad_state, f_mad))
                                            : std::max(1.0f, mad_state);
                if (cap_mad_ptr != nullptr) {
                    scale = std::max(1.0f, std::min(scale, std::max(1.0f, *cap_mad_ptr)));
                }
                const float inv_s = 1.0f / scale;
                for (float& v : ts) {
                    v = (v - center) * inv_s;
                }
                return {center, scale};
            };

            const std::size_t half_w_pad = kMaxBoxcarW / 2U;
            const std::size_t max_eval_step = kRingPad - kMaxBoxcarW - half_w_pad;
            const std::size_t center_start = bs.next_eval_bin;
            const std::size_t chunk_end = std::min(eval_end, center_start + max_eval_step);
            const std::size_t eval_start =
                (center_start >= half_w_pad) ? (center_start - half_w_pad) : 0U;
            const std::size_t n_eval = chunk_end - eval_start;
            const std::size_t n_ext = n_eval + kMaxBoxcarW;

            FineDispersedEvent best_ev;
            bool found = false;
            std::size_t best_di = 0;
            float best_ts_med = 0.0f;
            float best_ts_scale = 1.0f;
            float best_w_scale = 1.0f;
            std::vector<float> dm_scales(bs.dm_trials.size(), 1.0f);

            for (std::size_t di = 0; di < bs.dm_trials.size(); ++di) {
                eval_beam_series(b, &bs.shifts[di], eval_start, n_ext, ts_dm);
                auto [ts_med, ts_scale] = normalize_ts_running(
                    ts_dm, n_eval, bs.dm_med[di], bs.dm_mad[di], bs.dm_init[di], nullptr);
                dm_scales[di] = ts_scale;

                box_vals.resize(n_eval);
                for (std::size_t wi = 0; wi < kBoxcarWidths.size(); ++wi) {
                    const std::size_t w = kBoxcarWidths[wi];
                    double run_s = 0.0;
                    for (std::size_t k = 0; k < w; ++k) {
                        run_s += static_cast<double>(ts_dm[k]);
                    }
                    const double inv_rtw = 1.0 / std::sqrt(static_cast<double>(w));
                    for (std::size_t i = 0; i < n_eval; ++i) {
                        if (i > 0) {
                            run_s += static_cast<double>(ts_dm[i + w - 1])
                                     - static_cast<double>(ts_dm[i - 1]);
                        }
                        box_vals[i] = static_cast<float>(run_s * inv_rtw);
                    }
                    float w_scale = 1.0f;
                    if (wi > 0U && n_eval >= 16U) {
                        const std::size_t widx = di * kBoxcarWidths.size() + wi;
                        tmp_vals.assign(box_vals.begin(), box_vals.end());
                        auto [bm, bmad] = robust_med_mad(tmp_vals);
                        (void)bm;
                        const float cur_mad = std::max(1.0f, bmad);
                        if (bs.dm_w_init[widx] == 0U) {
                            bs.dm_w_mad[widx] = cur_mad;
                            bs.dm_w_init[widx] = 1U;
                        } else {
                            constexpr float kWAlpha = 0.05f;
                            bs.dm_w_mad[widx] = (1.0f - kWAlpha) * bs.dm_w_mad[widx] + kWAlpha * cur_mad;
                        }
                        w_scale = std::max(1.0f, std::max(bs.dm_w_mad[widx], cur_mad));
                    }
                    const float inv_ws = 1.0f / w_scale;
                    for (std::size_t i = 0; i < n_eval; ++i) {
                        const std::size_t abs_center = eval_start + i + (w / 2U);
                        if (abs_center < center_start || abs_center >= chunk_end) {
                            continue;
                        }
                        const float snr = box_vals[i] * inv_ws;
                        if (snr >= _cfg.snr_threshold && (!found || snr > best_ev.snr)) {
                            found = true;
                            best_di = di;
                            best_ts_med = ts_med;
                            best_ts_scale = ts_scale;
                            best_w_scale = w_scale;
                            best_ev = FineDispersedEvent{};
                            best_ev.beam_id = static_cast<uint32_t>(b);
                            best_ev.veto_beam_id =
                                _veto_beams.empty() ? static_cast<uint32_t>(b) : _veto_beams.front();
                            best_ev.target_name = bs.spec.target_name;
                            best_ev.ra_deg = bs.spec.ra_deg;
                            best_ev.dec_deg = bs.spec.dec_deg;
                            best_ev.dm = bs.dm_trials[di];
                            best_ev.snr = snr;
                            best_ev.width_bins = static_cast<uint32_t>(w);
                            best_ev.width_ms = static_cast<double>(w) * _cfg.dt_bin_s * 1.0e3;
                            best_ev.bin_index = static_cast<int64_t>(eval_start + i);
                            best_ev.f_low_mhz = _f_low_mhz;
                            best_ev.f_high_mhz = _f_high_mhz;
                            best_ev.sweep_s = sweep_seconds_for_dm(best_ev.dm);

                            const std::size_t peak_bin = eval_start + i;
                            const std::size_t pslot = peak_bin % _cap_bins;
                            const double half_w_ns = 0.5 * static_cast<double>(w) * _cfg.dt_bin_s * 1.0e9;
                            best_ev.toa_unix_ns =
                                _bin_unix_ns_map[pslot] + static_cast<uint64_t>(std::llround(half_w_ns));
                            best_ev.fpga_seq_fhigh =
                                _bin_seq_map[pslot]
                                + static_cast<int64_t>(std::llround(0.5 * static_cast<double>(w) * samples_per_bin));
                            best_ev.fpga_seq_flow =
                                best_ev.fpga_seq_fhigh
                                + static_cast<int64_t>(std::llround(best_ev.sweep_s / _cfg.sample_period_s));
                        }
                    }
                }
            }

            eval_beam_series(b, nullptr, eval_start, n_ext, ts_dm0);
            float dm_med_scale = 1.0f;
            if (!dm_scales.empty()) {
                std::nth_element(dm_scales.begin(), dm_scales.begin() + dm_scales.size() / 2,
                                 dm_scales.end());
                dm_med_scale = dm_scales[dm_scales.size() / 2];
            }
            normalize_ts_running(ts_dm0, n_eval, _dm0_med[b], _dm0_mad[b], _dm0_init[b],
                                 &dm_med_scale);

            bs.next_eval_bin = chunk_end;

            if (!found) {
                continue;
            }
            if (static_cast<std::size_t>(best_ev.bin_index) < _beam_slew_warmup_until_bin[b]) {
                continue;
            }
            if (_cooldown_bins > 0U
                && static_cast<std::size_t>(best_ev.bin_index) < _beam_cooldown_until_bin[b]) {
                r_cd++;
                continue;
            }

            const std::size_t rel_i =
                static_cast<std::size_t>(best_ev.bin_index - static_cast<int64_t>(eval_start));
            const std::size_t w0 = (rel_i > kMaxBoxcarW) ? (rel_i - kMaxBoxcarW) : 0U;
            const std::size_t w1 = std::min(n_eval, rel_i + kMaxBoxcarW + 1U);

            float max_dm0 = 0.0f;
            for (std::size_t w : kBoxcarWidths) {
                for (std::size_t j = w0; j < w1; ++j) {
                    max_dm0 = std::max(max_dm0, boxcar_peak(ts_dm0, j, w));
                }
            }
            best_ev.snr_dm0 = max_dm0;
            best_ev.dm0_ratio = best_ev.snr / std::max(max_dm0, 1.0f);
            if (max_dm0 > 0.0f && best_ev.dm0_ratio < _cfg.dm0_ratio_min) {
                r_dm0++;
                continue;
            }

            float max_veto = 0.0f;
            for (uint32_t vb : _veto_beams) {
                eval_beam_series(vb, &bs.shifts[best_di], eval_start, n_ext, ts_peer);
                eval_beam_series(vb, nullptr, eval_start, n_ext, ts_peer0);
                if (n_eval >= 8U) {
                    tmp_vals.assign(ts_peer.begin(), ts_peer.begin() + static_cast<std::ptrdiff_t>(n_eval));
                    auto [vm, vs] = robust_med_mad(tmp_vals);
                    const float inv_vs = 1.0f / std::max(1.0f, vs);
                    for (float& x : ts_peer) {
                        x = (x - vm) * inv_vs;
                    }
                    tmp_vals.assign(ts_peer0.begin(), ts_peer0.begin() + static_cast<std::ptrdiff_t>(n_eval));
                    auto [vm0, vs0] = robust_med_mad(tmp_vals);
                    const float inv_vs0 = 1.0f / std::max(1.0f, vs0);
                    for (float& x : ts_peer0) {
                        x = (x - vm0) * inv_vs0;
                    }
                }
                for (std::size_t j = w0; j < w1; ++j) {
                    max_veto = std::max(max_veto, boxcar_peak(ts_peer, j, best_ev.width_bins));
                    max_veto = std::max(max_veto, boxcar_peak(ts_peer0, j, best_ev.width_bins));
                }
            }
            best_ev.veto_snr = max_veto;
            best_ev.veto_ratio = (best_ev.snr > 1.0e-6f) ? (max_veto / best_ev.snr) : 1.0f;
            if (!_veto_beams.empty()
                && (max_veto >= _cfg.veto_snr_max || best_ev.veto_ratio > _cfg.max_veto_beam_ratio)) {
                r_veto++;
                continue;
            }

            if (_n_active_ch >= 8U) {
                const double base_tot =
                    static_cast<double>(best_ts_med) * std::sqrt(static_cast<double>(best_ev.width_bins));
                const double tot_cnt = static_cast<double>(_n_active_ch * best_ev.width_bins);
                const double eff_scale =
                    static_cast<double>(best_ts_scale) * static_cast<double>(best_w_scale);
                const double loo_thresh = 0.5 * static_cast<double>(_cfg.snr_threshold);
                const int8_t* beam_base = _ring.data() + b * _n_active_ch * _row_stride;

                auto check_partition = [&](std::size_t shift_off, bool record_metrics) -> bool {
                    std::array<double, 4> q_sum = {0.0, 0.0, 0.0, 0.0};
                    std::array<double, 4> q_cnt = {0.0, 0.0, 0.0, 0.0};
                    double tot_sum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const std::size_t a0 = (static_cast<std::size_t>(q) * _n_active_ch) / 4U;
                        const std::size_t a1 = (static_cast<std::size_t>(q + 1) * _n_active_ch) / 4U;
                        int64_t qs_i = 0;
                        for (std::size_t ai = a0; ai < a1; ++ai) {
                            const std::size_t a = (ai + shift_off) % _n_active_ch;
                            const std::size_t slot =
                                (static_cast<std::size_t>(best_ev.bin_index) + bs.shifts[best_di][a])
                                % _cap_bins;
                            const int8_t* src = beam_base + a * _row_stride + slot;
                            for (std::size_t k = 0; k < best_ev.width_bins; ++k) {
                                qs_i += static_cast<int64_t>(src[k]);
                            }
                        }
                        const double qs = static_cast<double>(qs_i) / static_cast<double>(kZQuantScale);
                        q_sum[q] = qs;
                        q_cnt[q] = static_cast<double>((a1 - a0) * best_ev.width_bins);
                        tot_sum += qs;
                    }
                    double pos_tot = 0.0;
                    double max_q = 0.0;
                    int n_pos = 0;
                    int n_active_q = 0;
                    double min_loo = 1.0e9;
                    for (int q = 0; q < 4; ++q) {
                        if (q_cnt[q] <= 0.0 || tot_cnt <= 0.0) {
                            continue;
                        }
                        ++n_active_q;
                        const double q_raw = q_sum[q] / std::sqrt(q_cnt[q]);
                        const double q_adj =
                            (q_raw - base_tot * std::sqrt(q_cnt[q] / tot_cnt)) / eff_scale;
                        if (record_metrics) {
                            best_ev.subband_snrs[q] = static_cast<float>(q_adj);
                        }
                        if (q_adj > 0.0) {
                            pos_tot += q_adj;
                            max_q = std::max(max_q, q_adj);
                            ++n_pos;
                        }
                        const double rem_cnt = tot_cnt - q_cnt[q];
                        if (rem_cnt > 0.0) {
                            const double rem_snr =
                                ((tot_sum - q_sum[q]) / std::sqrt(rem_cnt)
                                 - base_tot * std::sqrt(rem_cnt / tot_cnt))
                                / eff_scale;
                            min_loo = std::min(min_loo, rem_snr);
                        }
                    }
                    const double max_frac = (pos_tot > 0.0) ? (max_q / pos_tot) : 1.0;
                    if (record_metrics) {
                        best_ev.min_loo_snr = static_cast<float>(min_loo);
                        best_ev.max_subband_frac = static_cast<float>(max_frac);
                    }
                    const int req_pos = std::min(3, std::max(1, n_active_q));
                    return (n_pos >= req_pos) && (max_frac <= 0.55)
                           && (min_loo >= loo_thresh || n_active_q < 2);
                };

                const std::size_t half_sh = _n_active_ch / 8U;
                if (!check_partition(0U, true) || (half_sh > 0U && !check_partition(half_sh, false))) {
                    r_sub++;
                    continue;
                }
            }

            std::size_t n_sci = 0;
            for (std::size_t ob = 0; ob < _cfg.max_beams; ++ob) {
                if (_is_veto[ob] == 0U && _beam_states[ob].spec.enabled) {
                    ++n_sci;
                }
            }
            if (n_sci >= 4U) {
                std::size_t other_hits = 0;
                const float peer_thresh =
                    std::min(_cfg.veto_snr_max, std::max(4.0f, _cfg.max_veto_beam_ratio * best_ev.snr));
                for (std::size_t ob = 0; ob < _cfg.max_beams; ++ob) {
                    if (ob == b || _is_veto[ob] != 0U || !_beam_states[ob].spec.enabled) {
                        continue;
                    }
                    eval_beam_series(ob, &bs.shifts[best_di], eval_start, n_ext, ts_peer);
                    if (n_eval >= 8U) {
                        tmp_vals.assign(ts_peer.begin(),
                                        ts_peer.begin() + static_cast<std::ptrdiff_t>(n_eval));
                        auto [om, os] = robust_med_mad(tmp_vals);
                        const float inv_os = 1.0f / std::max(1.0f, os);
                        for (float& x : ts_peer) {
                            x = (x - om) * inv_os;
                        }
                    }
                    float max_ob = 0.0f;
                    for (std::size_t j = w0; j < w1; ++j) {
                        max_ob = std::max(max_ob, boxcar_peak(ts_peer, j, best_ev.width_bins));
                    }
                    if (max_ob >= peer_thresh) {
                        ++other_hits;
                        if (other_hits >= 2U) {
                            break;
                        }
                    }
                }
                if (other_hits >= 2U) {
                    r_xbeam++;
                    continue;
                }
            }

            if (_cooldown_bins > 0U) {
                _beam_cooldown_until_bin[b] =
                    static_cast<std::size_t>(best_ev.bin_index) + _cooldown_bins;
            }
            per_beam_events[b].push_back(best_ev);
        }

        _stats.rejected_dm0 += r_dm0;
        _stats.rejected_veto += r_veto;
        _stats.rejected_subband += r_sub;
        _stats.rejected_cross_beam += r_xbeam;
        _stats.rejected_cooldown += r_cd;
        for (auto& bev : per_beam_events) {
            for (auto& e : bev) {
                _stats.alerts_emitted++;
                out.push_back(std::move(e));
            }
        }
        const double eval_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eval0)
                .count();
        _stats.last_frame_ms = eval_ms;
        _stats.ema_frame_ms = (_stats.frames_processed <= 1ULL)
                                  ? eval_ms
                                  : (0.95 * _stats.ema_frame_ms + 0.05 * eval_ms);

        return out;
    }

    FineDispersedConfig _cfg;
    std::size_t _n_total_ch = 0;
    std::size_t _n_active_ch = 0;
    std::vector<std::size_t> _active_ch_indices;
    std::vector<double> _active_freqs_mhz;
    std::vector<double> _dm_to_bins;
    double _f_low_mhz = 300.0;
    double _f_high_mhz = 489.15;

    std::size_t _cap_bins = 0;
    std::size_t _row_stride = 0;
    std::vector<int8_t> _ring;
    std::vector<float> _ema_mean;
    std::vector<float> _ema_var;
    std::vector<uint8_t> _ema_init;
    std::vector<uint32_t> _ema_stale;
    std::vector<float> _dm0_med;
    std::vector<float> _dm0_mad;
    std::vector<uint8_t> _dm0_init;
    std::vector<std::size_t> _beam_cooldown_until_bin;
    std::vector<std::size_t> _beam_slew_warmup_until_bin;
    std::vector<uint8_t> _is_veto;
    std::vector<uint32_t> _veto_beams;
    std::vector<BeamState> _beam_states;

    std::size_t _cooldown_bins = 0;
    std::size_t _total_bins = 0;
    std::vector<int64_t> _bin_seq_map;
    std::vector<uint64_t> _bin_unix_ns_map;
    FineDispersedStats _stats;

    // Reusable scratch buffers (zero hot-path heap allocations!)
    std::vector<float> _scratch_frame;
    std::vector<float> _tmp_vals;
    std::vector<float> _ch_log_var;
    std::vector<float> _ch_hi_frac;
    std::vector<int32_t> _acc_i32;
};

} // namespace kotekan

#endif // CHARTS_FINE_DISPERSED_TRIGGER_HPP
