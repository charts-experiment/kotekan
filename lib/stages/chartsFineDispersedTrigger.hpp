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
    double ref_freq_mhz = charts::constants::charts_frequency_end_hz * 1.0e-6; // 501.3 MHz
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
    uint64_t toa_unix_ns = 0;      ///< Arrival UTC ns referenced to ref_freq_mhz
    int64_t fpga_seq_fhigh = 0;    ///< FPGA sample seq at peak arrival at local f_high
    int64_t fpga_seq_flow = 0;     ///< FPGA sample seq at peak arrival at local f_low
    double sweep_s = 0.0;          ///< In-band dispersion sweep duration f_high -> f_low
    double f_low_mhz = 300.0;
    double f_high_mhz = 489.15;
    double ref_freq_mhz = charts::constants::charts_frequency_end_hz * 1.0e-6;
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
    uint64_t dropped_bins = 0;
    uint64_t seq_gaps = 0;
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

    /// Compute active [f_low_mhz, f_high_mhz] band edges for a config without allocating ring memory.
    static std::pair<double, double> active_band_edges_mhz(const FineDispersedConfig& cfg) {
        const auto full_freqs = compute_fine_channel_freqs_mhz(
            cfg.subbands, cfg.n_local_freq, cfg.upchan_factor, cfg.freq_start_mhz,
            cfg.coarse_step_mhz, cfg.invert_fine_freq_order);
        const std::size_t col = std::max<std::size_t>(1, cfg.fine_collapse_factor);
        const std::size_t n_total = full_freqs.size() / col;
        const auto notches = parse_fine_notch_ranges_mhz(cfg.rfi_notch_ranges_mhz);
        double f_lo = std::numeric_limits<double>::infinity();
        double f_hi = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < n_total; ++c) {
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
                const double fc = f_sum / static_cast<double>(col);
                f_lo = std::min(f_lo, fc);
                f_hi = std::max(f_hi, fc);
            }
        }
        if (!std::isfinite(f_lo) || !std::isfinite(f_hi) || f_hi <= f_lo) {
            return {cfg.freq_start_mhz, cfg.freq_start_mhz + 1.0};
        }
        return {f_lo, f_hi};
    }

    static double sweep_seconds_for_config(const FineDispersedConfig& cfg, double dm) {
        if (dm <= 0.0) {
            return 0.0;
        }
        const auto [f_lo, f_hi] = active_band_edges_mhz(cfg);
        if (f_lo <= 0.0 || f_hi <= f_lo) {
            return 0.0;
        }
        return charts::constants::k_dm * dm * (1.0 / (f_lo * f_lo) - 1.0 / (f_hi * f_hi));
    }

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
        _dm0_stale.assign(_cfg.max_beams, 0U);
        _dm0_w_mad.assign(_cfg.max_beams * kBoxcarWidths.size(), 1.0f);
        _dm0_w_init.assign(_cfg.max_beams * kBoxcarWidths.size(), 0U);

        _veto_med.assign(_cfg.max_beams, 0.0f);
        _veto_mad.assign(_cfg.max_beams, 1.0f);
        _veto_init.assign(_cfg.max_beams, 0U);
        _veto_stale.assign(_cfg.max_beams, 0U);
        _veto_w_mad.assign(_cfg.max_beams * kBoxcarWidths.size(), 1.0f);
        _veto_w_init.assign(_cfg.max_beams * kBoxcarWidths.size(), 0U);
        _veto_next_eval_bin.assign(_cfg.max_beams, 0U);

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
        _has_expected_seq = false;
        _expected_next_seq = 0;
        _last_frame_end_unix_ns = 0;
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
        std::vector<uint32_t> dm_stale;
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

        // Build DM trial list (cap explicit REST list to 64 trials to bound memory & RT latency)
        static constexpr std::size_t kMaxDmTrialsPerBeam = 64U;
        bs.dm_trials.clear();
        if (!spec.dm_trials.empty()) {
            for (double d : spec.dm_trials) {
                if (bs.dm_trials.size() >= kMaxDmTrialsPerBeam) {
                    break;
                }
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
        bs.dm_stale.assign(ndm, 0U);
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
            _dm0_stale[b] = 0U;
            _veto_init[b] = 0U;
            _veto_stale[b] = 0U;
            for (std::size_t wi = 0; wi < kBoxcarWidths.size(); ++wi) {
                _dm0_w_mad[b * kBoxcarWidths.size() + wi] = 1.0f;
                _dm0_w_init[b * kBoxcarWidths.size() + wi] = 0U;
                _veto_w_mad[b * kBoxcarWidths.size() + wi] = 1.0f;
                _veto_w_init[b * kBoxcarWidths.size() + wi] = 0U;
            }
            _veto_next_eval_bin[b] = _total_bins;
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

        // Record exact timestamp / FPGA seq for each incoming bin, zero-filling any dropped-frame
        // sequence gap so dispersed tracks remain phase-aligned across dropped frames.
        const double samples_per_bin =
            static_cast<double>(_cfg.samples_per_frame) / static_cast<double>(std::max<std::size_t>(1, n_bins_in));
        const double ns_per_bin = _cfg.dt_bin_s * 1.0e9;

        if (_has_expected_seq && frame_start_seq > _expected_next_seq && samples_per_bin > 0.0) {
            const int64_t seq_gap = frame_start_seq - _expected_next_seq;
            const std::size_t gap_bins =
                static_cast<std::size_t>(std::max<int64_t>(0, std::llround(static_cast<double>(seq_gap) / samples_per_bin)));
            if (gap_bins > 0U) {
                _stats.seq_gaps++;
                _stats.dropped_bins += gap_bins;
                if (gap_bins >= _cap_bins) {
                    std::fill(_ring.begin(), _ring.end(), int8_t{0});
                    std::fill(_bin_seq_map.begin(), _bin_seq_map.end(), int64_t{0});
                    std::fill(_bin_unix_ns_map.begin(), _bin_unix_ns_map.end(), uint64_t{0});
                    _total_bins += gap_bins;
                } else {
                    for (std::size_t g = 0; g < gap_bins; ++g) {
                        const std::size_t slot = (_total_bins + g) % _cap_bins;
                        _bin_seq_map[slot] =
                            _expected_next_seq + static_cast<int64_t>(std::llround(g * samples_per_bin));
                        _bin_unix_ns_map[slot] =
                            _last_frame_end_unix_ns + static_cast<uint64_t>(std::llround(g * ns_per_bin));
                    }
                    for (std::size_t b = 0; b < _cfg.max_beams; ++b) {
                        for (std::size_t a = 0; a < _n_active_ch; ++a) {
                            int8_t* ring_ba = _ring.data() + (b * _n_active_ch + a) * _row_stride;
                            for (std::size_t g = 0; g < gap_bins; ++g) {
                                const std::size_t slot = (_total_bins + g) % _cap_bins;
                                ring_ba[slot] = 0;
                                if (slot < kRingPad) {
                                    ring_ba[_cap_bins + slot] = 0;
                                }
                            }
                        }
                    }
                    _total_bins += gap_bins;
                }
            }
        }
        _has_expected_seq = true;
        _expected_next_seq =
            frame_start_seq + static_cast<int64_t>(std::llround(static_cast<double>(n_bins_in) * samples_per_bin));
        _last_frame_end_unix_ns =
            frame_start_unix_ns + static_cast<uint64_t>(std::llround(static_cast<double>(n_bins_in) * ns_per_bin));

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
        constexpr float kTsAlpha = 0.05f;
        constexpr float kWAlpha = 0.05f;
        constexpr float kExcursionSigma = 4.5f;
        constexpr uint32_t kMaxTsStaleChunks = 32U;

        auto boxcar_peak = [](const std::vector<float>& ts, std::size_t i0, std::size_t w) -> float {
            double s = 0.0;
            for (std::size_t k = 0; k < w && (i0 + k) < ts.size(); ++k) {
                s += static_cast<double>(ts[i0 + k]);
            }
            return static_cast<float>(s / std::sqrt(static_cast<double>(w)));
        };

        auto eval_beam_series_into = [&](std::size_t beam, const std::vector<uint32_t>* shifts_ptr,
                                         std::size_t ev_s, std::size_t n_x,
                                         std::vector<int32_t>& acc_buf,
                                         std::vector<float>& ts_out) {
            acc_buf.assign(n_x, 0);
            int32_t* acc = acc_buf.data();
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

        // Causal running baseline normalization + excursion-gated update (NEVER divides by
        // max(running_mad, single_frame_mad) so bright/wide pulses cannot self-suppress!).
        auto normalize_causal_ts = [&](std::vector<float>& ts, std::size_t n_ev, float& med_state,
                                       float& mad_state, uint8_t& init_state,
                                       const float* cap_mad_ptr,
                                       std::vector<float>& tmp_buf) -> std::pair<float, float> {
            if (init_state == 0U && n_ev >= 8U) {
                tmp_buf.assign(ts.begin(), ts.begin() + static_cast<std::ptrdiff_t>(n_ev));
                auto [m, s] = robust_med_mad(tmp_buf);
                med_state = m;
                mad_state = std::max(1.0f, s);
                init_state = 1U;
            }
            const float center = med_state;
            float scale = std::max(1.0f, mad_state);
            if (cap_mad_ptr != nullptr) {
                scale = std::max(1.0f, std::min(scale, std::max(1.0f, *cap_mad_ptr)));
            }
            const float inv_s = 1.0f / scale;
            for (float& v : ts) {
                v = (v - center) * inv_s;
            }
            return {center, scale};
        };

        auto update_causal_ts_and_widths =
            [&](const std::vector<float>& norm_ts, std::size_t n_ev, float applied_center,
                float applied_scale, float& med_state, float& mad_state, uint32_t& stale_state,
                float* w_mad_base, uint8_t* w_init_base,
                const std::array<std::vector<float>, 6>& width_boxes, bool has_excursion,
                std::vector<float>& tmp_buf) {
                if (n_ev < 8U) {
                    return;
                }
                if (!has_excursion) {
                    stale_state = 0U;
                    tmp_buf.assign(norm_ts.begin(),
                                   norm_ts.begin() + static_cast<std::ptrdiff_t>(n_ev));
                    auto [zm, zs] = robust_med_mad(tmp_buf);
                    const float raw_med = applied_center + applied_scale * zm;
                    const float raw_mad = std::max(1.0f, applied_scale * zs);
                    med_state = (1.0f - kTsAlpha) * med_state + kTsAlpha * raw_med;
                    mad_state = (1.0f - kTsAlpha) * mad_state + kTsAlpha * raw_mad;

                    if (n_ev >= 16U) {
                        for (std::size_t wi = 1; wi < kBoxcarWidths.size(); ++wi) {
                            tmp_buf.assign(width_boxes[wi].begin(), width_boxes[wi].end());
                            auto [bm, bmad] = robust_med_mad(tmp_buf);
                            (void)bm;
                            const float cur_mad = std::max(1.0f, bmad);
                            if (w_init_base[wi] == 0U) {
                                w_mad_base[wi] = cur_mad;
                                w_init_base[wi] = 1U;
                            } else {
                                w_mad_base[wi] =
                                    (1.0f - kWAlpha) * w_mad_base[wi] + kWAlpha * cur_mad;
                            }
                        }
                    }
                } else {
                    stale_state++;
                    if (stale_state >= kMaxTsStaleChunks) {
                        tmp_buf.assign(norm_ts.begin(),
                                       norm_ts.begin() + static_cast<std::ptrdiff_t>(n_ev));
                        auto [zm, zs] = robust_med_mad(tmp_buf);
                        med_state = applied_center + applied_scale * zm;
                        mad_state = std::max(1.0f, applied_scale * zs);
                        stale_state = 0U;
                    }
                }
            };

        auto compute_boxcars = [&](const std::vector<float>& norm_ts, std::size_t n_ev,
                                   const float* w_mad_base, const uint8_t* w_init_base,
                                   std::array<std::vector<float>, 6>& width_boxes,
                                   std::array<float, 6>& w_scales_out, bool& has_excursion_out) {
            float max_abs_z = 0.0f;
            for (std::size_t i = 0; i < n_ev; ++i) {
                max_abs_z = std::max(max_abs_z, std::abs(norm_ts[i]));
            }
            for (std::size_t wi = 0; wi < kBoxcarWidths.size(); ++wi) {
                const std::size_t w = kBoxcarWidths[wi];
                auto& bvals = width_boxes[wi];
                bvals.resize(n_ev);
                double run_s = 0.0;
                for (std::size_t k = 0; k < w; ++k) {
                    run_s += static_cast<double>(norm_ts[k]);
                }
                const double inv_rtw = 1.0 / std::sqrt(static_cast<double>(w));
                const float ws =
                    (wi > 0U && w_init_base[wi] != 0U) ? std::max(1.0f, w_mad_base[wi]) : 1.0f;
                w_scales_out[wi] = ws;
                const float inv_ws = 1.0f / ws;
                for (std::size_t i = 0; i < n_ev; ++i) {
                    if (i > 0U) {
                        run_s += static_cast<double>(norm_ts[i + w - 1])
                                 - static_cast<double>(norm_ts[i - 1]);
                    }
                    const float bv = static_cast<float>(run_s * inv_rtw);
                    bvals[i] = bv;
                    max_abs_z = std::max(max_abs_z, std::abs(bv * inv_ws));
                }
            }
            has_excursion_out = (max_abs_z > kExcursionSigma);
        };

        const std::size_t half_w_pad = kMaxBoxcarW / 2U;
        const std::size_t max_eval_step = kRingPad - kMaxBoxcarW - half_w_pad;
        const std::size_t min_valid_bin =
            (_total_bins + kRingPad > _cap_bins) ? (_total_bins - _cap_bins + kRingPad) : 0U;

        // Step 1b: Update causal running stats for veto beams BEFORE parallel science-beam loop
        // so all science beams read _veto_med/_veto_mad/_veto_w_mad race-free!
        if (!_veto_beams.empty() && _total_bins > kMaxBoxcarW + 4U) {
            const std::size_t v_eval_end = _total_bins - kMaxBoxcarW;
            std::vector<int32_t> v_acc;
            std::vector<float> v_ts, v_tmp;
            std::array<std::vector<float>, 6> v_boxes;
            std::array<float, 6> v_wscales{};
            for (uint32_t vb : _veto_beams) {
                if (_veto_next_eval_bin[vb] < min_valid_bin) {
                    _veto_next_eval_bin[vb] = min_valid_bin;
                }
                while (_veto_next_eval_bin[vb] < v_eval_end) {
                    const std::size_t c_start = _veto_next_eval_bin[vb];
                    const std::size_t c_end = std::min(v_eval_end, c_start + max_eval_step);
                    const std::size_t ev_s = (c_start >= half_w_pad) ? (c_start - half_w_pad) : 0U;
                    const std::size_t n_ev = c_end - ev_s;
                    const std::size_t n_ext = n_ev + kMaxBoxcarW;
                    eval_beam_series_into(vb, nullptr, ev_s, n_ext, v_acc, v_ts);
                    auto [vc, vs] = normalize_causal_ts(v_ts, n_ev, _veto_med[vb], _veto_mad[vb],
                                                        _veto_init[vb], nullptr, v_tmp);
                    bool v_exc = false;
                    float* vw_mad = &_veto_w_mad[vb * kBoxcarWidths.size()];
                    uint8_t* vw_init = &_veto_w_init[vb * kBoxcarWidths.size()];
                    compute_boxcars(v_ts, n_ev, vw_mad, vw_init, v_boxes, v_wscales, v_exc);
                    update_causal_ts_and_widths(v_ts, n_ev, vc, vs, _veto_med[vb], _veto_mad[vb],
                                                _veto_stale[vb], vw_mad, vw_init, v_boxes, v_exc,
                                                v_tmp);
                    _veto_next_eval_bin[vb] = c_end;
                }
            }
        }

        // Step 2: Parallelize dedispersion & veto gates across science beams (read-only on _ring
        // and veto stats!)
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
            if (bs.next_eval_bin < min_valid_bin) {
                bs.next_eval_bin = min_valid_bin;
            }
            if (eval_end <= bs.next_eval_bin) {
                continue;
            }

            std::vector<int32_t> acc_i32;
            std::vector<float> tmp_vals, ts_dm, ts_dm0, ts_peer, ts_peer0;
            std::array<std::vector<float>, 6> dm_boxes, dm0_boxes;
            std::array<float, 6> dm_wscales{}, dm0_wscales{};
            std::vector<float> dm_scales(bs.dm_trials.size(), 1.0f);
            std::vector<float> ch_z(_n_active_ch, 0.0f);
            std::vector<float> ch_z_copy;

            while (bs.next_eval_bin < eval_end) {
                const std::size_t center_start = bs.next_eval_bin;
                const std::size_t chunk_end = std::min(eval_end, center_start + max_eval_step);
                const std::size_t eval_start =
                    (center_start >= half_w_pad) ? (center_start - half_w_pad) : 0U;
                const std::size_t n_eval = chunk_end - eval_start;
                const std::size_t n_ext = n_eval + kMaxBoxcarW;

                FineDispersedEvent best_ev;
                bool found = false;
                std::size_t best_di = 0;
                std::size_t best_wi = 0;
                float best_ts_med = 0.0f;
                float best_ts_scale = 1.0f;
                float best_w_scale = 1.0f;

                for (std::size_t di = 0; di < bs.dm_trials.size(); ++di) {
                    eval_beam_series_into(b, &bs.shifts[di], eval_start, n_ext, acc_i32, ts_dm);
                    auto [ts_med, ts_scale] =
                        normalize_causal_ts(ts_dm, n_eval, bs.dm_med[di], bs.dm_mad[di],
                                            bs.dm_init[di], nullptr, tmp_vals);
                    dm_scales[di] = ts_scale;

                    bool dm_exc = false;
                    float* w_mad_ptr = &bs.dm_w_mad[di * kBoxcarWidths.size()];
                    uint8_t* w_init_ptr = &bs.dm_w_init[di * kBoxcarWidths.size()];
                    compute_boxcars(ts_dm, n_eval, w_mad_ptr, w_init_ptr, dm_boxes, dm_wscales,
                                    dm_exc);

                    for (std::size_t wi = 0; wi < kBoxcarWidths.size(); ++wi) {
                        const std::size_t w = kBoxcarWidths[wi];
                        const float w_scale = dm_wscales[wi];
                        const float inv_ws = 1.0f / w_scale;
                        const auto& box_vals = dm_boxes[wi];
                        for (std::size_t i = 0; i < n_eval; ++i) {
                            const std::size_t abs_center = eval_start + i + (w / 2U);
                            if (abs_center < center_start || abs_center >= chunk_end) {
                                continue;
                            }
                            const float snr = box_vals[i] * inv_ws;
                            if (snr >= _cfg.snr_threshold && (!found || snr > best_ev.snr)) {
                                found = true;
                                best_di = di;
                                best_wi = wi;
                                best_ts_med = ts_med;
                                best_ts_scale = ts_scale;
                                best_w_scale = w_scale;
                                best_ev = FineDispersedEvent{};
                                best_ev.beam_id = static_cast<uint32_t>(b);
                                best_ev.veto_beam_id =
                                    _veto_beams.empty() ? static_cast<uint32_t>(b)
                                                        : _veto_beams.front();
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
                                const double half_w_ns =
                                    0.5 * static_cast<double>(w) * _cfg.dt_bin_s * 1.0e9;
                                const uint64_t raw_toa_ns =
                                    _bin_unix_ns_map[pslot]
                                    + static_cast<uint64_t>(std::llround(half_w_ns));
                                const double ref_f =
                                    (_cfg.ref_freq_mhz > 0.0) ? _cfg.ref_freq_mhz : _f_high_mhz;
                                const double ref_shift_s =
                                    charts::constants::k_dm * best_ev.dm
                                    * (1.0 / (_f_high_mhz * _f_high_mhz) - 1.0 / (ref_f * ref_f));
                                const int64_t ref_shift_ns =
                                    static_cast<int64_t>(std::llround(ref_shift_s * 1.0e9));
                                best_ev.toa_unix_ns =
                                    (ref_shift_ns >= 0
                                     && static_cast<uint64_t>(ref_shift_ns) > raw_toa_ns)
                                        ? 0ULL
                                        : static_cast<uint64_t>(static_cast<int64_t>(raw_toa_ns)
                                                                - ref_shift_ns);
                                best_ev.ref_freq_mhz = ref_f;
                                best_ev.fpga_seq_fhigh =
                                    _bin_seq_map[pslot]
                                    + static_cast<int64_t>(
                                        std::llround(0.5 * static_cast<double>(w) * samples_per_bin));
                                best_ev.fpga_seq_flow =
                                    best_ev.fpga_seq_fhigh
                                    + static_cast<int64_t>(
                                        std::llround(best_ev.sweep_s / _cfg.sample_period_s));
                            }
                        }
                    }

                    // Causal update ONLY if no > 4.5 sigma excursion occurred in this chunk
                    update_causal_ts_and_widths(ts_dm, n_eval, ts_med, ts_scale, bs.dm_med[di],
                                                bs.dm_mad[di], bs.dm_stale[di], w_mad_ptr,
                                                w_init_ptr, dm_boxes, dm_exc, tmp_vals);
                }

                // Evaluate & causally update DM=0 baseline + per-width dm0_w_mad[b][w]
                eval_beam_series_into(b, nullptr, eval_start, n_ext, acc_i32, ts_dm0);
                float dm_med_scale = 1.0f;
                if (!dm_scales.empty()) {
                    tmp_vals.assign(dm_scales.begin(), dm_scales.end());
                    std::nth_element(tmp_vals.begin(), tmp_vals.begin() + tmp_vals.size() / 2,
                                     tmp_vals.end());
                    dm_med_scale = tmp_vals[tmp_vals.size() / 2];
                }
                auto [dm0_c, dm0_s] =
                    normalize_causal_ts(ts_dm0, n_eval, _dm0_med[b], _dm0_mad[b], _dm0_init[b],
                                        &dm_med_scale, tmp_vals);
                bool dm0_exc = false;
                float* dm0_w_mad_ptr = &_dm0_w_mad[b * kBoxcarWidths.size()];
                uint8_t* dm0_w_init_ptr = &_dm0_w_init[b * kBoxcarWidths.size()];
                compute_boxcars(ts_dm0, n_eval, dm0_w_mad_ptr, dm0_w_init_ptr, dm0_boxes,
                                dm0_wscales, dm0_exc);
                update_causal_ts_and_widths(ts_dm0, n_eval, dm0_c, dm0_s, _dm0_med[b], _dm0_mad[b],
                                            _dm0_stale[b], dm0_w_mad_ptr, dm0_w_init_ptr, dm0_boxes,
                                            dm0_exc, tmp_vals);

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

                // Gate 1: Calibrated equal-width DM=0 anti-coincidence (relaxed for broad low-DM pulses)
                float max_dm0 = 0.0f;
                for (std::size_t wi = 0; wi < kBoxcarWidths.size(); ++wi) {
                    const std::size_t w = kBoxcarWidths[wi];
                    const float inv_dm0_ws = 1.0f / std::max(1.0f, dm0_wscales[wi]);
                    for (std::size_t j = w0; j < w1; ++j) {
                        max_dm0 = std::max(max_dm0, boxcar_peak(ts_dm0, j, w) * inv_dm0_ws);
                    }
                }
                best_ev.snr_dm0 = max_dm0;
                best_ev.dm0_ratio = best_ev.snr / std::max(max_dm0, 1.0f);
                const bool low_dm_wide_pulse =
                    (best_ev.dm < 15.0) && (best_ev.sweep_s > 0.0)
                    && (best_ev.width_ms >= 0.35 * (best_ev.sweep_s * 1.0e3));
                if (!low_dm_wide_pulse && max_dm0 > 0.0f
                    && best_ev.dm0_ratio < _cfg.dm0_ratio_min) {
                    r_dm0++;
                    continue;
                }

                // Gate 2: Calibrated equal-width off-source veto beam check (causal, zero self-suppression)
                float max_veto = 0.0f;
                for (uint32_t vb : _veto_beams) {
                    eval_beam_series_into(vb, &bs.shifts[best_di], eval_start, n_ext, acc_i32,
                                          ts_peer);
                    eval_beam_series_into(vb, nullptr, eval_start, n_ext, acc_i32, ts_peer0);
                    float v_med = 0.0f;
                    float v_scale_disp = 1.0f;
                    float v_scale_dm0 = 1.0f;
                    if (_veto_init[vb] != 0U) {
                        v_med = _veto_med[vb];
                        v_scale_dm0 = std::max(1.0f, _veto_mad[vb]);
                        v_scale_disp =
                            std::max(1.0f, std::min(_veto_mad[vb], std::max(1.0f, best_ts_scale)));
                    } else if (n_eval >= 8U) {
                        tmp_vals.assign(ts_peer.begin(),
                                        ts_peer.begin() + static_cast<std::ptrdiff_t>(n_eval));
                        auto [vm, vs] = robust_med_mad(tmp_vals);
                        v_med = vm;
                        v_scale_disp = std::max(1.0f, vs);
                        v_scale_dm0 = v_scale_disp;
                    }
                    const float inv_v_disp = 1.0f / v_scale_disp;
                    const float inv_v_dm0 = 1.0f / v_scale_dm0;
                    for (float& x : ts_peer) {
                        x = (x - v_med) * inv_v_disp;
                    }
                    for (float& x : ts_peer0) {
                        x = (x - v_med) * inv_v_dm0;
                    }
                    const std::size_t vw_idx = vb * kBoxcarWidths.size() + best_wi;
                    const float veto_w_scale =
                        (best_wi > 0U && _veto_w_init[vw_idx] != 0U)
                            ? std::max(1.0f, _veto_w_mad[vw_idx])
                            : 1.0f;
                    const float inv_vws = 1.0f / veto_w_scale;
                    for (std::size_t j = w0; j < w1; ++j) {
                        max_veto = std::max(
                            max_veto, boxcar_peak(ts_peer, j, best_ev.width_bins) * inv_vws);
                        max_veto = std::max(
                            max_veto, boxcar_peak(ts_peer0, j, best_ev.width_bins) * inv_vws);
                    }
                }
                best_ev.veto_snr = max_veto;
                best_ev.veto_ratio = (best_ev.snr > 1.0e-6f) ? (max_veto / best_ev.snr) : 1.0f;
                if (!_veto_beams.empty()
                    && (max_veto >= _cfg.veto_snr_max
                        || best_ev.veto_ratio > _cfg.max_veto_beam_ratio)) {
                    r_veto++;
                    continue;
                }

                // Gate 3: Spectral breadth gate — passes broadband pulses, >= 25 MHz FRB scintles,
                // and scattered low-band Vela pulses while rejecting < 32 fine-channel narrowband RFI
                if (_n_active_ch >= 8U) {
                    const double base_tot = static_cast<double>(best_ts_med)
                                            * std::sqrt(static_cast<double>(best_ev.width_bins));
                    const double tot_ch = static_cast<double>(_n_active_ch);
                    const double eff_scale =
                        static_cast<double>(best_ts_scale) * static_cast<double>(best_w_scale);
                    const double loo_thresh = 0.5 * static_cast<double>(_cfg.snr_threshold);
                    const double inv_ch_scale =
                        1.0 / (static_cast<double>(kZQuantScale)
                               * std::sqrt(static_cast<double>(best_ev.width_bins)));
                    const int8_t* beam_base = _ring.data() + b * _n_active_ch * _row_stride;

                    double tot_z_sum = 0.0;
                    for (std::size_t a = 0; a < _n_active_ch; ++a) {
                        const std::size_t slot =
                            (static_cast<std::size_t>(best_ev.bin_index) + bs.shifts[best_di][a])
                            % _cap_bins;
                        const int8_t* src = beam_base + a * _row_stride + slot;
                        int32_t s_i = 0;
                        for (std::size_t k = 0; k < best_ev.width_bins; ++k) {
                            s_i += static_cast<int32_t>(src[k]);
                        }
                        const double za = static_cast<double>(s_i) * inv_ch_scale;
                        ch_z[a] = static_cast<float>(za);
                        tot_z_sum += za;
                    }

                    // 3a) Top-32 fine-channel leave-out check: rejects ALL < 32 fine-channel RFI
                    const std::size_t k_drop =
                        (_n_active_ch >= 256U) ? 32U : std::min<std::size_t>(32U, _n_active_ch / 8U);
                    bool passes_fine_breadth = true;
                    if (k_drop > 0U && k_drop < _n_active_ch) {
                        ch_z_copy.assign(ch_z.begin(), ch_z.end());
                        const std::size_t kth = _n_active_ch - k_drop;
                        std::nth_element(ch_z_copy.begin(),
                                         ch_z_copy.begin() + static_cast<std::ptrdiff_t>(kth),
                                         ch_z_copy.end());
                        double top_k_sum = 0.0;
                        for (std::size_t i = kth; i < _n_active_ch; ++i) {
                            top_k_sum += static_cast<double>(ch_z_copy[i]);
                        }
                        const double rem_ch = static_cast<double>(_n_active_ch - k_drop);
                        const double drop_k_snr =
                            ((tot_z_sum - top_k_sum) / std::sqrt(rem_ch)
                             - base_tot * std::sqrt(rem_ch / tot_ch))
                            / eff_scale;
                        passes_fine_breadth =
                            (drop_k_snr >= 0.35 * static_cast<double>(_cfg.snr_threshold));
                    }

                    // 3b) Broadband 4-quarter check (also populates telemetry metrics)
                    auto check_quarter_partition = [&](std::size_t shift_off,
                                                       bool record_metrics) -> bool {
                        std::array<double, 4> q_sum = {0.0, 0.0, 0.0, 0.0};
                        std::array<double, 4> q_cnt = {0.0, 0.0, 0.0, 0.0};
                        for (int q = 0; q < 4; ++q) {
                            const std::size_t a0 = (static_cast<std::size_t>(q) * _n_active_ch) / 4U;
                            const std::size_t a1 =
                                (static_cast<std::size_t>(q + 1) * _n_active_ch) / 4U;
                            double qs = 0.0;
                            for (std::size_t ai = a0; ai < a1; ++ai) {
                                const std::size_t a = (ai + shift_off) % _n_active_ch;
                                qs += static_cast<double>(ch_z[a]);
                            }
                            q_sum[q] = qs;
                            q_cnt[q] = static_cast<double>(a1 - a0);
                        }
                        double pos_tot = 0.0;
                        double max_q = 0.0;
                        int n_pos = 0;
                        int n_active_q = 0;
                        double min_loo = 1.0e9;
                        for (int q = 0; q < 4; ++q) {
                            if (q_cnt[q] <= 0.0 || tot_ch <= 0.0) {
                                continue;
                            }
                            ++n_active_q;
                            const double q_raw = q_sum[q] / std::sqrt(q_cnt[q]);
                            const double q_adj =
                                (q_raw - base_tot * std::sqrt(q_cnt[q] / tot_ch)) / eff_scale;
                            if (record_metrics) {
                                best_ev.subband_snrs[q] = static_cast<float>(q_adj);
                            }
                            if (q_adj > 0.0) {
                                pos_tot += q_adj;
                                max_q = std::max(max_q, q_adj);
                                ++n_pos;
                            }
                            const double rem_cnt = tot_ch - q_cnt[q];
                            if (rem_cnt > 0.0) {
                                const double rem_snr =
                                    ((tot_z_sum - q_sum[q]) / std::sqrt(rem_cnt)
                                     - base_tot * std::sqrt(rem_cnt / tot_ch))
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
                    const bool q_pass_0 = check_quarter_partition(0U, true);
                    const bool passes_broadband =
                        q_pass_0 && (half_sh == 0U || check_quarter_partition(half_sh, false));

                    // 3c) Band-limited astrophysical scintle / low-band scattered pulse check:
                    // Verify signal spans >= 25 MHz (>= 2 contiguous/shifted 12.5 MHz frequency
                    // blocks with leave-one-block-out S/N >= 0.35 * snr_threshold on BOTH half-shifted
                    // grids, rejecting narrowband RFI < 12.5 MHz).
                    bool passes_band_limited = false;
                    if (passes_fine_breadth && !passes_broadband) {
                        const double band_bw_mhz = std::max(1.0, _f_high_mhz - _f_low_mhz);
                        const double block_bw_mhz =
                            (band_bw_mhz >= 37.5) ? 12.5 : (band_bw_mhz / 3.0);
                        auto check_freq_grid = [&](double offset_mhz) -> bool {
                            const double f0 = _f_low_mhz - offset_mhz;
                            const std::size_t n_blks =
                                static_cast<std::size_t>(
                                    std::ceil((_f_high_mhz - f0) / block_bw_mhz))
                                + 1U;
                            std::vector<double> b_sum(n_blks, 0.0);
                            std::vector<std::size_t> b_cnt(n_blks, 0U);
                            for (std::size_t a = 0; a < _n_active_ch; ++a) {
                                const int idx = static_cast<int>(
                                    std::floor((_active_freqs_mhz[a] - f0) / block_bw_mhz));
                                if (idx >= 0 && static_cast<std::size_t>(idx) < n_blks) {
                                    b_sum[static_cast<std::size_t>(idx)] +=
                                        static_cast<double>(ch_z[a]);
                                    b_cnt[static_cast<std::size_t>(idx)]++;
                                }
                            }
                            double pos_tot = 0.0;
                            double max_b = 0.0;
                            int n_pos_sig = 0;
                            int n_active_b = 0;
                            double min_loo_b = 1.0e9;
                            for (std::size_t bi = 0; bi < n_blks; ++bi) {
                                if (b_cnt[bi] == 0U) {
                                    continue;
                                }
                                ++n_active_b;
                                const double bc = static_cast<double>(b_cnt[bi]);
                                const double b_snr =
                                    (b_sum[bi] / std::sqrt(bc)
                                     - base_tot * std::sqrt(bc / tot_ch))
                                    / eff_scale;
                                if (b_snr > 0.0) {
                                    pos_tot += b_snr;
                                    max_b = std::max(max_b, b_snr);
                                }
                                if (b_snr >= 1.5) {
                                    ++n_pos_sig;
                                }
                                const double rem_c = tot_ch - bc;
                                if (rem_c > 0.0) {
                                    const double rem_snr =
                                        ((tot_z_sum - b_sum[bi]) / std::sqrt(rem_c)
                                         - base_tot * std::sqrt(rem_c / tot_ch))
                                        / eff_scale;
                                    min_loo_b = std::min(min_loo_b, rem_snr);
                                }
                            }
                            const double max_b_frac = (pos_tot > 0.0) ? (max_b / pos_tot) : 1.0;
                            return (n_active_b >= 2) && (n_pos_sig >= 2) && (max_b_frac <= 0.72)
                                   && (min_loo_b >= 0.35 * static_cast<double>(_cfg.snr_threshold));
                        };
                        passes_band_limited =
                            check_freq_grid(0.0) && check_freq_grid(0.5 * block_bw_mhz);
                    }

                    if (!passes_fine_breadth || (!passes_broadband && !passes_band_limited)) {
                        r_sub++;
                        continue;
                    }
                }

                // Gate 4: Cross-science-beam anti-coincidence check
                std::size_t n_sci = 0;
                for (std::size_t ob = 0; ob < _cfg.max_beams; ++ob) {
                    if (_is_veto[ob] == 0U && _beam_states[ob].spec.enabled) {
                        ++n_sci;
                    }
                }
                if (n_sci >= 4U) {
                    std::size_t other_hits = 0;
                    const float peer_thresh = std::min(
                        _cfg.veto_snr_max,
                        std::max(4.0f, _cfg.max_veto_beam_ratio * best_ev.snr));
                    const float inv_bws = 1.0f / std::max(1.0f, best_w_scale);
                    for (std::size_t ob = 0; ob < _cfg.max_beams; ++ob) {
                        if (ob == b || _is_veto[ob] != 0U || !_beam_states[ob].spec.enabled) {
                            continue;
                        }
                        eval_beam_series_into(ob, &bs.shifts[best_di], eval_start, n_ext, acc_i32,
                                              ts_peer);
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
                            max_ob = std::max(
                                max_ob, boxcar_peak(ts_peer, j, best_ev.width_bins) * inv_bws);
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
    std::vector<uint32_t> _dm0_stale;
    std::vector<float> _dm0_w_mad;
    std::vector<uint8_t> _dm0_w_init;
    std::vector<float> _veto_med;
    std::vector<float> _veto_mad;
    std::vector<uint8_t> _veto_init;
    std::vector<uint32_t> _veto_stale;
    std::vector<float> _veto_w_mad;
    std::vector<uint8_t> _veto_w_init;
    std::vector<std::size_t> _veto_next_eval_bin;
    std::vector<std::size_t> _beam_cooldown_until_bin;
    std::vector<std::size_t> _beam_slew_warmup_until_bin;
    std::vector<uint8_t> _is_veto;
    std::vector<uint32_t> _veto_beams;
    std::vector<BeamState> _beam_states;

    std::size_t _cooldown_bins = 0;
    std::size_t _total_bins = 0;
    bool _has_expected_seq = false;
    int64_t _expected_next_seq = 0;
    uint64_t _last_frame_end_unix_ns = 0;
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
