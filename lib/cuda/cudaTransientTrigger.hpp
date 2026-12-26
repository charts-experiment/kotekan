#ifndef CUDA_TRANSIENT_TRIGGER_HPP
#define CUDA_TRANSIENT_TRIGGER_HPP

#include "chartsConstants.hpp"
#include "chartsDispersion.hpp"
#include "cudaDirectBeamTracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <deque>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace kotekan {

/**
 * @struct TransientTriggerConfig
 * @brief Configuration parameters for real-time transient detection, multi-beam RFI veto,
 *        multi-second dispersed-sweep monitoring, and VRAM ring buffer dumping.
 */
struct TransientTriggerConfig {
    bool enabled = true;
    float sk_threshold = 0.08f;        ///< Threshold |SK(f) - 1.0| > sk_threshold to flag channel
    float rfi_threshold = 0.30f;       ///< Threshold mean(R_bv) < rfi_threshold to reject common RFI
    uint32_t min_flagged_channels = 8; ///< Minimum flagged channels to trigger candidate event
    uint32_t ring_buffer_depth = 32;   ///< Circular ring buffer depth in frames
    uint32_t pre_trigger_frames = 4;   ///< Leading frames prior to trigger to extract
    uint32_t post_trigger_frames = 4;  ///< Trailing frames after trigger to extract
    std::string dump_directory = "./transient_dumps"; ///< Output directory for candidate disk dumps
    bool auto_dump_enabled = true;  ///< Automatically dump candidate frames on trigger fire
    uint32_t cooldown_frames = 200; ///< Refractory cooldown period in frames (~10.2s) between dumps
    uint32_t min_free_disk_gb = 20; ///< Minimum free disk space in GB required to write dumps
    uint32_t max_auto_dumps = 20;   ///< Maximum automated candidate dumps per session
    bool enable_multibeam_veto = true; ///< Reject common-mode transients across multiple beams
    float min_sidelobe_confidence = 0.5f; ///< Minimum SPOTLIGHT C = SNR * (1 - P_side/P_peak)
    float max_sidelobe_ratio = 0.70f;     ///< Maximum allowed non-peak/peak excess power ratio
    uint32_t subframe_chunk_samples = 256; ///< Sub-frame integration chunk size in samples

    // Multi-format & off-source veto beam configuration
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64;
    float input_scale = 1.0f;
    std::vector<uint32_t> veto_beam_ids; ///< Off-source RFI veto beam indices (empty = legacy mode)
    float max_veto_beam_ratio = 0.45f;   ///< Reject candidate if E_veto / E_target > threshold

    // Multi-second rolling incoherent dedispersion monitor (handles DM > 500 pc cm^-3 sweeps)
    bool enable_dispersed_search = false;
    float dispersion_history_s = 22.0f; ///< Rolling dynamic-spectrum history duration (seconds)
    uint32_t filterbank_presum_samples = 480; ///< 480 * 3.333 us = 1.6 ms per filterbank bin (32/frame)
    float dispersed_snr_threshold = 7.0f;
    float dm0_ratio_min = 1.5f;
    float veto_snr_max = 5.0f;
    std::vector<double> dm_trials = {68.0, 175.0, 292.5, 460.8, 527.7, 830.0};
    std::string rfi_notch_ranges_mhz; ///< Optional comma-separated MHz notch ranges "lo-hi,lo-hi"
    std::string alerts_jsonl_path;    ///< Optional JSONL path for dispersed candidate alerts

    std::uint64_t veto_beam_mask() const {
        std::uint64_t mask = 0ULL;
        for (uint32_t b : veto_beam_ids) {
            if (b < 64U) {
                mask |= (1ULL << b);
            }
        }
        return mask;
    }
};

/**
 * @struct TransientSubframeMetrics
 * @brief Sub-frame multi-beam coincidence & sidelobe/veto discrimination summary.
 */
struct TransientSubframeMetrics {
    float max_sidelobe_confidence = 0.0f;
    float min_sidelobe_ratio = 1.0f;
    float mean_sidelobe_ratio = 1.0f;
    float veto_excess_ratio = 0.0f;
    uint32_t peak_beam_id = 0;
    uint32_t peak_chunk_id = 0;
    uint32_t valid_chunks = 0;
};

/**
 * @struct TransientFrameMetrics
 * @brief Detection metrics and trigger decision for a single data frame.
 */
struct TransientFrameMetrics {
    uint32_t frame_id = 0;
    uint64_t timestamp_ns = 0;
    uint32_t flagged_channels = 0;
    float mean_sk = 1.0f;
    float min_sk = 1.0f;
    float max_sk = 1.0f;
    float median_sk = 1.0f;
    float mean_r01 = 0.0f;
    float max_sidelobe_confidence = 0.0f;
    float sidelobe_ratio = 0.0f;
    float veto_excess_ratio = 0.0f;
    uint32_t peak_beam_id = 0;
    bool trigger_fired = false;
};

/**
 * @struct DispersedCandidateEvent
 * @brief Candidate emitted by the rolling multi-second dispersed-sweep detector.
 */
struct DispersedCandidateEvent {
    uint32_t beam_id = 0;
    double dm = 0.0;
    float snr = 0.0f;
    float snr_dm0 = 0.0f;
    float dm0_ratio = 0.0f;
    float veto_snr = 0.0f;
    float veto_ratio = 0.0f;
    uint32_t width_bins = 1;
    double width_ms = 0.0;
    uint64_t toa_unix_ns = 0;
    double sweep_s = 0.0;
    int64_t bin_index = 0;
    bool vetoed_dm0 = false;
    bool vetoed_beam = false;
    bool vetoed_subband = false;
};

/// Parse comma-separated frequency notch ranges (e.g. "357.5-380.0,414-418").
inline std::vector<std::pair<double, double>> parse_notch_ranges_mhz(const std::string& spec) {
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

/**
 * @class DispersedSweepDetector
 * @brief Host-RAM rolling incoherent dedispersion engine supporting multi-second sweeps
 *        (DM from ~10 up through > 800 pc cm^-3) with DM=0, subband occupancy, and off-source
 *        veto-beam anti-coincidence checks.
 */
class DispersedSweepDetector {
public:
    DispersedSweepDetector() = default;

    void configure(std::size_t n_freq, std::size_t num_beams, double freq_start_mhz,
                   double freq_step_mhz, double dt_bin_s, double history_s,
                   const std::vector<double>& dm_trials,
                   const std::vector<uint32_t>& veto_beam_ids,
                   float snr_threshold = 7.0f, float dm0_ratio_min = 1.5f,
                   float max_veto_ratio = 0.45f, float veto_snr_max = 5.0f,
                   const std::vector<std::pair<double, double>>& notch_ranges_mhz = {},
                   std::size_t cooldown_bins = 0) {
        _n_freq = n_freq;
        _num_beams = num_beams;
        _freq_start_mhz = freq_start_mhz;
        _freq_step_mhz = freq_step_mhz;
        _dt_bin_s = std::max(1.0e-5, dt_bin_s);
        _snr_threshold = snr_threshold;
        _dm0_ratio_min = dm0_ratio_min;
        _max_veto_ratio = max_veto_ratio;
        _veto_snr_max = veto_snr_max;
        _cooldown_bins = cooldown_bins;

        _freqs_mhz.resize(n_freq);
        _channel_mask.assign(n_freq, 1U);
        _f_ref_mhz = 0.0;
        _n_active_freq = 0;
        for (std::size_t f = 0; f < n_freq; ++f) {
            _freqs_mhz[f] = freq_start_mhz + static_cast<double>(f) * freq_step_mhz;
            for (const auto& nr : notch_ranges_mhz) {
                if (_freqs_mhz[f] >= nr.first && _freqs_mhz[f] <= nr.second) {
                    _channel_mask[f] = 0U;
                    break;
                }
            }
            if (_channel_mask[f] != 0U) {
                ++_n_active_freq;
                _f_ref_mhz = std::max(_f_ref_mhz, _freqs_mhz[f]);
            }
        }
        if (_n_active_freq == 0 && n_freq > 0) {
            _f_ref_mhz = *std::max_element(_freqs_mhz.begin(), _freqs_mhz.end());
        }
        double f_min_mhz = _f_ref_mhz;
        for (std::size_t f = 0; f < n_freq; ++f) {
            if (_channel_mask[f] != 0U) {
                f_min_mhz = std::min(f_min_mhz, _freqs_mhz[f]);
            }
        }

        _dm_trials.clear();
        for (double d : dm_trials) {
            if (std::isfinite(d) && d > 0.0) {
                _dm_trials.push_back(d);
            }
        }
        _shifts.resize(_dm_trials.size());
        _max_shift = 0;
        for (std::size_t di = 0; di < _dm_trials.size(); ++di) {
            _shifts[di].resize(n_freq, 0U);
            for (std::size_t f = 0; f < n_freq; ++f) {
                if (_channel_mask[f] == 0U || _f_ref_mhz <= 0.0) {
                    continue;
                }
                const double delay_s = charts::constants::k_dm * _dm_trials[di]
                                       * (1.0 / (_freqs_mhz[f] * _freqs_mhz[f])
                                          - 1.0 / (_f_ref_mhz * _f_ref_mhz));
                const std::size_t sh =
                    static_cast<std::size_t>(std::max<int64_t>(0, std::llround(delay_s / _dt_bin_s)));
                _shifts[di][f] = sh;
                _max_shift = std::max(_max_shift, sh);
            }
        }

        const double max_dm = _dm_trials.empty()
                                  ? 0.0
                                  : *std::max_element(_dm_trials.begin(), _dm_trials.end());
        const double max_sweep_s =
            (f_min_mhz > 0.0 && _f_ref_mhz > 0.0)
                ? charts::constants::k_dm * max_dm
                      * (1.0 / (f_min_mhz * f_min_mhz) - 1.0 / (_f_ref_mhz * _f_ref_mhz))
                : 0.0;
        const double eff_hist_s = std::max(history_s, max_sweep_s + 2.0);
        _cap_bins = static_cast<std::size_t>(std::ceil(eff_hist_s / _dt_bin_s)) + 64U;
        if (_cap_bins < _max_shift + 64U) {
            _cap_bins = _max_shift + 64U;
        }

        _is_veto.assign(num_beams, 0U);
        _veto_beams.clear();
        _science_beams.clear();
        for (uint32_t vb : veto_beam_ids) {
            if (vb < num_beams && _is_veto[vb] == 0U) {
                _is_veto[vb] = 1U;
                _veto_beams.push_back(vb);
            }
        }
        for (std::size_t b = 0; b < num_beams; ++b) {
            if (_is_veto[b] == 0U) {
                _science_beams.push_back(static_cast<uint32_t>(b));
            }
        }

        // Ring layout: [beam][freq][bin_ring] for cache-friendly dedispersion along time
        _ring.assign(num_beams * n_freq * _cap_bins, 0.0f);
        _ema_mean.assign(num_beams * n_freq, 0.0f);
        _ema_var.assign(num_beams * n_freq, 1.0f);
        _ema_init.assign(num_beams * n_freq, 0U);
        _ema_stale_frames.assign(num_beams * n_freq, 0U);
        _dm_ts_med.assign(num_beams * _dm_trials.size(), 0.0f);
        _dm_ts_mad.assign(num_beams * _dm_trials.size(), 1.0f);
        _dm_ts_init.assign(num_beams * _dm_trials.size(), 0U);
        _dm_w_mad.assign(num_beams * _dm_trials.size() * 5U, 1.0f);
        _dm_w_init.assign(num_beams * _dm_trials.size() * 5U, 0U);
        _dm0_ts_med.assign(num_beams, 0.0f);
        _dm0_ts_mad.assign(num_beams, 1.0f);
        _dm0_ts_init.assign(num_beams, 0U);
        _beam_cooldown_until_bin.assign(num_beams, 0U);
        _f_min_active_mhz = f_min_mhz;
        _total_bins = 0;
        _next_eval_bin = 0;
        _last_rejected_dm0 = 0;
        _last_rejected_veto = 0;
        _last_rejected_subband = 0;
        _ema_reseed_count = 0;
    }

    /// Push one frame of power filterbank [n_bins_in][n_freq][beam_stride] and return new events.
    std::vector<DispersedCandidateEvent> push_frame(const float* fb_power, std::size_t n_bins_in,
                                                    std::size_t beam_stride,
                                                    uint64_t frame_start_unix_ns) {
        std::vector<DispersedCandidateEvent> out;
        if (!fb_power || n_bins_in == 0 || _n_freq == 0 || _n_active_freq == 0 || _num_beams == 0
            || _cap_bins == 0) {
            return out;
        }

        auto robust_med_mad = [](std::vector<float>& vals) -> std::pair<float, float> {
            if (vals.empty()) {
                return {0.0f, 1.0f};
            }
            const std::size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
            const float med = vals[mid];
            for (float& v : vals) {
                v = std::abs(v - med);
            }
            std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
            return {med, 1.4826f * vals[mid]};
        };

        std::vector<float> tmp_vals;
        tmp_vals.reserve(n_bins_in);

        // 1. Normalize each active (beam, freq) using causal running EMA with automatic
        //    re-seeding after >= 4 consecutive stale frames (prevents lockup after beam slews).
        constexpr float kEmaAlpha = 0.01f;
        constexpr uint32_t kMaxStaleFrames = 4U;
        for (std::size_t b = 0; b < _num_beams; ++b) {
            for (std::size_t f = 0; f < _n_freq; ++f) {
                if (_channel_mask[f] == 0U) {
                    continue;
                }
                const std::size_t bf = b * _n_freq + f;
                double frame_sum = 0.0;
                double frame_sq = 0.0;
                tmp_vals.clear();
                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const float p = fb_power[(t * _n_freq + f) * beam_stride + b];
                    if (std::isfinite(p) && p > 0.0f) {
                        frame_sum += static_cast<double>(p);
                        frame_sq += static_cast<double>(p) * static_cast<double>(p);
                        tmp_vals.push_back(p);
                    }
                }
                const std::size_t valid_cnt = tmp_vals.size();

                float mu = _ema_mean[bf];
                float sig = std::sqrt(std::max(_ema_var[bf], 1.0e-12f));
                if (_ema_init[bf] == 0U && valid_cnt >= 4) {
                    auto [med0, mad0] = robust_med_mad(tmp_vals);
                    const double m0 = frame_sum / static_cast<double>(valid_cnt);
                    const double v_fallback =
                        std::max(1.0e-12, frame_sq / static_cast<double>(valid_cnt) - m0 * m0);
                    const float s0 =
                        (mad0 > 1.0e-6f) ? mad0 : static_cast<float>(std::sqrt(v_fallback));
                    mu = med0;
                    sig = std::max(s0, 1.0e-6f);
                    _ema_mean[bf] = mu;
                    _ema_var[bf] = std::max(1.0e-12f, sig * sig);
                    _ema_init[bf] = 1U;
                    _ema_stale_frames[bf] = 0U;
                }

                float* ring_bf = _ring.data() + bf * _cap_bins;
                double clean_sum = 0.0;
                double clean_sq = 0.0;
                std::size_t clean_cnt = 0;
                for (std::size_t t = 0; t < n_bins_in; ++t) {
                    const std::size_t slot = (_total_bins + t) % _cap_bins;
                    const float p = fb_power[(t * _n_freq + f) * beam_stride + b];
                    if (_ema_init[bf] != 0U && std::isfinite(p) && p > 0.0f && sig > 1.0e-6f) {
                        const float z = (p - mu) / sig;
                        ring_bf[slot] = std::max(-8.0f, std::min(10.0f, z));
                        if (std::abs(z) < 4.0f) {
                            clean_sum += static_cast<double>(p);
                            clean_sq += static_cast<double>(p) * static_cast<double>(p);
                            ++clean_cnt;
                        }
                    } else {
                        ring_bf[slot] = 0.0f;
                    }
                }
                if (_ema_init[bf] != 0U) {
                    if (clean_cnt >= std::max<std::size_t>(4, n_bins_in / 2)) {
                        const float cm =
                            static_cast<float>(clean_sum / static_cast<double>(clean_cnt));
                        const float cv = std::max(
                            1.0e-12f,
                            static_cast<float>(clean_sq / static_cast<double>(clean_cnt)) - cm * cm);
                        _ema_mean[bf] = (1.0f - kEmaAlpha) * _ema_mean[bf] + kEmaAlpha * cm;
                        _ema_var[bf] = (1.0f - kEmaAlpha) * _ema_var[bf] + kEmaAlpha * cv;
                        _ema_stale_frames[bf] = 0U;
                    } else if (valid_cnt >= 4) {
                        ++_ema_stale_frames[bf];
                        if (_ema_stale_frames[bf] >= kMaxStaleFrames) {
                            // Rebuild tmp_vals from unfiltered frame samples and re-seed EMA.
                            tmp_vals.clear();
                            for (std::size_t t = 0; t < n_bins_in; ++t) {
                                const float p = fb_power[(t * _n_freq + f) * beam_stride + b];
                                if (std::isfinite(p) && p > 0.0f) {
                                    tmp_vals.push_back(p);
                                }
                            }
                            auto [med_r, mad_r] = robust_med_mad(tmp_vals);
                            const double m_r = frame_sum / static_cast<double>(valid_cnt);
                            const double v_r = std::max(
                                1.0e-12, frame_sq / static_cast<double>(valid_cnt) - m_r * m_r);
                            const float s_r =
                                (mad_r > 1.0e-6f) ? mad_r : static_cast<float>(std::sqrt(v_r));
                            _ema_mean[bf] = med_r;
                            _ema_var[bf] = std::max(1.0e-12f, s_r * s_r);
                            _ema_stale_frames[bf] = 0U;
                            ++_ema_reseed_count;
                            // Re-normalize current frame slots with updated baseline.
                            for (std::size_t t = 0; t < n_bins_in; ++t) {
                                const std::size_t slot = (_total_bins + t) % _cap_bins;
                                const float p = fb_power[(t * _n_freq + f) * beam_stride + b];
                                if (std::isfinite(p) && p > 0.0f && s_r > 1.0e-6f) {
                                    const float zr = (p - med_r) / s_r;
                                    ring_bf[slot] = std::max(-8.0f, std::min(10.0f, zr));
                                } else {
                                    ring_bf[slot] = 0.0f;
                                }
                            }
                        }
                    }
                }
            }
        }

        _total_bins += n_bins_in;
        constexpr std::size_t kWidths[5] = {1, 2, 4, 8, 16};
        constexpr std::size_t kMaxW = 16;

        if (_total_bins <= _max_shift + kMaxW + 4U) {
            return out;
        }
        const std::size_t eval_end = _total_bins - _max_shift - kMaxW;
        if (eval_end <= _next_eval_bin) {
            return out;
        }

        const std::size_t eval_start = _next_eval_bin;
        const std::size_t n_eval = eval_end - eval_start;
        const std::size_t n_ext = n_eval + kMaxW;
        const double inv_sqrt_nf = 1.0 / std::sqrt(static_cast<double>(_n_active_freq));

        auto eval_beam_dm = [&](uint32_t beam, const std::vector<std::size_t>* shifts_ptr,
                                std::vector<float>& ts_out) {
            ts_out.assign(n_ext, 0.0f);
            for (std::size_t f = 0; f < _n_freq; ++f) {
                if (_channel_mask[f] == 0U) {
                    continue;
                }
                const float* ring_bf = _ring.data() + (beam * _n_freq + f) * _cap_bins;
                const std::size_t sh = shifts_ptr ? (*shifts_ptr)[f] : 0U;
                for (std::size_t i = 0; i < n_ext; ++i) {
                    const std::size_t abs_b = eval_start + i + sh;
                    ts_out[i] += ring_bf[abs_b % _cap_bins];
                }
            }
            for (std::size_t i = 0; i < n_ext; ++i) {
                ts_out[i] = static_cast<float>(ts_out[i] * inv_sqrt_nf);
            }
        };

        auto normalize_ts_running = [&](std::vector<float>& ts, float& med_state, float& mad_state,
                                        std::uint8_t& init_state,
                                        const float* cap_mad_ptr) -> std::pair<float, float> {
            constexpr float kTsAlpha = 0.10f;
            float f_med = 0.0f;
            float f_mad = 1.0f;
            if (n_eval >= 8U) {
                tmp_vals.assign(ts.begin(), ts.begin() + static_cast<std::ptrdiff_t>(n_eval));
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
            const float center = (n_eval >= 16U) ? f_med : med_state;
            float scale = (n_eval >= 16U) ? std::max(1.0f, std::max(mad_state, f_mad))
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

        auto boxcar_peak = [&](const std::vector<float>& ts, std::size_t i0, std::size_t w) -> float {
            double s = 0.0;
            for (std::size_t k = 0; k < w && (i0 + k) < ts.size(); ++k) {
                s += static_cast<double>(ts[i0 + k]);
            }
            return static_cast<float>(s / std::sqrt(static_cast<double>(w)));
        };

        std::vector<float> ts_dm0, ts_dm, ts_veto_dm, ts_veto_dm0, box_vals;
        std::vector<std::size_t> active_freqs;
        active_freqs.reserve(_n_active_freq);
        for (std::size_t f = 0; f < _n_freq; ++f) {
            if (_channel_mask[f] != 0U) {
                active_freqs.push_back(f);
            }
        }
        const double inv_fmin2 = (_f_min_active_mhz > 0.0)
                                     ? (1.0 / (_f_min_active_mhz * _f_min_active_mhz))
                                     : 0.0;
        const double inv_fmax2 = (_f_ref_mhz > 0.0) ? (1.0 / (_f_ref_mhz * _f_ref_mhz)) : 0.0;

        for (uint32_t b : _science_beams) {
            DispersedCandidateEvent best_ev;
            bool found = false;
            float best_ts_med = 0.0f;
            float best_ts_scale = 1.0f;
            float best_w_scale = 1.0f;
            std::vector<float> dm_scales(_dm_trials.size(), 1.0f);

            for (std::size_t di = 0; di < _dm_trials.size(); ++di) {
                eval_beam_dm(b, &_shifts[di], ts_dm);
                const std::size_t bdi = b * _dm_trials.size() + di;
                auto [ts_med, ts_scale] = normalize_ts_running(
                    ts_dm, _dm_ts_med[bdi], _dm_ts_mad[bdi], _dm_ts_init[bdi], nullptr);
                dm_scales[di] = ts_scale;

                box_vals.resize(n_eval);
                for (std::size_t wi = 0; wi < 5; ++wi) {
                    const std::size_t w = kWidths[wi];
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
                    // Track per-width empirical MAD so slow baseline red-noise ripples at w=8,16
                    // scale to true unit sigma instead of storming the widest boxcar.
                    float w_scale = 1.0f;
                    if (wi > 0U && n_eval >= 16U) {
                        const std::size_t widx = bdi * 5U + wi;
                        tmp_vals.assign(box_vals.begin(), box_vals.end());
                        auto [bm, bmad] = robust_med_mad(tmp_vals);
                        (void)bm;
                        const float cur_mad = std::max(1.0f, bmad);
                        if (_dm_w_init[widx] == 0U) {
                            _dm_w_mad[widx] = cur_mad;
                            _dm_w_init[widx] = 1U;
                        } else {
                            constexpr float kWAlpha = 0.05f;
                            _dm_w_mad[widx] = (1.0f - kWAlpha) * _dm_w_mad[widx] + kWAlpha * cur_mad;
                        }
                        w_scale = std::max(1.0f, std::max(_dm_w_mad[widx], cur_mad));
                    }
                    const float inv_ws = 1.0f / w_scale;
                    for (std::size_t i = 0; i < n_eval; ++i) {
                        const float snr = box_vals[i] * inv_ws;
                        if (snr >= _snr_threshold && (!found || snr > best_ev.snr)) {
                            found = true;
                            best_ts_med = ts_med;
                            best_ts_scale = ts_scale;
                            best_w_scale = w_scale;
                            best_ev = DispersedCandidateEvent{};
                            best_ev.beam_id = b;
                            best_ev.dm = _dm_trials[di];
                            best_ev.snr = snr;
                            best_ev.width_bins = static_cast<uint32_t>(w);
                            best_ev.width_ms = static_cast<double>(w) * _dt_bin_s * 1.0e3;
                            best_ev.bin_index = static_cast<int64_t>(eval_start + i);
                            best_ev.sweep_s =
                                std::abs(charts::constants::k_dm * _dm_trials[di]
                                         * (inv_fmin2 - inv_fmax2));
                            const int64_t rel_from_frame_start =
                                static_cast<int64_t>(eval_start + i)
                                - static_cast<int64_t>(_total_bins - n_bins_in);
                            const double toa_offset_ns =
                                (static_cast<double>(rel_from_frame_start) + 0.5 * w) * _dt_bin_s
                                * 1.0e9;
                            best_ev.toa_unix_ns =
                                (static_cast<double>(frame_start_unix_ns) + toa_offset_ns > 0.0)
                                    ? static_cast<uint64_t>(
                                          static_cast<double>(frame_start_unix_ns) + toa_offset_ns)
                                    : 0ULL;
                        }
                    }
                }
            }

            // Update DM=0 running statistics each frame (capped by median DM scale so broadband
            // zero-DM RFI cannot self-mask).
            eval_beam_dm(b, nullptr, ts_dm0);
            float dm_med_scale = 1.0f;
            if (!dm_scales.empty()) {
                std::nth_element(dm_scales.begin(), dm_scales.begin() + dm_scales.size() / 2,
                                 dm_scales.end());
                dm_med_scale = dm_scales[dm_scales.size() / 2];
            }
            normalize_ts_running(ts_dm0, _dm0_ts_med[b], _dm0_ts_mad[b], _dm0_ts_init[b],
                                 &dm_med_scale);

            if (!found) {
                continue;
            }
            if (_cooldown_bins > 0U
                && static_cast<std::size_t>(best_ev.bin_index) < _beam_cooldown_until_bin[b]) {
                continue;
            }

            const std::size_t rel_i =
                static_cast<std::size_t>(best_ev.bin_index - static_cast<int64_t>(eval_start));
            const std::size_t best_di = static_cast<std::size_t>(
                std::find(_dm_trials.begin(), _dm_trials.end(), best_ev.dm) - _dm_trials.begin());

            // Gate 1: DM=0 anti-RFI check on target beam
            float max_dm0 = 0.0f;
            const std::size_t w0 = (rel_i > kMaxW) ? (rel_i - kMaxW) : 0U;
            const std::size_t w1 = std::min(n_eval, rel_i + kMaxW + 1U);
            for (std::size_t wi = 0; wi < 5; ++wi) {
                const std::size_t w = kWidths[wi];
                for (std::size_t j = w0; j < w1; ++j) {
                    max_dm0 = std::max(max_dm0, boxcar_peak(ts_dm0, j, w));
                }
            }
            best_ev.snr_dm0 = max_dm0;
            best_ev.dm0_ratio = best_ev.snr / std::max(max_dm0, 1.0f);
            if (max_dm0 > 0.0f && best_ev.dm0_ratio < _dm0_ratio_min) {
                best_ev.vetoed_dm0 = true;
                _last_rejected_dm0++;
                continue;
            }

            // Gate 2: Off-source veto-beam anti-coincidence check at same (t, DM, w) and DM=0
            float max_veto = 0.0f;
            for (uint32_t vb : _veto_beams) {
                eval_beam_dm(vb, &_shifts[best_di], ts_veto_dm);
                eval_beam_dm(vb, nullptr, ts_veto_dm0);
                // Center and MAD-scale veto beam series consistently to remove skewness bias.
                if (n_eval >= 8U) {
                    tmp_vals.assign(ts_veto_dm.begin(),
                                    ts_veto_dm.begin() + static_cast<std::ptrdiff_t>(n_eval));
                    auto [vm, vs] = robust_med_mad(tmp_vals);
                    const float inv_vs = 1.0f / std::max(1.0f, vs);
                    for (float& x : ts_veto_dm) {
                        x = (x - vm) * inv_vs;
                    }
                    tmp_vals.assign(ts_veto_dm0.begin(),
                                    ts_veto_dm0.begin() + static_cast<std::ptrdiff_t>(n_eval));
                    auto [vm0, vs0] = robust_med_mad(tmp_vals);
                    const float inv_vs0 = 1.0f / std::max(1.0f, vs0);
                    for (float& x : ts_veto_dm0) {
                        x = (x - vm0) * inv_vs0;
                    }
                }
                for (std::size_t j = w0; j < w1; ++j) {
                    max_veto = std::max(max_veto, boxcar_peak(ts_veto_dm, j, best_ev.width_bins));
                    max_veto = std::max(max_veto, boxcar_peak(ts_veto_dm0, j, best_ev.width_bins));
                }
            }
            best_ev.veto_snr = max_veto;
            best_ev.veto_ratio = (best_ev.snr > 1.0e-6f) ? (max_veto / best_ev.snr) : 1.0f;
            if (!_veto_beams.empty()
                && (max_veto >= _veto_snr_max || best_ev.veto_ratio > _max_veto_ratio)) {
                best_ev.vetoed_beam = true;
                _last_rejected_veto++;
                continue;
            }

            // Gate 3: 4-quarter broadband subband occupancy + leave-one-subband-out (LOO) S/N
            // (checked on both standard and half-shifted active-channel partitions).
            if (active_freqs.size() >= 8U) {
                const double base_tot =
                    static_cast<double>(best_ts_med) * std::sqrt(static_cast<double>(best_ev.width_bins));
                const double tot_cnt =
                    static_cast<double>(active_freqs.size() * best_ev.width_bins);
                const double eff_scale =
                    static_cast<double>(best_ts_scale) * static_cast<double>(best_w_scale);
                const double loo_thresh = 0.5 * static_cast<double>(_snr_threshold);

                auto check_partition = [&](std::size_t shift_off) -> bool {
                    std::array<double, 4> q_sum = {0.0, 0.0, 0.0, 0.0};
                    std::array<double, 4> q_cnt = {0.0, 0.0, 0.0, 0.0};
                    const std::size_t na = active_freqs.size();
                    double tot_sum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const std::size_t a0 = (q * na) / 4;
                        const std::size_t a1 = ((q + 1) * na) / 4;
                        double qs = 0.0;
                        for (std::size_t ai = a0; ai < a1; ++ai) {
                            const std::size_t f = active_freqs[(ai + shift_off) % na];
                            const float* ring_bf = _ring.data() + (b * _n_freq + f) * _cap_bins;
                            const std::size_t sh = _shifts[best_di][f];
                            for (std::size_t k = 0; k < best_ev.width_bins; ++k) {
                                qs += static_cast<double>(
                                    ring_bf[(static_cast<std::size_t>(best_ev.bin_index) + k + sh)
                                            % _cap_bins]);
                            }
                        }
                        q_sum[q] = qs;
                        q_cnt[q] = static_cast<double>((a1 - a0) * best_ev.width_bins);
                        tot_sum += qs;
                    }
                    double pos_tot = 0.0;
                    double max_q = 0.0;
                    int n_pos = 0;
                    int n_active_q = 0;
                    double min_loo = 1e9;
                    for (int q = 0; q < 4; ++q) {
                        if (q_cnt[q] <= 0.0 || tot_cnt <= 0.0) {
                            continue;
                        }
                        ++n_active_q;
                        const double q_raw = q_sum[q] / std::sqrt(q_cnt[q]);
                        const double q_adj =
                            (q_raw - base_tot * std::sqrt(q_cnt[q] / tot_cnt)) / eff_scale;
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
                    const int req_pos = std::min(3, std::max(1, n_active_q));
                    return (n_pos >= req_pos) && (max_frac <= 0.55)
                           && (min_loo >= loo_thresh || n_active_q < 2);
                };

                const std::size_t half_sh = active_freqs.size() / 8U;
                if (!check_partition(0U) || (half_sh > 0U && !check_partition(half_sh))) {
                    best_ev.vetoed_subband = true;
                    _last_rejected_subband++;
                    continue;
                }
            }

            // Gate 4: Cross-science-beam anti-coincidence (rejects multi-beam RFI that falls
            // into an off-source veto beam sidelobe null when >= 2 other science beams fire
            // simultaneously at the same (t, DM, width)).
            if (_science_beams.size() >= 4U) {
                std::size_t other_hits = 0;
                const float peer_thresh =
                    std::min(_veto_snr_max, std::max(4.0f, _max_veto_ratio * best_ev.snr));
                for (uint32_t ob : _science_beams) {
                    if (ob == b) {
                        continue;
                    }
                    eval_beam_dm(ob, &_shifts[best_di], ts_veto_dm);
                    if (n_eval >= 8U) {
                        tmp_vals.assign(ts_veto_dm.begin(),
                                        ts_veto_dm.begin() + static_cast<std::ptrdiff_t>(n_eval));
                        auto [om, os] = robust_med_mad(tmp_vals);
                        const float inv_os = 1.0f / std::max(1.0f, os);
                        for (float& x : ts_veto_dm) {
                            x = (x - om) * inv_os;
                        }
                    }
                    float max_ob = 0.0f;
                    for (std::size_t j = w0; j < w1; ++j) {
                        max_ob = std::max(max_ob, boxcar_peak(ts_veto_dm, j, best_ev.width_bins));
                    }
                    if (max_ob >= peer_thresh) {
                        ++other_hits;
                        if (other_hits >= 2U) {
                            break;
                        }
                    }
                }
                if (other_hits >= 2U) {
                    best_ev.vetoed_beam = true;
                    _last_rejected_veto++;
                    continue;
                }
            }

            if (_cooldown_bins > 0U) {
                _beam_cooldown_until_bin[b] =
                    static_cast<std::size_t>(best_ev.bin_index) + _cooldown_bins;
            }
            out.push_back(best_ev);
        }

        _next_eval_bin = eval_end;
        return out;
    }

    uint64_t rejected_dm0() const {
        return _last_rejected_dm0;
    }
    uint64_t rejected_veto() const {
        return _last_rejected_veto;
    }
    uint64_t rejected_subband() const {
        return _last_rejected_subband;
    }
    uint64_t ema_reseed_count() const {
        return _ema_reseed_count;
    }
    std::size_t active_freq_count() const {
        return _n_active_freq;
    }
    std::size_t capacity_bins() const {
        return _cap_bins;
    }
    std::size_t max_shift_bins() const {
        return _max_shift;
    }

private:
    std::size_t _n_freq = 0;
    std::size_t _n_active_freq = 0;
    std::size_t _num_beams = 0;
    double _freq_start_mhz = 300.0;
    double _freq_step_mhz = 0.3;
    double _f_ref_mhz = 400.5;
    double _f_min_active_mhz = 300.0;
    double _dt_bin_s = 0.0016;
    float _snr_threshold = 7.0f;
    float _dm0_ratio_min = 1.5f;
    float _max_veto_ratio = 0.45f;
    float _veto_snr_max = 5.0f;
    std::size_t _cooldown_bins = 0;

    std::vector<double> _freqs_mhz;
    std::vector<std::uint8_t> _channel_mask;
    std::vector<double> _dm_trials;
    std::vector<std::vector<std::size_t>> _shifts;
    std::size_t _max_shift = 0;
    std::size_t _cap_bins = 0;

    std::vector<std::uint8_t> _is_veto;
    std::vector<uint32_t> _veto_beams;
    std::vector<uint32_t> _science_beams;

    std::vector<float> _ring;
    std::vector<float> _ema_mean;
    std::vector<float> _ema_var;
    std::vector<std::uint8_t> _ema_init;
    std::vector<uint32_t> _ema_stale_frames;
    std::vector<float> _dm_ts_med;
    std::vector<float> _dm_ts_mad;
    std::vector<std::uint8_t> _dm_ts_init;
    std::vector<float> _dm_w_mad;
    std::vector<std::uint8_t> _dm_w_init;
    std::vector<float> _dm0_ts_med;
    std::vector<float> _dm0_ts_mad;
    std::vector<std::uint8_t> _dm0_ts_init;
    std::vector<std::size_t> _beam_cooldown_until_bin;
    std::size_t _total_bins = 0;
    std::size_t _next_eval_bin = 0;
    uint64_t _last_rejected_dm0 = 0;
    uint64_t _last_rejected_veto = 0;
    uint64_t _last_rejected_subband = 0;
    uint64_t _ema_reseed_count = 0;
};

/**
 * @brief Launch the single-pass transient detection metrics kernel (multi-format, configurable
 *        target beam & veto beam).
 */
void launch_transient_detection_metrics_formatted(
    const void* d_voltages, float2* d_metrics, std::size_t n_time, std::size_t n_freq,
    std::size_t num_beams, std::size_t max_beams_stride, cudaStream_t stream = 0,
    const std::uint8_t* d_rfi_mask = nullptr, std::size_t chunk_size = 256,
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64, float input_scale = 1.0f,
    std::size_t primary_beam = 0, std::size_t veto_beam = 1);

/**
 * @brief Launch per-beam SK and beam-veto correlation metrics for ALL active beams
 *        simultaneously. Output layout is d_metrics[beam * n_freq + f].
 */
void launch_transient_detection_metrics_allbeams_formatted(
    const void* d_voltages, float2* d_metrics, std::size_t n_time, std::size_t n_freq,
    std::size_t num_beams, std::size_t max_beams_stride, cudaStream_t stream = 0,
    const std::uint8_t* d_rfi_mask = nullptr, std::size_t chunk_size = 256,
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64, float input_scale = 1.0f,
    std::size_t veto_beam = 1);

/**
 * @brief Legacy float2 overload for transient detection metrics kernel.
 */
void launch_transient_detection_metrics(const float2* d_voltages, float2* d_metrics,
                                        std::size_t n_time, std::size_t n_freq,
                                        std::size_t num_beams, std::size_t max_beams_stride,
                                        cudaStream_t stream = 0,
                                        const std::uint8_t* d_rfi_mask = nullptr,
                                        std::size_t chunk_size = 256);

/**
 * @brief Evaluate sub-frame multi-beam peak-to-sidelobe ratio, SPOTLIGHT confidence C, and
 *        explicit off-source veto-beam ratio (multi-format).
 */
void launch_transient_subframe_coincidence_formatted(
    const void* d_voltages, TransientSubframeMetrics* d_out, std::size_t n_time,
    std::size_t n_freq, std::size_t num_beams, std::size_t max_beams_stride,
    std::size_t chunk_samples = 256, cudaStream_t stream = 0,
    const std::uint8_t* d_rfi_mask = nullptr, std::size_t rfi_chunk_size = 256,
    float* d_scratch_chunk_power = nullptr,
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64, float input_scale = 1.0f,
    std::uint64_t veto_beam_mask = 0ULL);

/**
 * @brief Legacy float2 overload for sub-frame multi-beam coincidence kernel.
 */
void launch_transient_subframe_coincidence(
    const float2* d_voltages, TransientSubframeMetrics* d_out, std::size_t n_time,
    std::size_t n_freq, std::size_t num_beams, std::size_t max_beams_stride,
    std::size_t chunk_samples = 256, cudaStream_t stream = 0,
    const std::uint8_t* d_rfi_mask = nullptr, std::size_t rfi_chunk_size = 256,
    float* d_scratch_chunk_power = nullptr);

/**
 * @brief Host evaluation of the combined detection logic over channel metrics.
 */
inline TransientFrameMetrics evaluate_transient_decision(
    const float2* h_metrics, std::size_t n_freq, const TransientTriggerConfig& config,
    uint32_t frame_id, uint64_t timestamp_ns,
    const TransientSubframeMetrics* subframe = nullptr) {

    TransientFrameMetrics out;
    out.frame_id = frame_id;
    out.timestamp_ns = timestamp_ns;

    if (!config.enabled || n_freq == 0) {
        return out;
    }

    uint32_t flagged = 0;
    double sum_sk = 0.0;
    double sum_r01 = 0.0;
    double sum_flagged_r01 = 0.0;

    std::vector<float> sk_values(n_freq);
    float min_sk = 1e9f;
    float max_sk = -1e9f;

    for (std::size_t f = 0; f < n_freq; ++f) {
        const float sk = h_metrics[f].x;
        const float r01 = h_metrics[f].y;

        sk_values[f] = sk;
        if (sk < min_sk)
            min_sk = sk;
        if (sk > max_sk)
            max_sk = sk;

        sum_sk += static_cast<double>(sk);
        sum_r01 += static_cast<double>(r01);

        if (std::abs(sk - 1.0f) > config.sk_threshold) {
            flagged++;
            sum_flagged_r01 += static_cast<double>(r01);
        }
    }

    std::size_t mid = n_freq / 2;
    std::nth_element(sk_values.begin(), sk_values.begin() + mid, sk_values.end());

    out.flagged_channels = flagged;
    out.mean_sk = static_cast<float>(sum_sk / static_cast<double>(n_freq));
    out.min_sk = min_sk;
    out.max_sk = max_sk;
    out.median_sk = sk_values[mid];
    out.mean_r01 = static_cast<float>(flagged > 0 ? (sum_flagged_r01 / static_cast<double>(flagged))
                                                  : (sum_r01 / static_cast<double>(n_freq)));

    const bool sk_condition = (flagged >= config.min_flagged_channels);
    const bool rfi_condition = (out.mean_r01 < config.rfi_threshold);

    bool multibeam_ok = true;
    if (subframe != nullptr && config.enable_multibeam_veto && subframe->valid_chunks > 0) {
        out.max_sidelobe_confidence = subframe->max_sidelobe_confidence;
        out.sidelobe_ratio = subframe->min_sidelobe_ratio;
        out.veto_excess_ratio = subframe->veto_excess_ratio;
        out.peak_beam_id = subframe->peak_beam_id;
        const bool has_explicit_veto = !config.veto_beam_ids.empty();
        if (has_explicit_veto) {
            multibeam_ok = (subframe->veto_excess_ratio <= config.max_veto_beam_ratio)
                           && (subframe->max_sidelobe_confidence >= config.min_sidelobe_confidence);
        } else {
            multibeam_ok = (subframe->min_sidelobe_ratio <= config.max_sidelobe_ratio)
                           && (subframe->max_sidelobe_confidence >= config.min_sidelobe_confidence);
        }
    }

    out.trigger_fired = sk_condition && rfi_condition && multibeam_ok;
    return out;
}

} // namespace kotekan

#endif // CUDA_TRANSIENT_TRIGGER_HPP
