#ifndef CUDA_RFI_MITIGATION_HPP
#define CUDA_RFI_MITIGATION_HPP

#include "DataType.hpp"
#include "chartsConstants.hpp"
#include "cudaDirectBeamTracker.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <utility>
#include <vector>

namespace kotekan {

constexpr std::size_t MAX_RFI_ANTENNAS = MAX_DIRECT_ANTENNAS;

/**
 * @enum RfiFlagReason
 * @brief Bitmask flags classifying why a (time_chunk, freq_channel) cell was flagged.
 *
 * Grounded in Mena-Parra et al. (2018) 4+4 bit quantization bias theory, Buch et al. (2025),
 * Ravi (2026) DSA-110 single-pass autocorrelation pipeline, and CHARTS F-Engine specs:
 * 15-level mid-tread quantizer with symmetric [-7, +7] saturation.
 */
enum RfiFlagReason : std::uint8_t {
    RFI_CLEAN = 0,
    RFI_SK_IMPULSIVE = 1 << 0,    ///< Spectral Kurtosis above upper Gaussian threshold
    RFI_SK_CW_TONE = 1 << 1,      ///< Spectral Kurtosis below lower Gaussian threshold (CW lock)
    RFI_TIME_BURST = 1 << 2,      ///< Temporal chunk power spike relative to frame/EMA median
    RFI_FREQ_MAD = 1 << 3,        ///< Narrowband frequency power outlier relative to sliding passband
    RFI_STATIC_NOTCH = 1 << 4,    ///< Inside a configured static notch band
    RFI_SATURATION_CLIP = 1 << 5, ///< Excessive fraction of samples saturated at [-7, +7] limits
    RFI_MORPHOLOGY_SIR = 1 << 6,  ///< Flagged by Scale-Invariant Rank / morphological burst expansion
    RFI_FREQ_SHOULDER = 1 << 7    ///< Flagged by conditional frequency-shoulder dilation around RFI
};

/**
 * @enum RfiExtendedFlagReason
 * @brief Upper telemetry bits in RfiChannelStats::flag_bits (bits 8..15).
 */
enum RfiExtendedFlagReason : std::uint32_t {
    RFI_EXT_MULTIDEPTH_SK = 1u << 8,   ///< Ravi (2026) multi-depth array-autocorrelation SK
    RFI_EXT_ARRAY_BURST = 1u << 9,     ///< Ravi (2026) FRB-guarded broadband array-burst EMA
    RFI_EXT_PERSISTENCE_LOCK = 1u << 10, ///< Ravi (2026) anti-blinking persistence hysteresis lock
    RFI_EXT_SPATIAL_MANAGED = 1u << 11,  ///< Stage 2 -> Stage 4 spatial-filter-managed channel
    RFI_EXT_NOISE_REPLACED = 1u << 12    ///< Buch et al. (2025) independent thermal noise excision
};

enum class RfiExcisionMode : int {
    ZERO_BLANK = 0,   ///< Ravi (2026) DSA-110 zero-blanking ahead of correlation/beamforming
    NOISE_REPLACE = 1 ///< Buch et al. (2025) per-antenna independent Gaussian noise replacement
};

inline RfiExcisionMode parse_rfi_excision_mode(const std::string& s) {
    if (s == "noise_replace" || s == "noise" || s == "gaussian_noise") {
        return RfiExcisionMode::NOISE_REPLACE;
    }
    return RfiExcisionMode::ZERO_BLANK;
}

inline const char* rfi_excision_mode_to_string(RfiExcisionMode m) {
    return (m == RfiExcisionMode::NOISE_REPLACE) ? "noise_replace" : "zero_blank";
}

/**
 * @struct RfiChannelStats
 * @brief Per-channel RFI summary populated on the GPU for each frame (24 bytes, alignas(8)).
 */
struct alignas(8) RfiChannelStats {
    float mean_power = 0.0f;             ///< Mean sample power across active antennas and time
    float mean_sk = 1.0f;                ///< Mean scale-invariant Spectral Kurtosis across chunks
    float max_sk = 1.0f;                 ///< Max chunk Spectral Kurtosis in frame
    float freq_mad_z = 0.0f;             ///< Robust Z-score against local sliding frequency window
    float flagged_chunk_fraction = 0.0f; ///< Fraction of time chunks [0..1] flagged in this frame
    std::uint32_t flag_bits = 0;         ///< Bitwise OR of RfiFlagReason & RfiExtendedFlagReason
};

/**
 * @struct RfiPersistentState
 * @brief Optional device pointers holding cross-frame EMA, array-burst baseline, and
 *        persistence-lock hysteresis state. All fields nullable for stateless unit tests.
 */
struct RfiPersistentState {
    float* d_ema_power = nullptr;
    float* d_ema_mad = nullptr;
    float* d_array_burst_ema_mean = nullptr;
    float* d_array_burst_ema_mad = nullptr;
    std::uint16_t* d_persist_hit_count = nullptr;
    std::uint16_t* d_persist_hold_rem = nullptr;
    std::uint8_t* d_persist_reason = nullptr;
};

/**
 * @struct RfiMitigationConfig
 * @brief Runtime-configurable thresholds and parameters for real-time GPU RFI mitigation.
 */
struct RfiMitigationConfig {
    bool enabled = true;
    bool blank_voltages_enabled = true;
    bool publish_rfi_mask_when_unblanked = false; ///< Publish d_out_mask even when Pass 3 is off
    RfiExcisionMode excision_mode = RfiExcisionMode::ZERO_BLANK;

    std::size_t time_chunk_size = 256; ///< Samples per SK time chunk (256 samples = 853 us)
    std::size_t sample_stride = 1;     ///< Time subsampling stride inside each chunk (1 = exact)

    bool enable_sk_check = true;
    float sk_sigma_threshold = 4.5f; ///< Number of SK std-devs (bounded by empirical temporal MAD)

    // Ravi (2026) Section 4.2-4.3 multi-depth array-autocorrelation SK (depths 1, 4, 16, frame)
    bool enable_multidepth_sk = true;
    float multidepth_sk_sigma_threshold = 5.0f; ///< Base rho_0 before trials correction

    bool enable_time_burst_check = true;
    float burst_sigma_threshold = 5.0f; ///< Temporal chunk MAD Z-score threshold within a channel

    // Ravi (2026) Section 4.3.1-4.3.2 FRB-guarded broadband array-burst EMA detector (~30 s)
    bool enable_array_burst_detector = true;
    float array_burst_sigma_threshold = 5.0f;
    float array_burst_min_occupancy = 0.90f; ///< >= 90% coarse channels elevated (protects FRBs)
    float array_burst_ema_alpha = 0.0017f;   ///< ~30 s EMA at 51.2 ms frame cadence

    bool enable_freq_mad_check = true;
    int freq_window_half_width = 8;   ///< Sliding window half-width (8 -> 17-channel = 5.1 MHz window)
    float mad_sigma_threshold = 6.0f; ///< Local passband MAD Z-score threshold

    bool enable_saturation_check = true;         ///< Check for quantizer +-7 saturation fraction
    float saturation_fraction_threshold = 0.02f; ///< Fraction of samples saturated at +-7 (2%)

    bool enable_morphology_sir = true;      ///< Morphological dilation to cover pulse edges & skirts
    bool enable_freq_shoulder_check = true; ///< Conditional frequency-shoulder dilation around RFI
    int freq_shoulder_half_width = 2;       ///< Neighbor frequency radius (channels) for shoulder checks
    float shoulder_sigma_threshold = 2.5f;  ///< Elevation Z-score required to flag a neighbor shoulder
    int edge_channels_to_ignore = 0;        ///< Exclude PFB roll-off channels from passband baseline

    bool enable_persistent_ema = true;      ///< Track slow cross-frame temporal median baseline (EMA)
    bool enable_ema_freq_prewhite = true;   ///< Pre-whiten stationary passband ripple via EMA
    float ema_alpha = 0.02f;                ///< EMA update factor per clean frame

    // Ravi (2026) Section 4.3.1-4.3.2 anti-blinking persistence lock hysteresis
    bool enable_persistence_lock = true;
    std::uint16_t persistence_trigger_frames = 3;
    std::uint16_t persistence_hold_frames = 5;
    float persistence_trigger_fraction = 0.50f;

    /// Optional static frequency notch intervals [start_mhz, end_mhz]
    std::vector<std::pair<double, double>> static_notch_bands_mhz;

    /// Stage 2 -> Stage 4 spatial-filter-managed bands [start_mhz, end_mhz] (excluded from static
    /// notch / persistent freq-MAD / CW-tone blanking so Stage 4 can null them spatially)
    std::vector<std::pair<double, double>> spatial_managed_bands_mhz;
    bool accept_dynamic_spatial_managed = true;
};

/**
 * @brief Pass 1 (v2): Coalesced per-(chunk, freq) scale-invariant Spectral Kurtosis, mean power,
 *        saturation fraction, and Ravi (2026) array-autocorrelation moments (S1_arr, S2_arr, N_eff).
 */
void launch_inspect_rfi_chunks_v2(
    const int4x2_t* __restrict__ d_voltages, const int* __restrict__ d_active_antennas,
    int num_active_antennas, float* __restrict__ d_chunk_power, float* __restrict__ d_chunk_sk,
    float* __restrict__ d_chunk_sat_fraction, float* __restrict__ d_chunk_arr_s1,
    float* __restrict__ d_chunk_arr_s2, float* __restrict__ d_chunk_neff, std::size_t n_time,
    std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size, std::size_t sample_stride,
    cudaStream_t stream, DirectInputFormat input_format);

/**
 * @brief Pass 1 (legacy-compatible): delegates to launch_inspect_rfi_chunks_v2.
 */
inline void launch_inspect_rfi_chunks(const int4x2_t* __restrict__ d_voltages,
                                      const int* __restrict__ d_active_antennas,
                                      int num_active_antennas, float* __restrict__ d_chunk_power,
                                      float* __restrict__ d_chunk_sk,
                                      float* __restrict__ d_chunk_sat_fraction, std::size_t n_time,
                                      std::size_t n_freq, std::size_t n_elem,
                                      std::size_t chunk_size, std::size_t sample_stride,
                                      cudaStream_t stream, bool is_swapped_withoffset = false) {
    const DirectInputFormat fmt = is_swapped_withoffset
                                      ? DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET
                                      : DirectInputFormat::INT4X2;
    launch_inspect_rfi_chunks_v2(d_voltages, d_active_antennas, num_active_antennas, d_chunk_power,
                                 d_chunk_sk, d_chunk_sat_fraction, nullptr, nullptr, nullptr,
                                 n_time, n_freq, n_elem, chunk_size, sample_stride, stream, fmt);
}

inline void launch_inspect_rfi_chunks(const int4x2_t* __restrict__ d_voltages,
                                      const int* __restrict__ d_active_antennas,
                                      int num_active_antennas, float* __restrict__ d_chunk_power,
                                      float* __restrict__ d_chunk_sk, std::size_t n_time,
                                      std::size_t n_freq, std::size_t n_elem,
                                      std::size_t chunk_size, std::size_t sample_stride,
                                      cudaStream_t stream, bool is_swapped_withoffset = false) {
    launch_inspect_rfi_chunks(d_voltages, d_active_antennas, num_active_antennas, d_chunk_power,
                              d_chunk_sk, nullptr, n_time, n_freq, n_elem, chunk_size,
                              sample_stride, stream, is_swapped_withoffset);
}

/**
 * @brief Pass 2 (v2): Literature-backed evaluation including multi-depth array SK, FRB-guarded
 *        array-burst EMA, persistence lock hysteresis, Stage 2->4 spatial-managed handoff, and
 *        per-channel valid sample count computation for unbiased Stage 3 correlation normalization.
 */
void launch_evaluate_rfi_flags_v2(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    const float* __restrict__ d_chunk_sat_fraction, const float* __restrict__ d_chunk_arr_s1,
    const float* __restrict__ d_chunk_arr_s2, const float* __restrict__ d_chunk_neff,
    const std::uint8_t* __restrict__ d_static_notch,
    const std::uint8_t* __restrict__ d_spatial_managed, const float* __restrict__ d_channel_gains,
    std::uint8_t* __restrict__ d_chunk_rfi_mask, RfiChannelStats* __restrict__ d_channel_stats,
    std::uint32_t* __restrict__ d_valid_sample_counts, std::size_t n_time, std::size_t chunk_size,
    std::size_t n_chunks, std::size_t n_freq, int num_active_antennas,
    std::size_t eff_samples_per_chunk, const RfiMitigationConfig& cfg, cudaStream_t stream,
    const std::uint8_t* __restrict__ d_exempt_channels = nullptr,
    RfiPersistentState state = RfiPersistentState{});

/**
 * @brief Pass 2 (legacy-compatible): delegates to launch_evaluate_rfi_flags_v2.
 */
inline void launch_evaluate_rfi_flags(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    const float* __restrict__ d_chunk_sat_fraction, const std::uint8_t* __restrict__ d_static_notch,
    const float* __restrict__ d_channel_gains, std::uint8_t* __restrict__ d_chunk_rfi_mask,
    RfiChannelStats* __restrict__ d_channel_stats, std::size_t n_chunks, std::size_t n_freq,
    int num_active_antennas, std::size_t eff_samples_per_chunk, const RfiMitigationConfig& cfg,
    cudaStream_t stream, const std::uint8_t* __restrict__ d_exempt_channels = nullptr,
    float* __restrict__ d_ema_power = nullptr, float* __restrict__ d_ema_mad = nullptr) {
    RfiPersistentState st;
    st.d_ema_power = d_ema_power;
    st.d_ema_mad = d_ema_mad;
    launch_evaluate_rfi_flags_v2(d_chunk_power, d_chunk_sk, d_chunk_sat_fraction, nullptr, nullptr,
                                 nullptr, d_static_notch, nullptr, d_channel_gains,
                                 d_chunk_rfi_mask, d_channel_stats, nullptr,
                                 n_chunks * cfg.time_chunk_size, cfg.time_chunk_size, n_chunks,
                                 n_freq, num_active_antennas, eff_samples_per_chunk, cfg, stream,
                                 d_exempt_channels, st);
}

inline void launch_evaluate_rfi_flags(const float* __restrict__ d_chunk_power,
                                      const float* __restrict__ d_chunk_sk,
                                      const std::uint8_t* __restrict__ d_static_notch,
                                      std::uint8_t* __restrict__ d_chunk_rfi_mask,
                                      RfiChannelStats* __restrict__ d_channel_stats,
                                      std::size_t n_chunks, std::size_t n_freq,
                                      int num_active_antennas, std::size_t eff_samples_per_chunk,
                                      const RfiMitigationConfig& cfg, cudaStream_t stream) {
    launch_evaluate_rfi_flags(d_chunk_power, d_chunk_sk, nullptr, d_static_notch, nullptr,
                              d_chunk_rfi_mask, d_channel_stats, n_chunks, n_freq,
                              num_active_antennas, eff_samples_per_chunk, cfg, stream, nullptr);
}

/**
 * @brief Pass 3: Coalesced in-place voltage excision (zero-blanking or per-antenna independent
 *        Gaussian thermal noise replacement) of flagged (chunk, freq) cells.
 */
void launch_excise_rfi_chunks(int4x2_t* __restrict__ d_voltages,
                              const std::uint8_t* __restrict__ d_chunk_rfi_mask,
                              const float* __restrict__ d_ema_power,
                              const float* __restrict__ d_chunk_power, std::size_t n_time,
                              std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size,
                              RfiExcisionMode mode, DirectInputFormat input_format,
                              std::uint64_t frame_seed, cudaStream_t stream);

/**
 * @brief Pass 3 (legacy-compatible): vectorized zero-blanking of flagged (chunk, freq) cells.
 */
inline void launch_blank_rfi_chunks(int4x2_t* __restrict__ d_voltages,
                                    const std::uint8_t* __restrict__ d_chunk_rfi_mask,
                                    std::size_t n_time, std::size_t n_freq, std::size_t n_elem,
                                    std::size_t chunk_size, cudaStream_t stream,
                                    bool is_swapped_withoffset = false) {
    const DirectInputFormat fmt = is_swapped_withoffset
                                      ? DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET
                                      : DirectInputFormat::INT4X2;
    launch_excise_rfi_chunks(d_voltages, d_chunk_rfi_mask, nullptr, nullptr, n_time, n_freq, n_elem,
                             chunk_size, RfiExcisionMode::ZERO_BLANK, fmt, 0ULL, stream);
}

} // namespace kotekan

#endif // CUDA_RFI_MITIGATION_HPP
