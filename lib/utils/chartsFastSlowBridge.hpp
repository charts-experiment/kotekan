#ifndef CHARTS_FAST_SLOW_BRIDGE_HPP
#define CHARTS_FAST_SLOW_BRIDGE_HPP

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace kotekan {
namespace charts_fast_slow {

/**
 * @struct SpatialFilterSnapshot
 * @brief Immutable snapshot of Stage 4 KLT + Protected Subspace operators published by the
 *        online async Slow Path for lock-free consumption by the Fast Path beam tracker.
 *
 * Layout of operators_re_im: [num_freq][num_elements][num_elements][2] (interleaved Re, Im),
 * row-major Hermitian operator K(f) in calibrated voltage space. Inactive channels are zeroed.
 */
struct SpatialFilterSnapshot {
    std::uint64_t generation = 0;
    int num_freq = 0;
    int num_elements = 0;
    float max_wng_linear = 4.0f;
    std::vector<float> operators_re_im;
    std::vector<std::uint8_t> channel_active;
    std::vector<std::uint8_t> channel_nulled_modes;
    std::vector<float> channel_eig_ratio;
    // Gains provenance loaded by chartsKltSpatialFilter at startup, published so the
    // beam tracker can detect gains mismatches that would degrade KLT nulls.
    std::string gains_file;
    bool conjugate_gains = false;
    int gains_first_channel = 0;
    bool gains_loaded = false;
};

/**
 * @struct TrackedBeamDirection
 * @brief Active beam direction cosine published by Stage 5 so Stage 4 can protect tracked targets.
 */
struct TrackedBeamDirection {
    float l = 0.0f;
    float m = 0.0f;
    float n = 1.0f;
    bool calibrated = true;
};

/**
 * @struct TrackedBeamsSnapshot
 * @brief Snapshot of live tracked beam directions published by Stage 5.
 */
struct TrackedBeamsSnapshot {
    std::uint64_t generation = 0;
    std::vector<TrackedBeamDirection> beams;
};

/**
 * @struct AntennaMaskSnapshot
 * @brief Snapshot of live active antenna mask published by Stage 1 / Stage 5.
 */
struct AntennaMaskSnapshot {
    std::uint64_t generation = 0;
    std::vector<std::uint8_t> mask;
};

/**
 * @struct SpatialManagedSnapshot
 * @brief Per-channel bitmap of Stage 4 spatial-filter-managed channels (e.g. persistent GEO/MUOS)
 *        published by the Slow Path so Stage 2 excludes them from static-notch / freq-MAD blanking.
 */
struct SpatialManagedSnapshot {
    std::uint64_t generation = 0;
    int num_freq = 0;
    std::vector<std::uint8_t> managed_channels;
};

/**
 * @struct RfiSummarySnapshot
 * @brief Lightweight per-frame Stage 2 RFI flagging summary published on the host
 *        after GPU execution finishes, for consumption by Stage 7 traceability logging.
 */
struct RfiSummarySnapshot {
    std::uint64_t generation = 0;
    std::uint64_t frame_id = 0;
    double freq_start_hz = 0.0;
    int num_freq = 0;
    float overall_flagged_fraction = 0.0f;
    int flagged_channels = 0;
    std::vector<float> channel_flagged_fraction;
};

/**
 * @struct BeamWeightNormsSnapshot
 * @brief Per-(beam, freq) beamformer weight L2 norms ||w_b(f)||_2 computed on the host
 *        when Stage 5 regenerates weights (zero extra GPU/D2H cost).
 *
 * Layout of weight_norms: [num_beams][num_freq] row-major float.
 */
struct BeamWeightNormsSnapshot {
    std::uint64_t generation = 0;
    std::uint64_t gains_generation = 0;
    std::uint64_t spatial_filter_generation = 0;
    int num_beams = 0;
    int num_freq = 0;
    std::vector<float> weight_norms;
};

/**
 * @brief Compute L2 weight norm ||w_b(f)||_2 for one (beam, freq) channel, matching
 *        generate_steering_weights_tapered_kernel and apply_klt_spatial_filter_weights_kernel.
 */
float compute_beam_channel_weight_norm(const std::array<float, 3>& dir, double wavenumber,
                                       const float* ant_pos_xyz, const float* norm_taper,
                                       const float* cal_gains_re_im, const float* klt_op_re_im,
                                       float max_wng_linear, std::size_t num_elements);

/**
 * @class FastSlowBridge
 * @brief Process-wide lock-free-on-Fast-Path bridge connecting Stages 1, 2, 4, 5, and 7 without
 *        any CUDA header dependencies so CPU-only stages and CUDA commands share state cleanly.
 */
class FastSlowBridge {
public:
    static FastSlowBridge& instance();

    // --- Stage 4 -> Stage 5: Spatial Filter Operators ---
    void publish_spatial_filter(const std::string& rest_prefix, double freq_start_hz,
                                int num_local_freq,
                                std::shared_ptr<const SpatialFilterSnapshot> snapshot);
    std::uint64_t latest_spatial_filter_generation(const std::string& rest_prefix,
                                                   double freq_start_hz,
                                                   int num_local_freq) const;
    std::shared_ptr<const SpatialFilterSnapshot>
    get_spatial_filter(const std::string& rest_prefix, double freq_start_hz,
                       int num_local_freq) const;

    // --- Stage 5 -> Stage 4: Live Tracked Beam Directions ---
    void publish_tracked_beams(const std::string& rest_prefix,
                               std::vector<TrackedBeamDirection> beams);
    std::uint64_t latest_tracked_beams_generation(const std::string& rest_prefix) const;
    std::shared_ptr<const TrackedBeamsSnapshot>
    get_tracked_beams(const std::string& rest_prefix) const;

    // --- Stage 1 / Stage 5 -> Stage 4: Live Antenna Mask ---
    void publish_antenna_mask(const std::string& scope_key, std::vector<std::uint8_t> mask);
    std::uint64_t latest_antenna_mask_generation(const std::string& scope_key) const;
    std::shared_ptr<const AntennaMaskSnapshot>
    get_antenna_mask(const std::string& scope_key) const;

    // --- Stage 4 -> Stage 2: Spatial-Filter-Managed Channel Bitmap ---
    void publish_spatial_managed_channels(double freq_start_hz, int num_local_freq,
                                          std::vector<std::uint8_t> managed_channels);
    std::uint64_t latest_spatial_managed_generation(double freq_start_hz,
                                                    int num_local_freq) const;
    std::shared_ptr<const SpatialManagedSnapshot>
    get_spatial_managed_channels(double freq_start_hz, int num_local_freq) const;

    // --- Stage 2 -> Stage 7: Per-Frame RFI Summary ---
    void publish_rfi_summary(double freq_start_hz, int num_local_freq,
                             std::shared_ptr<const RfiSummarySnapshot> snapshot);
    std::shared_ptr<const RfiSummarySnapshot> get_rfi_summary(double freq_start_hz,
                                                              int num_local_freq) const;

    // --- Stage 5 -> Stage 7: Per-(Beam, Freq) Weight Norms ---
    void publish_beam_weight_norms(const std::string& rest_prefix, double freq_start_hz,
                                   int num_local_freq,
                                   std::shared_ptr<const BeamWeightNormsSnapshot> snapshot);
    std::shared_ptr<const BeamWeightNormsSnapshot>
    get_beam_weight_norms(const std::string& rest_prefix, double freq_start_hz,
                          int num_local_freq) const;

private:
    FastSlowBridge() = default;

    struct SpatialFilterSlot {
        std::string rest_prefix;
        double freq_start_hz = 0.0;
        int num_local_freq = 0;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const SpatialFilterSnapshot> snapshot;
    };

    struct TrackedBeamsSlot {
        std::string rest_prefix;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const TrackedBeamsSnapshot> snapshot;
    };

    struct AntennaMaskSlot {
        std::string scope_key;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const AntennaMaskSnapshot> snapshot;
    };

    struct SpatialManagedSlot {
        double freq_start_hz = 0.0;
        int num_local_freq = 0;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const SpatialManagedSnapshot> snapshot;
    };

    struct RfiSummarySlot {
        double freq_start_hz = 0.0;
        int num_local_freq = 0;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const RfiSummarySnapshot> snapshot;
    };

    struct BeamWeightNormsSlot {
        std::string rest_prefix;
        double freq_start_hz = 0.0;
        int num_local_freq = 0;
        std::atomic<std::uint64_t> generation{0};
        std::shared_ptr<const BeamWeightNormsSnapshot> snapshot;
    };

    SpatialFilterSlot* find_or_create_spatial_slot(const std::string& rest_prefix,
                                                   double freq_start_hz, int num_local_freq);
    const SpatialFilterSlot* find_spatial_slot(const std::string& rest_prefix, double freq_start_hz,
                                               int num_local_freq) const;

    TrackedBeamsSlot* find_or_create_beams_slot(const std::string& rest_prefix);
    const TrackedBeamsSlot* find_beams_slot(const std::string& rest_prefix) const;

    AntennaMaskSlot* find_or_create_mask_slot(const std::string& scope_key);
    const AntennaMaskSlot* find_mask_slot(const std::string& scope_key) const;

    SpatialManagedSlot* find_or_create_managed_slot(double freq_start_hz, int num_local_freq);
    const SpatialManagedSlot* find_managed_slot(double freq_start_hz, int num_local_freq) const;

    RfiSummarySlot* find_or_create_rfi_slot(double freq_start_hz, int num_local_freq);
    const RfiSummarySlot* find_rfi_slot(double freq_start_hz, int num_local_freq) const;

    BeamWeightNormsSlot* find_or_create_weight_norms_slot(const std::string& rest_prefix,
                                                          double freq_start_hz, int num_local_freq);
    const BeamWeightNormsSlot* find_weight_norms_slot(const std::string& rest_prefix,
                                                      double freq_start_hz,
                                                      int num_local_freq) const;

    mutable std::mutex _registry_mutex;
    std::vector<std::unique_ptr<SpatialFilterSlot>> _spatial_slots;
    std::vector<std::unique_ptr<TrackedBeamsSlot>> _beams_slots;
    std::vector<std::unique_ptr<AntennaMaskSlot>> _mask_slots;
    std::vector<std::unique_ptr<SpatialManagedSlot>> _managed_slots;
    std::vector<std::unique_ptr<RfiSummarySlot>> _rfi_slots;
    std::vector<std::unique_ptr<BeamWeightNormsSlot>> _weight_norms_slots;
};

} // namespace charts_fast_slow
} // namespace kotekan

#endif // CHARTS_FAST_SLOW_BRIDGE_HPP
