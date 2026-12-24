#ifndef CHARTS_KLT_SPATIAL_FILTER_STAGE_HPP
#define CHARTS_KLT_SPATIAL_FILTER_STAGE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsFastSlowBridge.hpp"
#include "chartsKltSpatialFilter.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

/**
 * @class chartsKltSpatialFilter
 * @brief Online Async Slow Path Kotekan stage (Stage 4) implementing Karhunen-Loeve Transform
 *        (KLT, Andrew et al. 2026) + QR Protected Subspace Projection (Smallwood et al. 2026).
 *
 * Consumes int32 Astron correlation frames (and optional per-channel valid sample counts) from
 * the GPU Fast Path, accumulates multi-second sample covariances without blocking the Fast Path,
 * selectively computes Hermitian spatial-filter operators K(f) on RFI-dominated channels while
 * protecting the Sun and live tracked beams, and publishes updates lock-free via FastSlowBridge.
 */
class chartsKltSpatialFilter : public kotekan::Stage {
public:
    chartsKltSpatialFilter(kotekan::Config& config, const std::string& unique_name,
                           kotekan::bufferContainer& buffer_container);
    ~chartsKltSpatialFilter() override;
    void main_thread() override;

    struct StatusSnapshot {
        double freq_start_hz = 0.0;
        double delta_freq_hz = 0.0;
        int num_local_freq = 0;
        std::uint64_t update_count = 0;
        double last_solve_ms = 0.0;
        charts_klt::KltDiagnostics diag;
        std::vector<std::uint8_t> channel_active;
        std::vector<std::uint8_t> channel_nulled_modes;
        std::vector<float> channel_eig_ratio;
    };

    StatusSnapshot get_status_snapshot() const;
    std::string get_tracker_rest_prefix() const {
        return _tracker_rest_prefix;
    }

private:
    Buffer* in_buf = nullptr;
    Buffer* valid_counts_buf = nullptr;

    int _num_elements = 64;
    int _num_local_freq = 336;
    int _block_size = 2;
    int _samples_per_frame = 15360;
    int _integration_frames = 40;
    int _update_period_frames = 40;
    double _freq_start_hz = 300.0e6;
    double _delta_freq_hz = 300.0e3;
    std::string _antenna_order = "descending";
    std::string _tracker_rest_prefix = "/direct_tracker";
    bool _auto_manage_rfi_channels = true;

    std::vector<std::uint8_t> _base_active_mask;
    std::unique_ptr<charts_klt::KltSpatialFilterEngine> _engine;

    // Gains provenance loaded at startup, published via SpatialFilterSnapshot so the
    // beam tracker can detect gains mismatches that would degrade KLT nulls.
    std::string _klt_gains_file;
    bool _klt_conjugate_gains = false;
    int _klt_gains_first_channel = 0;
    bool _klt_gains_loaded = false;

    mutable std::mutex _status_mutex;
    StatusSnapshot _status;

    struct SharedConfig {
        bool enabled = true;
        charts_klt::SpatialFilterMode mode = charts_klt::SpatialFilterMode::KLT_PROTECTED;
        bool hard_null_rfi_modes = true;
        double rfi_eigenvalue_ratio_threshold = 10.0;
        double mode_eigenvalue_ratio_threshold = 6.0;
        int max_null_modes = 4;
        double diagonal_loading = 0.05;
        double max_wng_db = 6.0;
        bool protect_sun = true;
        bool protect_tracked_beams = true;
        bool auto_manage_rfi_channels = true;
        std::uint64_t generation = 1;
    };

    static std::mutex _global_mutex;
    static SharedConfig _shared_cfg;
    static std::vector<chartsKltSpatialFilter*> _instances;
    static bool _endpoints_registered;
};

#endif // CHARTS_KLT_SPATIAL_FILTER_STAGE_HPP
