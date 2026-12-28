#ifndef CHARTS_PROMETHEUS_METRICS_HPP
#define CHARTS_PROMETHEUS_METRICS_HPP

#include "chartsConstants.hpp"
#include "cudaAntennaMask.hpp"
#include "cudaDirectBeamTracker.hpp"
#include "prometheusMetrics.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

namespace kotekan {
namespace charts_prom {

/// Tracking state enum emitted on `kotekan_direct_tracker_beam_tracking_state`.
enum class BeamTrackingState : int {
    IDLE = 0,
    CELESTIAL = 1,
    BELOW_HORIZON = 2,
    STATIONARY_LM = 3,
    TLE_LEO = 4,
};

/// Compute signed celestial elevation angle (degrees) for (RA, Dec) at LST and site latitude.
inline double compute_celestial_elevation_deg(double ra_deg, double dec_deg, double lst_hours,
                                              double lat_deg) {
    constexpr double DEG_TO_RAD = M_PI / 180.0;
    constexpr double RAD_TO_DEG = 180.0 / M_PI;
    constexpr double HOURS_TO_RAD = M_PI / 12.0;

    const double ha_rad = lst_hours * HOURS_TO_RAD - ra_deg * DEG_TO_RAD;
    const double dec_rad = dec_deg * DEG_TO_RAD;
    const double lat_rad = lat_deg * DEG_TO_RAD;

    const double sin_alt = std::clamp(
        std::sin(lat_rad) * std::sin(dec_rad)
            + std::cos(lat_rad) * std::cos(dec_rad) * std::cos(ha_rad),
        -1.0, 1.0);
    return std::asin(sin_alt) * RAD_TO_DEG;
}

/// Compute astronomical azimuth (degrees, 0=North, 90=East, 180=South, 270=West) for (RA, Dec)
/// at LST and site latitude, matching `compute_celestial_direction` ENU axes (l=East, m=North).
inline double compute_celestial_azimuth_deg(double ra_deg, double dec_deg, double lst_hours,
                                            double lat_deg) {
    constexpr double DEG_TO_RAD = M_PI / 180.0;
    constexpr double RAD_TO_DEG = 180.0 / M_PI;
    constexpr double HOURS_TO_RAD = M_PI / 12.0;

    const double ha_rad = lst_hours * HOURS_TO_RAD - ra_deg * DEG_TO_RAD;
    const double dec_rad = dec_deg * DEG_TO_RAD;
    const double lat_rad = lat_deg * DEG_TO_RAD;

    const double east = -std::cos(dec_rad) * std::sin(ha_rad);
    const double north = std::cos(lat_rad) * std::sin(dec_rad)
                         - std::sin(lat_rad) * std::cos(dec_rad) * std::cos(ha_rad);
    const double az = std::fmod(std::atan2(east, north) * RAD_TO_DEG + 360.0, 360.0);
    return (az >= 360.0) ? 0.0 : az;
}

/// Resolve canonical 0-based CHARTS subband index from start frequency and channel span.
inline int resolve_subband_index(double freq_start_hz, int32_t num_local_freq,
                                 double freq_step_hz) {
    const double span_hz =
        (num_local_freq > 0 && freq_step_hz > 0.0)
            ? (static_cast<double>(num_local_freq) * freq_step_hz)
            : (charts::constants::subband1_freq_start_hz
               - charts::constants::subband0_freq_start_hz);
    if (span_hz <= 0.0) {
        return 0;
    }
    const double rel = (freq_start_hz - charts::constants::subband0_freq_start_hz) / span_hz;
    return std::max<int>(0, static_cast<int>(std::lround(rel)));
}

/// Monotonic wall-clock check returning true at most once per `interval_ms`.
inline bool should_refresh_now(std::atomic<std::int64_t>& last_refresh_ms,
                               std::int64_t interval_ms = 1000) {
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    std::int64_t prev = last_refresh_ms.load(std::memory_order_relaxed);
    if (prev != 0 && (now_ms - prev) < interval_ms) {
        return false;
    }
    return last_refresh_ms.compare_exchange_strong(prev, now_ms, std::memory_order_acq_rel);
}

/**
 * @brief Process-wide canonical Prometheus metric handles for `cudaDirectBeamTrackerCommand`.
 *
 * Registered strictly once under `stage_name="/direct_tracker"` so multiple `gpu_buffer_depth`
 * instances and multi-shard GPUs (`/gpu/gpu_0`, `/gpu/gpu_1`) never collide on registration or
 * emit duplicate `# TYPE` headers in `kotekan::prometheus::Metrics::serialize()`.
 */
struct DirectTrackerPromMetrics {
    kotekan::prometheus::Gauge& active_antennas;
    kotekan::prometheus::Gauge& masked_antennas;
    kotekan::prometheus::Gauge& active_beams;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_tracking_state;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_ra_degrees;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_dec_degrees;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_elevation_degrees;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_azimuth_degrees;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& beam_calibrated;
    kotekan::prometheus::Gauge& gains_generation;
    kotekan::prometheus::Gauge& gains_reload_timestamp_seconds;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& kernel_exec_seconds;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& realtime_budget_ratio;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& frames_processed_total;
    std::atomic<std::int64_t> last_group_refresh_ms{0};
    std::array<std::atomic<std::int64_t>, 8> last_subband_refresh_ms{};

    static DirectTrackerPromMetrics& instance() {
        static DirectTrackerPromMetrics inst;
        return inst;
    }

private:
    DirectTrackerPromMetrics() :
        active_antennas(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_active_antennas", "/direct_tracker")),
        masked_antennas(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_masked_antennas", "/direct_tracker")),
        active_beams(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_active_beams", "/direct_tracker")),
        beam_tracking_state(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_tracking_state", "/direct_tracker", {"beam"})),
        beam_ra_degrees(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_ra_degrees", "/direct_tracker", {"beam"})),
        beam_dec_degrees(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_dec_degrees", "/direct_tracker", {"beam"})),
        beam_elevation_degrees(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_elevation_degrees", "/direct_tracker", {"beam"})),
        beam_azimuth_degrees(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_azimuth_degrees", "/direct_tracker", {"beam"})),
        beam_calibrated(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_beam_calibrated", "/direct_tracker", {"beam"})),
        gains_generation(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_gains_generation", "/direct_tracker")),
        gains_reload_timestamp_seconds(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_gains_reload_timestamp_seconds", "/direct_tracker")),
        kernel_exec_seconds(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_kernel_exec_seconds", "/direct_tracker", {"subband"})),
        realtime_budget_ratio(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_direct_tracker_realtime_budget_ratio", "/direct_tracker", {"subband"})),
        frames_processed_total(kotekan::prometheus::Metrics::instance().add_counter(
            "kotekan_direct_tracker_frames_processed_total", "/direct_tracker", {"subband"})) {}
};

/// Publish group-level direct tracker gauges (antenna counts, per-beam sky coords & state, gains).
inline void publish_direct_tracker_group_metrics(const DirectBeamTrackerConfig& cfg,
                                                 double unix_s, std::uint64_t gains_gen,
                                                 double gains_reload_ts_s) {
    auto& pm = DirectTrackerPromMetrics::instance();
    const std::size_t n_elem = std::min(cfg.total_elements(), MAX_DIRECT_ANTENNAS);
    const std::size_t n_active = std::min(cfg.num_active_antennas, n_elem);
    const std::size_t max_b = std::min(cfg.max_beams, cfg.targets.size());
    const std::size_t active_b = std::min(cfg.num_active_beams, max_b);

    pm.active_antennas.set(static_cast<double>(n_active));
    pm.masked_antennas.set(static_cast<double>(n_elem - n_active));
    pm.active_beams.set(static_cast<double>(active_b));
    pm.gains_generation.set(static_cast<double>(gains_gen));
    if (gains_reload_ts_s > 0.0) {
        pm.gains_reload_timestamp_seconds.set(gains_reload_ts_s);
    }

    const double lst_hours = charts::constants::lst_hours_from_unix(unix_s, cfg.site.lon_deg);
    const double nan_v = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t b = 0; b < max_b; ++b) {
        const std::string beam_lbl = std::to_string(b);
        if (b >= active_b) {
            pm.beam_tracking_state.labels({beam_lbl})
                .set(static_cast<double>(BeamTrackingState::IDLE));
            pm.beam_ra_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_dec_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_elevation_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_azimuth_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_calibrated.labels({beam_lbl}).set(0.0);
            continue;
        }

        const auto& tgt = cfg.targets[b];
        const bool is_cal = cfg.apply_calibration_gains && tgt.calibrated;
        pm.beam_calibrated.labels({beam_lbl}).set(is_cal ? 1.0 : 0.0);

        if (tgt.celestial.is_set) {
            const double el_deg = compute_celestial_elevation_deg(
                tgt.celestial.ra_deg, tgt.celestial.dec_deg, lst_hours, cfg.site.lat_deg);
            if (el_deg > 0.0) {
                const double az_deg = compute_celestial_azimuth_deg(
                    tgt.celestial.ra_deg, tgt.celestial.dec_deg, lst_hours, cfg.site.lat_deg);
                pm.beam_tracking_state.labels({beam_lbl})
                    .set(static_cast<double>(BeamTrackingState::CELESTIAL));
                pm.beam_ra_degrees.labels({beam_lbl}).set(tgt.celestial.ra_deg);
                pm.beam_dec_degrees.labels({beam_lbl}).set(tgt.celestial.dec_deg);
                pm.beam_elevation_degrees.labels({beam_lbl}).set(el_deg);
                pm.beam_azimuth_degrees.labels({beam_lbl}).set(az_deg);
            } else {
                pm.beam_tracking_state.labels({beam_lbl})
                    .set(static_cast<double>(BeamTrackingState::BELOW_HORIZON));
                pm.beam_ra_degrees.labels({beam_lbl}).set(nan_v);
                pm.beam_dec_degrees.labels({beam_lbl}).set(nan_v);
                pm.beam_elevation_degrees.labels({beam_lbl}).set(nan_v);
                pm.beam_azimuth_degrees.labels({beam_lbl}).set(nan_v);
            }
        } else if (!tgt.tle_name.empty() || tgt.norad_id > 0) {
            pm.beam_tracking_state.labels({beam_lbl})
                .set(static_cast<double>(BeamTrackingState::TLE_LEO));
            pm.beam_ra_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_dec_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_elevation_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_azimuth_degrees.labels({beam_lbl}).set(nan_v);
        } else {
            pm.beam_tracking_state.labels({beam_lbl})
                .set(static_cast<double>(BeamTrackingState::STATIONARY_LM));
            pm.beam_ra_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_dec_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_elevation_degrees.labels({beam_lbl}).set(nan_v);
            pm.beam_azimuth_degrees.labels({beam_lbl}).set(nan_v);
        }
    }
}

/**
 * @brief Canonical Prometheus metric handles for `cudaAntennaMaskCommand`.
 */
struct AntennaMaskPromMetrics {
    kotekan::prometheus::Gauge& active_antennas;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& faulty_antennas;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& clip_fraction_mean;
    std::atomic<std::int64_t> last_group_refresh_ms{0};
    std::array<std::atomic<std::int64_t>, 8> last_subband_refresh_ms{};

    static AntennaMaskPromMetrics& instance() {
        static AntennaMaskPromMetrics inst;
        return inst;
    }

private:
    AntennaMaskPromMetrics() :
        active_antennas(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_antenna_mask_active_antennas", "/antenna_mask")),
        faulty_antennas(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_antenna_mask_faulty_antennas", "/antenna_mask", {"reason"})),
        clip_fraction_mean(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_antenna_mask_clip_fraction_mean", "/antenna_mask", {"subband"})) {}
};

/// Publish antenna mask counts & fault-reason breakdown from shared mask/health arrays.
inline void publish_antenna_mask_group_metrics(
    const std::array<std::uint8_t, MAX_MASK_ANTENNAS>& mask,
    const std::array<AntennaHealthMetrics, MAX_MASK_ANTENNAS>& health, std::size_t n_elem) {
    auto& pm = AntennaMaskPromMetrics::instance();
    const std::size_t lim = std::min(n_elem, MAX_MASK_ANTENNAS);
    int active_cnt = 0;
    int dead_cnt = 0;
    int sat_cnt = 0;
    int dc_cnt = 0;
    int rfi_cnt = 0;
    int iq_cnt = 0;
    int outlier_cnt = 0;
    int manual_cnt = 0;

    for (std::size_t a = 0; a < lim; ++a) {
        if (mask[a] != 0U) {
            active_cnt++;
        }
        switch (health[a].status) {
            case AntennaHealthStatus::DEAD:
                dead_cnt++;
                break;
            case AntennaHealthStatus::SATURATED:
                sat_cnt++;
                break;
            case AntennaHealthStatus::DC_LOCKED:
                dc_cnt++;
                break;
            case AntennaHealthStatus::RFI_KURTOSIS:
                rfi_cnt++;
                break;
            case AntennaHealthStatus::IQ_IMBALANCE:
                iq_cnt++;
                break;
            case AntennaHealthStatus::OUTLIER_POWER:
                outlier_cnt++;
                break;
            case AntennaHealthStatus::MANUAL_MASK:
                manual_cnt++;
                break;
            default:
                break;
        }
    }

    pm.active_antennas.set(static_cast<double>(active_cnt));
    pm.faulty_antennas.labels({"dead"}).set(static_cast<double>(dead_cnt));
    pm.faulty_antennas.labels({"saturated"}).set(static_cast<double>(sat_cnt));
    pm.faulty_antennas.labels({"dc_locked"}).set(static_cast<double>(dc_cnt));
    pm.faulty_antennas.labels({"rfi_kurtosis"}).set(static_cast<double>(rfi_cnt));
    pm.faulty_antennas.labels({"iq_imbalance"}).set(static_cast<double>(iq_cnt));
    pm.faulty_antennas.labels({"outlier_power"}).set(static_cast<double>(outlier_cnt));
    pm.faulty_antennas.labels({"manual"}).set(static_cast<double>(manual_cnt));
}

/**
 * @brief Canonical Prometheus metric handles for `cudaRfiMitigationCommand`.
 */
struct RfiMitigationPromMetrics {
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& flagged_fraction;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& flagged_channels;
    kotekan::prometheus::Gauge& enabled;
    std::atomic<std::int64_t> last_enabled_refresh_ms{0};
    std::array<std::atomic<std::int64_t>, 8> last_subband_refresh_ms{};

    static RfiMitigationPromMetrics& instance() {
        static RfiMitigationPromMetrics inst;
        return inst;
    }

private:
    RfiMitigationPromMetrics() :
        flagged_fraction(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_rfi_mitigation_flagged_fraction", "/rfi_mitigation", {"subband"})),
        flagged_channels(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_rfi_mitigation_flagged_channels", "/rfi_mitigation", {"subband"})),
        enabled(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_rfi_mitigation_enabled", "/rfi_mitigation")) {}
};

} // namespace charts_prom
} // namespace kotekan

#endif // CHARTS_PROMETHEUS_METRICS_HPP
