#include "chartsPrometheusMetrics.hpp"
#include "prometheusMetrics.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

struct ParsedSample {
    std::string metric;
    std::string labels;
    std::string value_str;
    std::int64_t timestamp_ms = -1;
};

struct ParsedExposition {
    std::map<std::string, int> type_counts;
    std::map<std::string, int> help_counts;
    std::vector<ParsedSample> samples;
};

ParsedExposition parse_prometheus_text(const std::string& text) {
    ParsedExposition out;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty())
            continue;
        if (line.rfind("# HELP ", 0) == 0) {
            std::istringstream ls(line.substr(7));
            std::string name;
            ls >> name;
            out.help_counts[name]++;
            continue;
        }
        if (line.rfind("# TYPE ", 0) == 0) {
            std::istringstream ls(line.substr(7));
            std::string name;
            ls >> name;
            out.type_counts[name]++;
            continue;
        }
        if (line[0] == '#')
            continue;

        ParsedSample s;
        const auto brace_open = line.find('{');
        std::size_t rest_pos = 0;
        if (brace_open != std::string::npos) {
            const auto brace_close = line.find('}', brace_open);
            require(brace_close != std::string::npos, "Unclosed label brace in line: " + line);
            s.metric = line.substr(0, brace_open);
            s.labels = line.substr(brace_open + 1, brace_close - brace_open - 1);
            rest_pos = brace_close + 1;
        } else {
            const auto sp = line.find(' ');
            require(sp != std::string::npos, "Missing value separator in line: " + line);
            s.metric = line.substr(0, sp);
            rest_pos = sp + 1;
        }
        std::istringstream vs(line.substr(rest_pos));
        vs >> s.value_str;
        require(!s.value_str.empty(), "Missing value in line: " + line);
        std::int64_t ts = -1;
        if (vs >> ts) {
            s.timestamp_ms = ts;
        }
        out.samples.push_back(s);
    }
    return out;
}

const ParsedSample* find_sample(const ParsedExposition& exp, const std::string& metric,
                                const std::string& label_substr = "") {
    for (const auto& s : exp.samples) {
        if (s.metric != metric)
            continue;
        if (!label_substr.empty() && s.labels.find(label_substr) == std::string::npos)
            continue;
        return &s;
    }
    return nullptr;
}

} // namespace

int main() {
    using namespace kotekan;
    using namespace kotekan::charts_prom;

    // 1. Build a 5-beam DirectBeamTrackerConfig covering all tracking states:
    //    beam 0: Vela above horizon (CELESTIAL)
    //    beam 1: Celestial below horizon (BELOW_HORIZON)
    //    beam 2: Stationary (l, m) (STATIONARY_LM)
    //    beam 3: TLE/LEO satellite (TLE_LEO)
    //    beam 4: Disabled / idle (IDLE)
    DirectBeamTrackerConfig cfg;
    cfg.ensure_beam_capacity(5);
    cfg.num_active_beams = 4;
    cfg.site = DirectSiteLocation{-33.4211146, -70.8634710, 458.0};

    // Pick a UTC time where LST at CAREN (-70.8635 deg) is ~8.59h (Vela transiting near zenith).
    // Verify elevation sign directly via compute_celestial_elevation_deg.
    double unix_vela_transit = 1798430000.0;
    for (int h = 0; h < 24; ++h) {
        const double cand = unix_vela_transit + h * 3600.0;
        const double lst = charts::constants::lst_hours_from_unix(cand, cfg.site.lon_deg);
        if (compute_celestial_elevation_deg(128.83588, -45.17635, lst, cfg.site.lat_deg) > 65.0) {
            unix_vela_transit = cand;
            break;
        }
    }
    const double lst_test = charts::constants::lst_hours_from_unix(unix_vela_transit, cfg.site.lon_deg);
    const double vela_el =
        compute_celestial_elevation_deg(128.83588, -45.17635, lst_test, cfg.site.lat_deg);
    require(vela_el > 65.0, "Expected Vela to be high above horizon");

    // Pick a northern source (+60 deg Dec) at opposite RA so it is guaranteed below horizon at -33.4 deg lat.
    const double opposite_ra = std::fmod(128.83588 + 180.0, 360.0);
    const double below_el =
        compute_celestial_elevation_deg(opposite_ra, 60.0, lst_test, cfg.site.lat_deg);
    require(below_el < -20.0, "Expected opposite northern source to be below horizon");

    // Beam 0: Vela above horizon, calibrated
    cfg.targets[0].celestial = DirectCelestialTarget{128.83588, -45.17635, true};
    cfg.targets[0].calibrated = true;

    // Beam 1: Celestial below horizon, calibrated
    cfg.targets[1].celestial = DirectCelestialTarget{opposite_ra, 60.0, true};
    cfg.targets[1].calibrated = true;

    // Beam 2: Stationary (l, m), uncalibrated
    cfg.targets[2].celestial = DirectCelestialTarget{0.0, 0.0, false};
    cfg.targets[2].calibrated = false;

    // Beam 3: TLE/LEO satellite
    cfg.targets[3].celestial = DirectCelestialTarget{0.0, 0.0, false};
    cfg.targets[3].tle_name = "ISS";
    cfg.targets[3].norad_id = 25544;
    cfg.targets[3].calibrated = true;

    // Beam 4: Idle (beam_id >= num_active_beams)
    cfg.targets[4].celestial = DirectCelestialTarget{128.83588, -45.17635, true};
    cfg.targets[4].calibrated = true;

    // Mask 52 antennas out of 64 -> 12 active
    cfg.antenna_mask.fill(0);
    for (std::size_t i = 0; i < 12; ++i) {
        cfg.antenna_mask[i] = 1;
    }
    cfg.recompute_normalized_taper();
    require(cfg.num_active_antennas == 12, "Expected 12 active antennas");

    // Publish DirectTracker metrics across 2 subbands (multi-shard simulation)
    auto& dtm = DirectTrackerPromMetrics::instance();
    publish_direct_tracker_group_metrics(cfg, unix_vela_transit, 7, 1798400000.0);
    for (int sb = 0; sb < 2; ++sb) {
        const std::string sb_lbl = std::to_string(sb);
        dtm.kernel_exec_seconds.labels({sb_lbl}).set(0.0042 + 0.0001 * sb);
        dtm.realtime_budget_ratio.labels({sb_lbl}).set(0.082 + 0.002 * sb);
        dtm.frames_processed_total.labels({sb_lbl}).inc(100 + sb);
    }

    // Publish AntennaMask metrics across 2 subbands & all fault reasons
    std::array<std::uint8_t, MAX_MASK_ANTENNAS> amask{};
    std::array<AntennaHealthMetrics, MAX_MASK_ANTENNAS> ahealth{};
    amask.fill(0);
    for (std::size_t i = 0; i < 11; ++i) {
        amask[i] = 1;
        ahealth[i].status = AntennaHealthStatus::HEALTHY;
    }
    ahealth[11].status = AntennaHealthStatus::DEAD;
    ahealth[12].status = AntennaHealthStatus::SATURATED;
    ahealth[13].status = AntennaHealthStatus::DC_LOCKED;
    ahealth[14].status = AntennaHealthStatus::RFI_KURTOSIS;
    ahealth[15].status = AntennaHealthStatus::IQ_IMBALANCE;
    ahealth[16].status = AntennaHealthStatus::OUTLIER_POWER;
    for (std::size_t i = 17; i < 64; ++i) {
        ahealth[i].status = AntennaHealthStatus::MANUAL_MASK;
    }
    publish_antenna_mask_group_metrics(amask, ahealth, 64);
    auto& amm = AntennaMaskPromMetrics::instance();
    amm.clip_fraction_mean.labels({"0"}).set(0.0012);
    amm.clip_fraction_mean.labels({"1"}).set(0.0018);

    // Publish RFI Mitigation metrics across 2 subbands
    auto& rfm = RfiMitigationPromMetrics::instance();
    rfm.enabled.set(1.0);
    rfm.flagged_fraction.labels({"0"}).set(0.045);
    rfm.flagged_fraction.labels({"1"}).set(0.062);
    rfm.flagged_channels.labels({"0"}).set(18.0);
    rfm.flagged_channels.labels({"1"}).set(24.0);

    // Parse snapshot 1
    const std::string text1 = kotekan::prometheus::Metrics::instance().serialize();
    const auto exp1 = parse_prometheus_text(text1);

    // 2. Assert NO duplicate # TYPE or # HELP headers across all metric families
    require(!exp1.type_counts.empty(), "Expected non-empty metrics exposition");
    for (const auto& [name, count] : exp1.type_counts) {
        require(count == 1, "Duplicate # TYPE header for metric: " + name);
    }
    for (const auto& [name, count] : exp1.help_counts) {
        require(count == 1, "Duplicate # HELP header for metric: " + name);
    }

    // 3. Verify DirectTracker values & NaN idle/non-celestial/below-horizon semantics
    const auto* s_act = find_sample(exp1, "kotekan_direct_tracker_active_antennas");
    const auto* s_msk = find_sample(exp1, "kotekan_direct_tracker_masked_antennas");
    require(s_act && std::stod(s_act->value_str) == 12.0, "active_antennas mismatch");
    require(s_msk && std::stod(s_msk->value_str) == 52.0, "masked_antennas mismatch");

    // Verify cardinal azimuth angles (0=N, 90=E, 180=S, 270=W) at CAREN (-33.421 deg lat)
    require(std::abs(compute_celestial_azimuth_deg(180.0, 0.0, 12.0, -33.4211146) - 0.0) < 1e-6,
            "Due north transit azimuth should be 0 deg");
    require(std::abs(compute_celestial_azimuth_deg(180.0, -60.0, 12.0, -33.4211146) - 180.0) < 1e-6,
            "Due south transit azimuth should be 180 deg");
    require(std::abs(compute_celestial_azimuth_deg(270.0, 0.0, 12.0, -33.4211146) - 90.0) < 1e-6,
            "Due east horizon azimuth should be 90 deg");
    require(std::abs(compute_celestial_azimuth_deg(90.0, 0.0, 12.0, -33.4211146) - 270.0) < 1e-6,
            "Due west horizon azimuth should be 270 deg");

    // Beam 0 (celestial above horizon): finite RA/Dec/El/Az, state=1, calibrated=1
    const auto* b0_st = find_sample(exp1, "kotekan_direct_tracker_beam_tracking_state", "beam=\"0\"");
    const auto* b0_ra = find_sample(exp1, "kotekan_direct_tracker_beam_ra_degrees", "beam=\"0\"");
    const auto* b0_dec = find_sample(exp1, "kotekan_direct_tracker_beam_dec_degrees", "beam=\"0\"");
    const auto* b0_el = find_sample(exp1, "kotekan_direct_tracker_beam_elevation_degrees", "beam=\"0\"");
    const auto* b0_az = find_sample(exp1, "kotekan_direct_tracker_beam_azimuth_degrees", "beam=\"0\"");
    const auto* b0_cal = find_sample(exp1, "kotekan_direct_tracker_beam_calibrated", "beam=\"0\"");
    require(b0_st && std::stod(b0_st->value_str) == 1.0, "beam 0 state != 1");
    require(b0_ra && std::abs(std::stod(b0_ra->value_str) - 128.83588) < 1e-4, "beam 0 RA mismatch");
    require(b0_dec && std::abs(std::stod(b0_dec->value_str) - (-45.17635)) < 1e-4, "beam 0 Dec mismatch");
    require(b0_el && std::stod(b0_el->value_str) > 65.0, "beam 0 elevation mismatch");
    require(b0_az && std::stod(b0_az->value_str) >= 0.0 && std::stod(b0_az->value_str) < 360.0,
            "beam 0 azimuth out of [0, 360)");
    require(b0_cal && std::stod(b0_cal->value_str) == 1.0, "beam 0 calibrated != 1");

    // Beams 1 (below horizon=2), 2 (stationary=3), 3 (tle=4), 4 (idle=0): ALL emit NaN for RA/Dec/El/Az
    const std::vector<std::pair<std::string, double>> nan_beams = {
        {"1", 2.0},
        {"2", 3.0},
        {"3", 4.0},
        {"4", 0.0},
    };
    for (const auto& [blbl, expected_state] : nan_beams) {
        const std::string filt = "beam=\"" + blbl + "\"";
        const auto* st = find_sample(exp1, "kotekan_direct_tracker_beam_tracking_state", filt);
        const auto* ra = find_sample(exp1, "kotekan_direct_tracker_beam_ra_degrees", filt);
        const auto* dec = find_sample(exp1, "kotekan_direct_tracker_beam_dec_degrees", filt);
        const auto* el = find_sample(exp1, "kotekan_direct_tracker_beam_elevation_degrees", filt);
        const auto* az = find_sample(exp1, "kotekan_direct_tracker_beam_azimuth_degrees", filt);
        require(st && std::stod(st->value_str) == expected_state,
                "Unexpected tracking_state for beam " + blbl);
        require(ra && ra->value_str == "NaN", "Expected NaN RA for beam " + blbl);
        require(dec && dec->value_str == "NaN", "Expected NaN Dec for beam " + blbl);
        require(el && el->value_str == "NaN", "Expected NaN elevation for beam " + blbl);
        require(az && az->value_str == "NaN", "Expected NaN azimuth for beam " + blbl);
    }

    // 4. Verify multi-subband metrics exist for both subband="0" and subband="1"
    for (const std::string sb : {"subband=\"0\"", "subband=\"1\""}) {
        require(find_sample(exp1, "kotekan_direct_tracker_kernel_exec_seconds", sb) != nullptr,
                "Missing kernel_exec_seconds for " + sb);
        require(find_sample(exp1, "kotekan_direct_tracker_realtime_budget_ratio", sb) != nullptr,
                "Missing realtime_budget_ratio for " + sb);
        require(find_sample(exp1, "kotekan_direct_tracker_frames_processed_total", sb) != nullptr,
                "Missing frames_processed_total for " + sb);
        require(find_sample(exp1, "kotekan_antenna_mask_clip_fraction_mean", sb) != nullptr,
                "Missing clip_fraction_mean for " + sb);
        require(find_sample(exp1, "kotekan_rfi_mitigation_flagged_fraction", sb) != nullptr,
                "Missing rfi flagged_fraction for " + sb);
        require(find_sample(exp1, "kotekan_rfi_mitigation_flagged_channels", sb) != nullptr,
                "Missing rfi flagged_channels for " + sb);
    }

    // 5. Verify AntennaMask breakdown counts
    const auto* am_act = find_sample(exp1, "kotekan_antenna_mask_active_antennas");
    const auto* am_dead = find_sample(exp1, "kotekan_antenna_mask_faulty_antennas", "reason=\"dead\"");
    const auto* am_man = find_sample(exp1, "kotekan_antenna_mask_faulty_antennas", "reason=\"manual\"");
    require(am_act && std::stod(am_act->value_str) == 11.0, "antenna_mask active != 11");
    require(am_dead && std::stod(am_dead->value_str) == 1.0, "antenna_mask dead != 1");
    require(am_man && std::stod(am_man->value_str) == 47.0, "antenna_mask manual != 47");

    // 6. Verify advancing timestamps across consecutive refreshes (staleness protection)
    const std::int64_t ts1 = s_act->timestamp_ms;
    require(ts1 > 0, "Expected embedded millisecond timestamp on Gauge");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    publish_direct_tracker_group_metrics(cfg, unix_vela_transit, 7, 1798400000.0);
    const auto exp2 = parse_prometheus_text(kotekan::prometheus::Metrics::instance().serialize());
    const auto* s_act2 = find_sample(exp2, "kotekan_direct_tracker_active_antennas");
    require(s_act2 && s_act2->timestamp_ms > ts1,
            "Gauge timestamp did not advance across consecutive refreshes");

    // 7. Verify should_refresh_now throttling helper
    std::atomic<std::int64_t> throttle{0};
    require(should_refresh_now(throttle, 40), "First refresh should trigger");
    require(!should_refresh_now(throttle, 40), "Immediate second refresh should be throttled");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    require(should_refresh_now(throttle, 40), "Refresh after interval should trigger");

    std::cout << "PASS: test_charts_prometheus_metrics (" << exp2.samples.size()
              << " samples across " << exp2.type_counts.size() << " unique metric families)\n";
    return 0;
}
